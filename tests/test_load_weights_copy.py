# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapter initialization rejects a ``load_weights`` that changes checkpoint values.

Tiny hypothetical models: a pure-copy loader (fused QK rows, a transposed output projection) passes;
loaders that quantize to FP8, rescale, or derive an extra tensor at load time fail in specgen.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="specgen probes CUDA worker tensors"
)

from wbridge.frontend.adapters import AdapterContext, BaseAdapter  # noqa: E402
from wbridge.utils.specgen import LoadWeightsNotCopyError  # noqa: E402

H, V = 16, 32


def checkpoint() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    shapes = {
        "embed.weight": (V, H),
        "attn.q.weight": (H, H),
        "attn.k.weight": (H, H),
        "attn.o.weight": (H, H),
        "norm.weight": (H,),
    }
    return {
        name: torch.randn(shape, generator=g).to(torch.bfloat16)
        for name, shape in shapes.items()
    }


class TinyModel:
    """Worker tensors laid out the way an inference engine might: fused QK, transposed O."""

    def __init__(self, qk_dtype: torch.dtype = torch.bfloat16, extra=()):
        dev = "cuda"
        self.params = {
            "embed": torch.zeros(V, H, dtype=torch.bfloat16, device=dev),
            "qk": torch.zeros(2 * H, H, dtype=qk_dtype, device=dev),
            "o_t": torch.zeros(H, H, dtype=torch.bfloat16, device=dev),
            "norm": torch.zeros(H, dtype=torch.bfloat16, device=dev),
        }
        for name, (shape, dtype) in dict(extra).items():
            self.params[name] = torch.zeros(shape, dtype=dtype, device=dev)

    def wksd(self) -> dict[str, torch.Tensor]:
        return dict(self.params)

    def copy_load(self, hf, skip=()):
        p = self.params
        for name, get in hf.items():
            if name in skip:
                continue
            w = get().to("cuda")
            if name == "embed.weight":
                p["embed"].copy_(w)
            elif name == "attn.q.weight":
                p["qk"][:H].copy_(w)
            elif name == "attn.k.weight":
                p["qk"][H:].copy_(w)
            elif name == "attn.o.weight":
                p["o_t"].copy_(w.t())
            elif name == "norm.weight":
                p["norm"].copy_(w)


def make_adapter(model: TinyModel, load_weights) -> BaseAdapter:
    ckpt = checkpoint()
    ctx = AdapterContext(
        hf_weights={name: (lambda t=t: t.clone()) for name, t in ckpt.items()},
        hf_shapes={name: tuple(t.shape) for name, t in ckpt.items()},
        wksd_factory=model.wksd,
        load_weights=load_weights,
        rank=0,
    )
    return BaseAdapter(ctx)


def test_pure_copy_load_weights_passes_and_loads_real_weights():
    model = TinyModel()
    make_adapter(model, model.copy_load)

    ckpt = {k: v.cuda() for k, v in checkpoint().items()}
    assert torch.equal(model.params["embed"], ckpt["embed.weight"])
    assert torch.equal(
        model.params["qk"], torch.cat([ckpt["attn.q.weight"], ckpt["attn.k.weight"]])
    )
    assert torch.equal(model.params["o_t"], ckpt["attn.o.weight"].t())
    assert torch.equal(model.params["norm"], ckpt["norm.weight"])


def test_fp8_quantizing_load_weights_is_rejected():
    """BF16 checkpoint quantized to FP8 with a per-tensor scale at load (online FP8)."""
    model = TinyModel(
        qk_dtype=torch.float8_e4m3fn, extra={"qk_scale": ((1,), torch.float32)}
    )
    qk = ("attn.q.weight", "attn.k.weight")

    def load(hf):
        model.copy_load(hf, skip=qk)
        w = torch.cat([hf[n]().to("cuda").float() for n in qk])
        scale = w.abs().max().clamp(min=1e-12) / 448.0
        model.params["qk"].copy_((w / scale).to(torch.float8_e4m3fn))
        model.params["qk_scale"].fill_(scale.item())

    with pytest.raises(LoadWeightsNotCopyError):
        make_adapter(model, load)


def test_rescaling_load_weights_is_rejected():
    """Same dtype, but values change (e.g. a folded constant)."""
    model = TinyModel()

    def load(hf):
        model.copy_load(hf, skip=("norm.weight",))
        model.params["norm"].copy_(hf["norm.weight"]().to("cuda") * 2)

    with pytest.raises(LoadWeightsNotCopyError):
        make_adapter(model, load)


def test_load_weights_deriving_a_tensor_is_rejected():
    """Every mapped value is copied exactly, but load also computes a tensor WeightBridge never writes."""
    model = TinyModel(extra={"norm_sq": ((H,), torch.float32)})

    def load(hf):
        model.copy_load(hf)
        model.params["norm_sq"].copy_(hf["norm.weight"]().to("cuda").float() ** 2)

    with pytest.raises(LoadWeightsNotCopyError, match="norm_sq"):
        make_adapter(model, load)
