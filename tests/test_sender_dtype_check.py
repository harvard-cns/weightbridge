# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Connect rejects trainer tensors the rollout dtype cannot hold unchanged.

Each side's ``load_weights`` may be a pure copy and still disagree on dtype (BF16 trainer, FP8 rollout):
the wire follows the rollout's dtype and the sender casts into it without rescaling. The connect test
runs one sender and one receiver as two processes sharing one GPU over Mooncake TCP.
"""

import multiprocessing as mp
import os
import socket
import traceback

import pytest
import torch
from wbridge.backend.router import _check_sender_dtypes, _copies_losslessly

BF16, FP32, FP16, FP8 = torch.bfloat16, torch.float32, torch.float16, torch.float8_e4m3fn


@pytest.mark.parametrize(
    "src, dst, ok",
    [
        (BF16, BF16, True),
        (BF16, FP32, True),  # GLM-5's FP32 k_norm against Megatron's BF16
        (FP8, BF16, True),
        (BF16, FP8, False),
        (FP32, BF16, False),
        (BF16, FP16, False),
        (torch.int32, FP32, False),
    ],
)
def test_copies_losslessly(src, dst, ok):
    assert _copies_losslessly(src, dst) is ok


def test_check_names_the_mismatched_tensors():
    wire = {"a": BF16, "b": FP8, "c": FP32}
    with pytest.raises(ValueError, match=r"1 tensor\(s\): b: trainer rank 1"):
        _check_sender_dtypes([{"a": BF16, "c": BF16}, {"b": BF16}], wire)


def test_check_skips_unreported_ranks_and_names_the_rollout_lacks():
    _check_sender_dtypes([None, {"only_on_trainer": FP32, "a": BF16}], {"a": BF16})


# ---- connect: one sender + one receiver --------------------------------------------------------

N = 64


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank_main(rank, port, sender_dtype, receiver_dtype, results):
    try:
        from tests.multi_group_topology_integration import start_sender
        from wbridge.backend.receiver import WeightReceiver
        from wbridge.backend.sender import WeightSender
        from wbridge.utils.data import LoadSpec, ShardSpec

        torch.cuda.set_device(0)
        shards = [[(0, N, N)]]
        spec = ShardSpec({"w": shards})
        load_spec = LoadSpec({"w": {"w": [(shards[0], [(0, N, N)])]}})
        values = torch.arange(N, device="cuda").remainder(17).sub(8)

        if rank == 0:
            ep = WeightSender.__new__(WeightSender)
            ep.wksd = {"w": values.to(sender_dtype)}
            ep.dtype_spec = {}
            ep.source_dtype_spec = {"w": sender_dtype}
            ep.connected = False
            ep._fallback_receive_engines = []
        else:
            ep = WeightReceiver.__new__(WeightReceiver)
            ep.wksd = {"w": torch.zeros(N, dtype=receiver_dtype, device="cuda")}
            ep.dtype_spec = {"w": receiver_dtype}
        ep.cuda_device = f"cuda:{torch.cuda.current_device()}"
        ep.rank = 0  # sender rank 0, receiver worker 0
        ep.shard_spec = spec
        ep.load_spec = load_spec
        ep.sender_staging = False
        ep.receiver_staging = False
        ep._offload_ev = {}

        try:
            ep.set_up_connection(
                protocol="tcp",
                init_method=f"tcp://127.0.0.1:{port}",
                world_size=2,
                rank=rank,
                sender_world_size=1,
                group_name="wbridge-dtype-check",
            )
        except ValueError as e:
            results.put((rank, "rejected", str(e)))
            return

        import torch.distributed as dist

        if rank == 0:
            start_sender(ep)
        dist.barrier(group=ep.group)
        if rank == 0:
            event = ep.send()
            if event is not None:
                event.synchronize()
            ep.wait_send_complete()
        else:
            ep._receive_weights(False)
            got = ep.wksd["w"]
            assert torch.equal(got, values.to(sender_dtype).to(receiver_dtype)), got
        dist.barrier(group=ep.group)
        if rank == 0:
            ep._sq.put(None)
            ep._send_thread.join(timeout=5)
        ep._teardown()
        results.put((rank, "transferred", ""))
    except Exception:  # noqa: BLE001 — report every failure to the parent
        results.put((rank, "error", traceback.format_exc()))


def _connect(sender_dtype, receiver_dtype):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(
            target=_rank_main,
            args=(rank, port, sender_dtype, receiver_dtype, results),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=180)
    alive = [p for p in procs if p.is_alive()]
    for p in alive:
        p.kill()
    assert not alive, "a rank hung in connect"
    out = dict()
    while not results.empty():
        rank, status, detail = results.get()
        out[rank] = (status, detail)
    assert set(out) == {0, 1}, out
    return out


needs_connect = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("WBRIDGE_TEST_CONNECT") != "1",
    reason="needs CUDA and a Mooncake build (set WBRIDGE_TEST_CONNECT=1)",
)


@needs_connect
def test_connect_rejects_fp8_rollout_for_bf16_trainer():
    out = _connect(BF16, FP8)
    for rank in (0, 1):
        status, detail = out[rank]
        assert status == "rejected", (rank, status, detail)
        assert "w: trainer rank 0 torch.bfloat16 -> rollout torch.float8_e4m3fn" in detail


@needs_connect
@pytest.mark.parametrize("receiver_dtype", [BF16, FP32])
def test_connect_accepts_same_or_widened_dtype_and_transfers(receiver_dtype):
    out = _connect(BF16, receiver_dtype)
    for rank in (0, 1):
        assert out[rank][0] == "transferred", (rank, out[rank])
