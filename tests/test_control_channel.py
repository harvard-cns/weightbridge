# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the rank0-mediated ZMQ control star (:class:`CoordinatorClient` + :class:`ControlChannel`).

Torch/GPU-free: rank 0 takes trainer requests through its coordinator intake and barrier-broadcasts one
decision per inference step to its peers. Skipped where ``zmq`` is unavailable.
Also runnable as a script (``python tests/test_control_channel.py``) for reliable multiprocessing spawn.
"""

import json
import multiprocessing as mp
import tempfile
import time

import pytest

pytest.importorskip("zmq")
import zmq  # noqa: E402
from wbridge.backend.control_channel import (  # noqa: E402
    CONNECT_REQUEST,
    ControlChannel,
    CoordinatorClient,
    EMPTY,
    RECEIVE_REQUEST,
    STARTUP_REGISTER_TIMEOUT_ENV,
    startup_register_timeout_s,
    WORKER_REGISTER,
)

N_ROUNDS = 8


def test_rank0_uses_shared_startup_registration_timeout(monkeypatch):
    """The launcher timeout covers the peer hub as well as the coordinator."""
    monkeypatch.setenv(STARTUP_REGISTER_TIMEOUT_ENV, "14400")
    observed = []
    monkeypatch.setattr(
        ControlChannel,
        "_await_registration",
        lambda self, timeout_s: observed.append(timeout_s),
    )

    ch0 = ControlChannel(_new_ipc(), 0, 2)
    ch0.close()

    assert startup_register_timeout_s() == 14400.0
    assert observed == [14400.0]


def _new_ipc() -> str:
    return f"ipc://{tempfile.mkdtemp(prefix='wbridge-cc-')}/ctrl"


def _controller(ctx, ipc):
    """A mock coordinator ROUTER that refuses to silently drop (ROUTER_MANDATORY)."""
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.ROUTER_MANDATORY, 1)
    sock.bind(ipc)
    return sock


def _send_routable(ctrl, ident: bytes, obj: dict, tries: int = 300) -> None:
    """Send to ``ident``, retrying until the peer's DEALER is connected (handshake done)."""
    data = json.dumps(obj).encode()
    for _ in range(tries):
        try:
            ctrl.send_multipart([ident, data])
            return
        except zmq.error.ZMQError:
            time.sleep(0.02)
    raise RuntimeError(f"could not route to {ident!r}: peer never connected")


def _recv_register(ctrl, timeout_ms: int = 5000) -> int:
    """Consume the WORKER_REGISTER that :class:`CoordinatorClient` sends at init; return num_workers."""
    ctrl.setsockopt(zmq.RCVTIMEO, timeout_ms)
    ident, raw = ctrl.recv_multipart()
    msg = json.loads(raw.decode())
    assert ident == b"worker-0"
    assert msg["type"] == WORKER_REGISTER, f"expected WORKER_REGISTER first, got {msg}"
    return int(msg["num_workers"])


def _drain_acks(ctrl, timeout_ms: int = 1000) -> int:
    ctrl.setsockopt(zmq.RCVTIMEO, timeout_ms)
    n = 0
    while True:
        try:
            frames = ctrl.recv_multipart()
        except zmq.Again:
            return n
        assert json.loads(frames[1].decode())["status"] == "ack"
        n += 1


def _peer_proc(ipc: str, rank: int, num_workers: int, n_rounds: int, out_q) -> None:
    """A peer scheduler: collect *n_rounds* committed decisions, or report why it could not."""
    try:
        ch = ControlChannel(ipc, rank, num_workers)
        try:
            decisions = []
            while len(decisions) < n_rounds:
                decision = ch.poll_decision(timeout_ms=10_000)
                if decision is None:
                    raise TimeoutError(f"no decision after {len(decisions)} rounds")
                decisions.append(decision)
        finally:
            ch.close()
        out_q.put((rank, decisions))
    except Exception as exc:  # reported to the parent instead of leaving it waiting
        out_q.put((rank, f"{type(exc).__name__}: {exc}"))


def test_star_lockstep_and_ordering():
    """Every peer commits rank0's decisions in order; connect precedes receive; one ack per request."""
    ipc = _new_ipc()
    num_workers = 4
    ctx = zmq.Context()
    spawn = mp.get_context("spawn")  # avoid inheriting the parent's zmq context via fork
    out_q = spawn.Queue()
    peers = [
        spawn.Process(
            target=_peer_proc,
            args=(ipc, r, num_workers, N_ROUNDS, out_q),
            daemon=True,
        )
        for r in range(1, num_workers)
    ]
    try:
        ctrl = _controller(ctx, ipc)
        coordinator = CoordinatorClient(ipc, num_workers, ctx=ctx)
        assert _recv_register(ctrl) == num_workers

        for p in peers:
            p.start()
        # Blocks until all peers have registered on the hub.
        ch0 = ControlChannel(ipc, 0, num_workers, ctx=ctx, reg_timeout_s=60)

        inject = {
            1: {
                "type": CONNECT_REQUEST,
                "rank": 8,
                "world_size": 12,
                "sender_world_size": 8,
                "init_method": "tcp://x:1",
                "group_name": "wbridge",
            },
            4: {"type": RECEIVE_REQUEST},
        }
        broadcast = []
        for i in range(N_ROUNDS):
            decision = {"type": EMPTY}
            if i in inject:
                # The receiving thread's role: take the trainer request, ack it, post it to the main thread.
                _send_routable(ctrl, b"worker-0", inject[i])
                decision = coordinator.poll(timeout_ms=5000)
                assert decision == inject[i]
                coordinator.ack()
            ch0.broadcast(decision)
            broadcast.append(decision)

        assert _drain_acks(ctrl) == len(inject)

        results = dict(out_q.get(timeout=30) for _ in peers)
        for p in peers:
            p.join(timeout=10)
        for rank in range(1, num_workers):
            assert results[rank] == broadcast, f"rank {rank} desynced: {results[rank]}"
        types = [d["type"] for d in broadcast]
        assert types.index(CONNECT_REQUEST) < types.index(RECEIVE_REQUEST)
    finally:
        for p in peers:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        # Closes every socket of the context first, so a failed assertion cannot hang interpreter exit.
        ctx.destroy(linger=0)


def test_single_worker_no_peers():
    """num_workers=1: no hub registration wait; the trainer request flows through the coordinator intake."""
    ipc = _new_ipc()
    ctx = zmq.Context()
    try:
        ctrl = _controller(ctx, ipc)
        coordinator = CoordinatorClient(ipc, 1, ctx=ctx)
        assert _recv_register(ctrl) == 1
        ch0 = ControlChannel(ipc, 0, 1, ctx=ctx)
        assert coordinator.poll(timeout_ms=50) is None  # nothing queued

        _send_routable(ctrl, b"worker-0", {"type": RECEIVE_REQUEST})
        decision = coordinator.poll(timeout_ms=5000)
        assert decision == {"type": RECEIVE_REQUEST}
        coordinator.ack()
        ch0.broadcast(decision)  # no peers: returns without a barrier
        assert _drain_acks(ctrl) == 1
    finally:
        ctx.destroy(linger=0)


if __name__ == "__main__":
    # Standalone runner (reliable multiprocessing 'spawn' without pytest collection quirks).
    test_star_lockstep_and_ordering()
    print("PASS test_star_lockstep_and_ordering")
    test_single_worker_no_peers()
    print("PASS test_single_worker_no_peers")
    print("ALL RENDEZVOUS TESTS PASSED")
