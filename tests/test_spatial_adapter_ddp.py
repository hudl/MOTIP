"""Regression: the Spatial Adapter under DDP with several forwards before one backward (job mq-c4, 2026-11-27, crashed at the first
backward: 'one of the variables needed for gradient computation has been modified by an inplace operation ... [1, 151, 1, 1]' = a
registered buffer that DDP re-broadcast in place at every forward)."""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from models.motip.spatial_adapter import DepthPredictor


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(rank)
        model = DDP(DepthPredictor(hidden=32, num_bins=10, dmax=64.0), find_unused_parameters=True)   # broadcast_buffers=True (default)
        src, pos, mask = torch.randn(1, 32, 4, 4), torch.randn(1, 32, 4, 4), torch.zeros(1, 4, 4, dtype=torch.bool)
        with torch.no_grad():                       # a no-grad forward first, as the training loop does for the no-grad frames
            model(src, mask, pos)
        l1, m1, _ = model(src, mask, pos)           # graph-carrying forwards of two chunks of frames (DETR_NUM_CHECKPOINT_FRAMES) ...
        l2, m2, _ = model(src * 1.1, mask, pos)     # ... the second forward re-broadcasts buffers in place, bumping the version saved by the first
        (l1.sum() + m1.sum() + l2.sum() + m2.sum()).backward()      # one backward over both
        q.put((rank, "ok"))
    except Exception as e:                          # noqa: BLE001
        q.put((rank, f"{type(e).__name__}: {str(e)[:200]}"))
    finally:
        dist.destroy_process_group()


def test_no_registered_buffers():
    assert len(list(DepthPredictor(hidden=32, num_bins=10).buffers())) == 0


def test_two_process_ddp_multiple_forwards_before_backward():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    res = dict(q.get(timeout=120) for _ in range(2))
    for p in procs:
        p.join(timeout=30)
    assert res == {0: "ok", 1: "ok"}, res
