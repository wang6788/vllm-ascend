# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify that two NPUs can use one shared file as a live HiSparse DMA pool."""

import mmap
import tempfile
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.backend import AscendHiSparseBackend


def _dma_worker(rank, path, barrier):
    torch.npu.set_device(rank)
    backend = AscendHiSparseBackend()
    backend.check_available()
    page = mmap.PAGESIZE
    pool = torch.from_file(path, shared=True, size=2 * page, dtype=torch.int8)
    backend.pin_shared_host_region(pool)
    try:
        # Both processes have a real local HVA and independently obtained DVA.
        local = pool.narrow(0, rank * page, page)
        peer = pool.narrow(0, (1 - rank) * page, page)
        mapping = pool._hisparse_registration
        assert mapping.address_of(local) == mapping.device_ptr + rank * page
        source = torch.full((page,), rank + 1, dtype=torch.int8, device=f"npu:{rank}")
        restored = torch.empty_like(source)

        def descriptor(value):
            return torch.tensor([value], dtype=torch.int64, pin_memory=True)

        source_ptr, local_ptr = descriptor(source.data_ptr()), descriptor(local.data_ptr())
        peer_ptr, restored_ptr = descriptor(peer.data_ptr()), descriptor(restored.data_ptr())
        size = descriptor(page)
        backend.swap_blocks_batch(source_ptr, local_ptr, size)
        torch.npu.synchronize()
        barrier.wait(timeout=60)
        assert torch.all(peer == 2 - rank)
        with backend.host_to_device_dma():
            backend.swap_blocks_batch(peer_ptr, restored_ptr, size)
        torch.npu.synchronize()
        assert torch.all(restored.cpu() == 2 - rank)
    finally:
        torch.npu.synchronize()
        backend.unpin_tensor(pool)


def test_two_processes_write_distinct_slots_of_one_registered_host_pool():
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPUs with native HiSparse AIV host mapping")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        path = Path(directory, "source")
        with path.open("wb") as file:
            file.truncate(2 * mmap.PAGESIZE)
        barrier = mp.get_context("spawn").Barrier(2)
        mp.spawn(_dma_worker, args=(str(path), barrier), nprocs=2)
