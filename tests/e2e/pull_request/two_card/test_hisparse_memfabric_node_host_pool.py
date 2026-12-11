# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Test both directions of device access to a single MemFabric Host slab.

Run with exactly two visible NPUs. Each spawned worker represents one DP
replica with TP=1. This test does not start a serving engine or load weights.
"""

import mmap
import socket

import torch
import torch.multiprocessing as mp

_GIB = 1024**3
_WORLD_SIZE = 2


def _pattern(rank, page_size):
    return ((torch.arange(page_size, dtype=torch.int32) * 29 + 37 + 113 * rank) % 256).to(torch.uint8)


def _sparse_copy(offload, src, dst, size, device):
    src_ptrs = torch.tensor([src], dtype=torch.int64, device=device)
    dst_ptrs = torch.tensor([dst], dtype=torch.int64, device=device)
    lengths = torch.tensor([size], dtype=torch.int32, device=device)
    count = torch.ones(1, dtype=torch.int32, device=device)
    result = offload.sparse_copy(src_ptrs, dst_ptrs, lengths, count, device)
    assert result in (None, 0), f"offload.sparse_copy failed: {result}"
    # Keep the descriptors alive through completion.
    torch.npu.synchronize()


def _worker(rank, store_url, barrier, owner_address, owner_device_address):
    import torch_npu  # noqa: F401
    from memfabric_hybrid import offload

    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    config = offload.OffloadConfig()
    config.device_id = rank
    config.reserve_size = _GIB
    config.alloc_size = _GIB if rank == 0 else 0
    config.world_size = _WORLD_SIZE
    config.rank_id = rank
    config.scene = offload.Scene.SHARED
    config.store_url = store_url
    print(f"DP{rank} initialize alloc_size={config.alloc_size}", flush=True)
    status = offload.initialize(config)
    assert status == 0, f"DP{rank} offload.initialize failed: {status}"

    try:
        page_size = mmap.PAGESIZE
        if rank == 0:
            owner = offload.empty([_WORLD_SIZE * page_size], dtype=torch.uint8, pin_memory=True)
            owner_address.value = owner.data_ptr()
            assert owner_address.value % page_size == 0
            owner_device_address.value = offload.get_dva(owner_address.value)
            assert owner_device_address.value, "DP0 has no device mapping for the shared slab"
        barrier.wait(timeout=60)

        # The existing TP pool uses the common VA for legacy VMM imports.
        # With alloc_size=0, legacy get_dva only looks at the empty local segment.
        common_va = owner_device_address.value == owner_address.value
        if rank == 0 or common_va:
            device_base = owner_device_address.value
        else:
            device_base = offload.get_dva(owner_address.value)
        assert device_base, f"DP{rank} has no device mapping for the shared slab"
        print(f"DP{rank} device mapping resolved, common_va={common_va}", flush=True)

        source = _pattern(rank, page_size).to(device)
        local_page = device_base + rank * page_size
        _sparse_copy(offload, source.data_ptr(), local_page, page_size, device)
        print(f"DP{rank} wrote and synchronized {page_size} bytes", flush=True)
        barrier.wait(timeout=60)

        peer = 1 - rank
        peer_page = device_base + peer * page_size
        restored = torch.empty_like(source)
        restored.fill_(0xA5)
        _sparse_copy(offload, peer_page, restored.data_ptr(), page_size, device)
        expected = _pattern(peer, page_size)
        actual = restored.cpu()
        mismatch = torch.count_nonzero(actual != expected).item()
        assert mismatch == 0, f"DP{rank} reading DP{peer}: {mismatch}/{page_size} mismatched bytes"
        print(f"DP{rank} read DP{peer}: {page_size}/{page_size} bytes matched", flush=True)
        barrier.wait(timeout=60)
    finally:
        torch.npu.synchronize()
        offload.uninitialize()


def test_memfabric_dp_peers_can_write_and_read_shared_host_pages():
    import torch_npu  # noqa: F401

    assert torch.npu.device_count() == _WORLD_SIZE, "this test requires two visible NPUs"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(_WORLD_SIZE)
    owner_address = ctx.Value("Q", 0)
    owner_device_address = ctx.Value("Q", 0)
    mp.spawn(
        _worker, args=(f"tcp://127.0.0.1:{port}", barrier, owner_address, owner_device_address), nprocs=_WORLD_SIZE
    )
