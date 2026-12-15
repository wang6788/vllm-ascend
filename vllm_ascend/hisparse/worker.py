# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    def initialize(
        self,
        cache_handles,
        cache_layer_names,
        max_num_reqs,
        host_num_blocks,
        device,
        pinned_host_pools,
        *,
        shared_host_region=None,
        is_host_writer=True,
        host_leader_rank: int = 0,
    ):
        pool = cache_handles[0].runtime.host_pool
        # Native DP mappings have a local CPU address even on TP followers.
        # Only a MemFabric follower restores via its imported device mapping.
        self._restore_mapping = None
        if getattr(self.kv_cache_config, "hisparse_host_pool_session", None) is not None:
            if shared_host_region is None:
                raise ValueError("Ascend HiSparse DP shared host pool requires a shared CPU mmap")
        elif shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            shared_host_region = manager.shared_region
            is_host_writer = manager.is_host_writer
            host_leader_rank = 0
            if shared_host_region is not None and not is_host_writer:
                self._restore_mapping = shared_host_region.base_tensor._hisparse_registration

        # Use local events on Ascend. TP visibility is ordered by the broadcast below.
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
        )
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = shared_host_region
        self._host_leader_rank = host_leader_rank
        sync_tp_writes = shared_host_region is not None and pool.vllm_config.parallel_config.tensor_parallel_size > 1
        self._host_write_sync = torch.zeros(1, dtype=torch.int32, device=device) if sync_tp_writes else None

    def _init_dma(self):
        super()._init_dma()
        initialize_worker_dma(self)

    def _restore_pages(self, transfers):
        with self.backend.host_to_device_dma(self._restore_mapping):
            super()._restore_pages(transfers)

    def invalidate_blocks(self, block_ids, request_state_indices):
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def _finish_previous_step(self) -> None:
        super()._finish_previous_step()
        if self._host_write_sync is not None:
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            _core.get_tp_group().broadcast(self._host_write_sync, src=self._host_leader_rank)
