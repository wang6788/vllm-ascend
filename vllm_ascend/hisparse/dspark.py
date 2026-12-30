# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSpark draft grouping for the shared HiSparse device pool."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, replace

from vllm.config import VllmConfig
from vllm.v1.core import kv_cache_planning
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheGroupRole, KVCacheLayerConfig

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec


@dataclass
class DSparkKVCacheGroup(KVCacheGroup):
    # Keep global ownership and the kernel layout when Core projects onto a PP rank.
    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: bool = field(default=False, compare=False)
    backing_layers: dict[str, str] = field(default_factory=dict, compare=False)
    draft_kernel_spec: AttentionSpec | None = None

    @classmethod
    def from_group(cls, group: KVCacheGroup, **kwargs) -> DSparkKVCacheGroup:
        return cls(**{f.name: getattr(group, f.name) for f in fields(KVCacheGroup)}, **kwargs)


def select_hisparse_groups_for_dspark(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    baseline: list[KVCacheGroup],
    builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    *,
    pack_groups: Callable[[list[KVCacheGroup]], list[KVCacheGroup]] | None = None,
) -> list[KVCacheGroup]:
    """Regroup draft layers when doing so saves device bytes per request."""
    # Even a single draft layer can be packed without regrouping.
    packed_baseline = pack_groups(baseline) if pack_groups is not None else baseline
    if not _supports_hisparse_dspark_regrouping(vllm_config):
        return packed_baseline

    # Build candidates from the original layer specs and managers.
    split = _split_baseline_groups(layer_configs, baseline)
    if split is None:
        return packed_baseline
    return _pick_best_draft_groups(vllm_config, packed_baseline, *split, builder=builder, pack_groups=pack_groups)


def _hisparse_device_cost(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
    builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
) -> tuple[int, int]:
    """Return Core's estimated device bytes per request and shared block stride."""
    if builder is None:
        builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    device_bytes = kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups)
    stride = kv_cache_planning._pool_bytes_per_block(vllm_config, groups)
    return device_bytes, stride


def _supports_hisparse_dspark_regrouping(vllm_config: VllmConfig) -> bool:
    """Check whether HiSparse and block-outermost hybrid KV cache layout are enabled."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    has_hisparse = transfer is not None and (
        transfer.has_connector("HiSparseConnector")
        if hasattr(transfer, "has_connector")
        else getattr(transfer, "kv_connector", None) == "HiSparseConnector"
    )
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    return (
        has_hisparse
        and getattr(layout, "is_block_outermost", False)
        and not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
    )


def _split_baseline_groups(
    layer_configs: dict[str, KVCacheLayerConfig],
    baseline: list[KVCacheGroup],
) -> tuple[list[KVCacheGroup], dict[str, KVCacheLayerConfig], bool] | None:
    """Separate non-draft groups from baseline and extract resolved regroupable draft layers."""
    draft_names = {name for name, layer in layer_configs.items() if layer.is_draft}
    if len(draft_names) < 2:
        return None

    non_draft_groups: list[KVCacheGroup] = []
    draft_groups: list[KVCacheGroup] = []
    draft_layers: dict[str, KVCacheLayerConfig] = {}
    for group in baseline:
        if draft_names.isdisjoint(group.kv_cache_specs):
            non_draft_groups.append(group)
            continue
        if group.host_resident or group.role is not KVCacheGroupRole.DEFAULT:
            return None
        if not draft_names.issuperset(group.kv_cache_specs):
            return None
        draft_groups.append(group)
        for name, spec in group.kv_cache_specs.items():
            draft_layers[name] = replace(layer_configs[name], spec=spec, manager_config=group.manager_config)

    if not draft_groups or draft_layers.keys() != draft_names:
        return None
    enable_kv_transfer = draft_groups[0].enable_kv_transfer
    if any(group.enable_kv_transfer != enable_kv_transfer for group in draft_groups):
        return None
    return non_draft_groups, draft_layers, enable_kv_transfer


def _pick_best_draft_groups(
    vllm_config: VllmConfig,
    baseline: list[KVCacheGroup],
    non_draft_groups: list[KVCacheGroup],
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
    builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
    *,
    pack_groups: Callable[[list[KVCacheGroup]], list[KVCacheGroup]] | None = None,
) -> list[KVCacheGroup]:
    """Return the full layout so the Indexer budget matches the selected draft groups."""
    # C8 retains its bound pages; dense indexers require a whole-page shared stride.
    indexer_pages = {
        spec.page_size_bytes
        for group in non_draft_groups
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
        for spec in group.kv_cache_specs.values()
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not spec.cache_sparse_li_c8
    }
    baseline_cost = _hisparse_device_cost(vllm_config, baseline, builder=builder)
    candidates = (
        _uniform_candidates(non_draft_groups, draft_layers, enable_kv_transfer, packed=pack_groups is not None)
        if _are_uniform_draft_layers(draft_layers)
        else _non_uniform_candidates(draft_layers, enable_kv_transfer)
    )

    baseline_bytes = baseline_cost[0]
    best_cost = baseline_cost
    best_groups = baseline
    for candidate in candidates:
        groups = [*non_draft_groups, *candidate]
        if pack_groups is not None:
            groups = pack_groups(groups)
        cost = _hisparse_device_cost(vllm_config, groups, builder=builder)
        if _is_better_cost(cost, baseline_bytes, best_cost, indexer_pages):
            best_cost = cost
            best_groups = groups
    return best_groups


def _are_uniform_draft_layers(draft_layers: dict[str, KVCacheLayerConfig]) -> bool:
    sample = next(iter(draft_layers.values()))
    return all(
        layer.manager_config == sample.manager_config
        and layer.spec.block_size == sample.spec.block_size
        and layer.spec.dcp_sharded == sample.spec.dcp_sharded
        and layer.spec.page_size_bytes == sample.spec.page_size_bytes
        for layer in draft_layers.values()
    )


def _is_better_cost(
    cost: tuple[int, int],
    baseline_bytes: int,
    best_cost: tuple[int, int],
    indexer_pages: set[int],
) -> bool:
    device_bytes, stride = cost
    # Never regroup unless device KV bytes per request strictly drop below baseline.
    if device_bytes >= baseline_bytes:
        return False
    if cost >= best_cost:
        return False
    return not any(stride % page for page in indexer_pages)


def _uniform_candidates(
    non_draft_groups: list[KVCacheGroup],
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
    *,
    packed: bool = False,
) -> Iterator[list[KVCacheGroup]]:
    """Generate equal-slice candidate groupings for uniform draft layers."""
    fixed_page_bytes = max((group.page_size_bytes for group in non_draft_groups if not group.host_resident), default=0)
    unit_bytes = next(iter(draft_layers.values())).spec.page_size_bytes
    n = len(draft_layers)
    # With packing, smaller groups can fit more pages at the same stride.
    min_per_group = 1 if packed else min(n, max(1, fixed_page_bytes // unit_bytes))
    items = list(draft_layers.items())
    for per_group in range(min_per_group, n + 1):
        yield [
            KVCacheGroup.from_layers(dict(items[i : i + per_group]), enable_kv_transfer=enable_kv_transfer)
            for i in range(0, n, per_group)
        ]


def _non_uniform_candidates(
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
) -> list[list[KVCacheGroup]]:
    """Generate fully-split and one-group-per-compatible-bucket candidates for non-uniform draft layers."""
    buckets: dict[tuple, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer in draft_layers.items():
        buckets[(layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded)][name] = layer
    return [
        [
            KVCacheGroup.from_layers({name: layer}, enable_kv_transfer=enable_kv_transfer)
            for name, layer in draft_layers.items()
        ],
        [KVCacheGroup.from_layers(layers, enable_kv_transfer=enable_kv_transfer) for layers in buckets.values()],
    ]
