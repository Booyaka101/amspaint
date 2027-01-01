"""Fast NumPy/SciPy Z-layer AMS swap counting and deterministic island cleanup."""

from __future__ import annotations

import heapq
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from amspaint.presets.spools import hex_to_rgb_f32, normalize_hex_color
from amspaint.segment.texture_painter import ciede2000, srgb_to_lab

if TYPE_CHECKING:
    from amspaint.presets.spools import SpoolRack


def _downsample_layer_profile(active_spools_per_layer: np.ndarray, max_bins: int = 160) -> list[int]:
    """Compress per-layer active spool counts into at most ``max_bins`` max-pooled bars."""
    n = int(active_spools_per_layer.size)
    if n == 0:
        return []
    if n <= max_bins:
        return active_spools_per_layer.astype(int).tolist()
    edges = np.linspace(0, n, max_bins + 1, dtype=np.int64)
    profile: list[int] = []
    for i in range(max_bins):
        s = int(edges[i])
        e = int(edges[i + 1])
        if e <= s:
            e = min(n, s + 1)
        profile.append(int(active_spools_per_layer[s:e].max()))
    return profile


@dataclass(slots=True)
class SwapStats:
    """Slice-layer AMS filament swap and purge waste statistics."""

    total_swaps: int
    swap_affected_layers: int
    total_layers: int
    layer_height_mm: float
    active_spools_per_layer: np.ndarray
    unique_spools_used: list[int]
    estimated_purge_grams: float
    estimated_extra_time_s: float
    flush_grams_per_swap: float
    swap_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_swaps": self.total_swaps,
            "swap_affected_layers": self.swap_affected_layers,
            "total_layers": self.total_layers,
            "layer_height_mm": self.layer_height_mm,
            "unique_spools_used": self.unique_spools_used,
            "estimated_purge_grams": round(self.estimated_purge_grams, 3),
            "estimated_extra_time_s": round(self.estimated_extra_time_s, 1),
            "flush_grams_per_swap": self.flush_grams_per_swap,
            "swap_seconds": self.swap_seconds,
            "layer_swap_profile": _downsample_layer_profile(self.active_spools_per_layer),
        }


@dataclass(frozen=True, slots=True)
class IslandInfo:
    """Connected-component region metadata for one contiguous spool island."""

    island_id: int
    slot: int
    face_count: int
    area_mm2: float
    occlusion_score: float
    z_min_mm: float
    z_max_mm: float
    dominant_neighbor_slot: int | None


@dataclass(slots=True)
class OptimizationResult:
    """Structured result returned by ``merge_small_islands``."""

    before_swaps: int
    after_swaps: int
    swaps_saved: int
    pct_saved: float
    purge_grams_saved: float
    extra_time_saved_s: float
    merged_island_count: int
    initial_island_count: int
    remaining_island_count: int
    before_stats: SwapStats
    after_stats: SwapStats
    updated_face_slots: np.ndarray
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_swaps": self.before_swaps,
            "after_swaps": self.after_swaps,
            "swaps_saved": self.swaps_saved,
            "pct_saved": round(self.pct_saved, 2),
            "purge_grams_saved": round(self.purge_grams_saved, 3),
            "extra_time_saved_s": round(self.extra_time_saved_s, 1),
            "merged_island_count": self.merged_island_count,
            "initial_island_count": self.initial_island_count,
            "remaining_island_count": self.remaining_island_count,
            "before_stats": self.before_stats.to_dict(),
            "after_stats": self.after_stats.to_dict(),
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _normalize_slider(target_swaps_slider: float) -> float:
    val = float(target_swaps_slider)
    if val <= 0.0:
        return 0.0
    if val > 1.0:
        val = val / 100.0
    return min(1.0, val)


def _compute_layer_bounds(
    tri_z_min: np.ndarray,
    tri_z_max: np.ndarray,
    layer_height_mm: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    if layer_height_mm <= 0.0:
        raise ValueError(f"layer_height_mm must be > 0, got {layer_height_mm}")
    if tri_z_min.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            0,
            0.0,
        )

    z0 = float(tri_z_min.min())
    z1 = float(tri_z_max.max())
    span = max(0.0, z1 - z0)
    if span <= 1e-9:
        n_layers = 1
    else:
        n_layers = max(1, min(int(np.ceil(span / layer_height_mm)), 200_000))

    l0 = np.floor((tri_z_min - z0) / layer_height_mm).astype(np.int32)
    l1 = np.floor((tri_z_max - z0 - 1e-9) / layer_height_mm).astype(np.int32)
    l0 = np.clip(l0, 0, n_layers - 1)
    l1 = np.clip(np.maximum(l0, l1), 0, n_layers - 1)
    return l0, l1, n_layers, z0


def _build_layer_active_matrix(
    l0: np.ndarray,
    l1: np.ndarray,
    face_slots: np.ndarray,
    n_layers: int,
    min_slots: int = 0,
) -> tuple[np.ndarray, int]:
    """Compute boolean ``(n_layers, n_slots)`` active-spool occupancy via difference array."""
    if l0.size == 0 or n_layers == 0:
        return np.zeros((max(0, n_layers), max(0, min_slots)), dtype=bool), max(0, min_slots)

    valid = face_slots >= 0
    if not np.any(valid):
        return np.zeros((n_layers, max(0, min_slots)), dtype=bool), max(0, min_slots)

    v_l0 = l0[valid]
    v_l1 = l1[valid]
    v_slots = face_slots[valid].astype(np.int64, copy=False)
    n_slots = max(int(v_slots.max()) + 1, int(min_slots))

    # Difference array via bincount gives exact per-(layer, slot) active counts in <1ms.
    buf_len = (n_layers + 1) * n_slots
    start_idx = v_l0.astype(np.int64) * n_slots + v_slots
    end_idx = (v_l1.astype(np.int64) + 1) * n_slots + v_slots
    diff = np.bincount(start_idx, minlength=buf_len) - np.bincount(
        end_idx, minlength=buf_len
    )
    layer_counts = np.cumsum(diff.reshape(n_layers + 1, n_slots)[:-1], axis=0)
    return layer_counts > 0, n_slots


def _count_swaps_from_bins(
    l0: np.ndarray,
    l1: np.ndarray,
    face_slots: np.ndarray,
    n_layers: int,
    layer_height_mm: float,
    flush_grams_per_swap: float,
    swap_seconds: float,
) -> SwapStats:
    if l0.size == 0 or n_layers == 0:
        return SwapStats(
            total_swaps=0,
            swap_affected_layers=0,
            total_layers=0,
            layer_height_mm=layer_height_mm,
            active_spools_per_layer=np.zeros(0, dtype=np.int32),
            unique_spools_used=[],
            estimated_purge_grams=0.0,
            estimated_extra_time_s=0.0,
            flush_grams_per_swap=flush_grams_per_swap,
            swap_seconds=swap_seconds,
        )

    layer_active, n_slots = _build_layer_active_matrix(l0, l1, face_slots, n_layers)
    if n_slots == 0:
        return SwapStats(
            total_swaps=0,
            swap_affected_layers=0,
            total_layers=n_layers,
            layer_height_mm=layer_height_mm,
            active_spools_per_layer=np.zeros(n_layers, dtype=np.int32),
            unique_spools_used=[],
            estimated_purge_grams=0.0,
            estimated_extra_time_s=0.0,
            flush_grams_per_swap=flush_grams_per_swap,
            swap_seconds=swap_seconds,
        )

    active_per_layer = layer_active.sum(axis=1, dtype=np.int32)

    if n_slots <= 63:
        bit_weights = (1 << np.arange(n_slots, dtype=np.uint64))
        masks = (layer_active.astype(np.uint64) * bit_weights).sum(axis=1).tolist()
        total_swaps, swap_affected_layers = _dp_swaps_int_masks(masks)
    else:
        total_swaps, swap_affected_layers = _dp_swaps_generic(layer_active)

    used_spools = [int(s) for s in np.flatnonzero(layer_active.any(axis=0))]
    return SwapStats(
        total_swaps=total_swaps,
        swap_affected_layers=swap_affected_layers,
        total_layers=n_layers,
        layer_height_mm=layer_height_mm,
        active_spools_per_layer=active_per_layer,
        unique_spools_used=used_spools,
        estimated_purge_grams=float(total_swaps) * flush_grams_per_swap,
        estimated_extra_time_s=float(total_swaps) * swap_seconds,
        flush_grams_per_swap=flush_grams_per_swap,
        swap_seconds=swap_seconds,
    )


def _dp_swaps_int_masks(masks: list[int]) -> tuple[int, int]:
    """Exact minimum-swap DP across Z layers using integer bitmasks."""
    swaps = 0
    swap_layers = 0
    possible_ends = 0
    initialized = False

    for mask in masks:
        if mask == 0:
            continue
        k = mask.bit_count()
        if not initialized:
            initialized = True
            swaps += k - 1
            if k >= 2:
                swap_layers += 1
            possible_ends = mask
            continue

        overlap = possible_ends & mask
        if k == 1:
            if overlap == 0:
                swaps += 1
                swap_layers += 1
            possible_ends = mask
        else:
            swap_layers += 1
            if overlap != 0:
                swaps += k - 1
                if overlap.bit_count() == 1:
                    possible_ends = mask ^ overlap
                else:
                    possible_ends = mask
            else:
                swaps += k
                possible_ends = mask

    return swaps, swap_layers


def _dp_swaps_generic(layer_active: np.ndarray) -> tuple[int, int]:
    """Fallback exact minimum-swap DP for >63 spool slots."""
    swaps = 0
    swap_layers = 0
    possible_ends: set[int] = set()
    initialized = False

    for row in layer_active:
        active = {int(i) for i in np.flatnonzero(row)}
        if not active:
            continue
        k = len(active)
        if not initialized:
            initialized = True
            swaps += k - 1
            if k >= 2:
                swap_layers += 1
            possible_ends = active
            continue

        overlap = possible_ends & active
        if k == 1:
            if not overlap:
                swaps += 1
                swap_layers += 1
            possible_ends = active
        else:
            swap_layers += 1
            if overlap:
                swaps += k - 1
                possible_ends = active - overlap if len(overlap) == 1 else active
            else:
                swaps += k
                possible_ends = active

    return swaps, swap_layers


class SwapPlanner:
    """Caches mesh topology & Z-layer bins for fast interactive swap optimization."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_slots: np.ndarray,
        layer_height_mm: float = 0.20,
        flush_grams_per_swap: float = 0.45,
        swap_seconds: float = 38.0,
        flush_matrix_mm3: np.ndarray | None = None,
        rack: SpoolRack | None = None,
    ) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.face_slots = np.asarray(face_slots, dtype=np.int32).copy()
        self.layer_height_mm = float(layer_height_mm)
        self.flush_grams_per_swap = float(flush_grams_per_swap)
        self.swap_seconds = float(swap_seconds)
        self.rack = rack
        self.flush_matrix_mm3 = (
            _validate_flush_matrix(flush_matrix_mm3) if flush_matrix_mm3 is not None else None
        )

        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (N, 3), got {self.vertices.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (M, 3), got {self.faces.shape}")
        if self.face_slots.shape != (self.faces.shape[0],):
            raise ValueError(
                f"face_slots must have shape ({self.faces.shape[0]},), got {self.face_slots.shape}"
            )

        self.n_faces = int(self.faces.shape[0])
        self._precompute_geometry()

    def _precompute_geometry(self) -> None:
        if self.n_faces == 0:
            self.tri_area = np.empty(0, dtype=np.float64)
            self.tri_centroids = np.empty((0, 3), dtype=np.float64)
            self.tri_occlusion = np.empty(0, dtype=np.float64)
            self.tri_z_min = np.empty(0, dtype=np.float64)
            self.tri_z_max = np.empty(0, dtype=np.float64)
            self.l0 = np.empty(0, dtype=np.int32)
            self.l1 = np.empty(0, dtype=np.int32)
            self.n_layers = 0
            self.z0 = 0.0
            self.total_area_mm2 = 0.0
            self.adj_u = np.empty(0, dtype=np.int32)
            self.adj_v = np.empty(0, dtype=np.int32)
            self.adj_len = np.empty(0, dtype=np.float64)
            return

        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        self.tri_centroids = (v0 + v1 + v2) / 3.0
        cross = np.cross(v1 - v0, v2 - v0)
        norm_len = np.linalg.norm(cross, axis=1)
        self.tri_area = 0.5 * norm_len
        self.total_area_mm2 = float(self.tri_area.sum())

        nz = cross[:, 2] / np.maximum(norm_len, 1e-12)
        tri_z = self.vertices[self.faces, 2]
        self.tri_z_min = tri_z.min(axis=1)
        self.tri_z_max = tri_z.max(axis=1)
        tri_z_mid = tri_z.mean(axis=1)

        self.l0, self.l1, self.n_layers, self.z0 = _compute_layer_bounds(
            self.tri_z_min, self.tri_z_max, self.layer_height_mm
        )
        z_span = max(float(self.tri_z_max.max()) - self.z0, 1e-6)
        height_frac = (tri_z_mid - self.z0) / z_span
        downward = np.clip(-nz, 0.0, 1.0)
        bottom_proximity = np.clip(1.0 - height_frac / 0.15, 0.0, 1.0)
        self.tri_occlusion = 0.70 * downward + 0.30 * downward * bottom_proximity

        # Build undirected manifold/non-manifold edge pairs once.
        e01 = self.faces[:, [0, 1]]
        e12 = self.faces[:, [1, 2]]
        e20 = self.faces[:, [2, 0]]
        edges = np.vstack((e01, e12, e20))
        edge_faces = np.tile(np.arange(self.n_faces, dtype=np.int32), 3)

        u = np.minimum(edges[:, 0], edges[:, 1])
        v = np.maximum(edges[:, 0], edges[:, 1])
        edge_lens = np.linalg.norm(self.vertices[u] - self.vertices[v], axis=1)

        stride = int(self.vertices.shape[0]) + 1
        keys = u * stride + v
        order = np.argsort(keys, kind="quicksort")
        keys_s = keys[order]
        faces_s = edge_faces[order]
        lens_s = edge_lens[order]

        same = keys_s[:-1] == keys_s[1:]
        idx = np.flatnonzero(same)
        raw_u = faces_s[idx]
        raw_v = faces_s[idx + 1]
        raw_len = lens_s[idx]

        non_self = raw_u != raw_v
        self.adj_u = raw_u[non_self]
        self.adj_v = raw_v[non_self]
        self.adj_len = raw_len[non_self]

    def set_layer_height(self, layer_height_mm: float) -> None:
        """Update slice layer height and re-bin triangles without rebuilding mesh edges."""
        if layer_height_mm <= 0.0:
            raise ValueError(f"layer_height_mm must be > 0, got {layer_height_mm}")
        self.layer_height_mm = float(layer_height_mm)
        self.l0, self.l1, self.n_layers, self.z0 = _compute_layer_bounds(
            self.tri_z_min, self.tri_z_max, self.layer_height_mm
        )

    def analyze(self, face_slots: np.ndarray | None = None) -> SwapStats:
        """Compute slice-layer AMS swap and purge waste stats."""
        slots = self.face_slots if face_slots is None else np.asarray(face_slots, dtype=np.int32)
        return _count_swaps_from_bins(
            self.l0,
            self.l1,
            slots,
            self.n_layers,
            self.layer_height_mm,
            self.flush_grams_per_swap,
            self.swap_seconds,
        )

    def plan_swap_order(
        self,
        flush_matrix_mm3: np.ndarray | None = None,
        *,
        rack: SpoolRack | None = None,
        flush_config: FlushVolumeConfig | None = None,
        face_slots: np.ndarray | None = None,
    ) -> LayerSwapPlan:
        """Compute exact per-layer filament ordering minimizing asymmetric purge volume."""
        slots = self.face_slots if face_slots is None else np.asarray(face_slots, dtype=np.int32)
        cfg = flush_config or FlushVolumeConfig()
        resolved_matrix: np.ndarray | None = flush_matrix_mm3
        if resolved_matrix is None:
            use_rack = rack or self.rack
            if use_rack is not None:
                resolved_matrix = compute_rack_flush_volumes(use_rack, config=cfg).matrix_mm3
            elif self.flush_matrix_mm3 is not None:
                resolved_matrix = self.flush_matrix_mm3
        if resolved_matrix is None:
            raise ValueError("plan_swap_order requires flush_matrix_mm3 or a SpoolRack")

        mat = _validate_flush_matrix(resolved_matrix)
        layer_active, _ = _build_layer_active_matrix(
            self.l0, self.l1, slots, self.n_layers, min_slots=mat.shape[0]
        )
        return optimize_layer_swap_order(
            layer_active,
            mat,
            filament_density_g_cm3=cfg.filament_density_g_cm3,
        )

    def _build_islands(
        self, slots: np.ndarray
    ) -> tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[int, float]],
    ]:
        if self.n_faces == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float64)
            return 0, empty_i, empty_i, empty_i, empty_f, empty_f, empty_i, empty_i, []

        if self.adj_u.size > 0:
            su = slots[self.adj_u]
            sv = slots[self.adj_v]
            same_slot = (su == sv) & (su >= 0)
            eu = self.adj_u[same_slot]
            ev = self.adj_v[same_slot]
            rows = np.concatenate((eu, ev))
            cols = np.concatenate((ev, eu))
            data = np.ones(rows.shape[0], dtype=np.int8)
            graph = sparse.csr_matrix((data, (rows, cols)), shape=(self.n_faces, self.n_faces))
            n_islands, island_ids = connected_components(graph, directed=False, return_labels=True)
            island_ids = island_ids.astype(np.int32, copy=False)
        else:
            same_slot = np.empty(0, dtype=bool)
            n_islands = self.n_faces
            island_ids = np.arange(self.n_faces, dtype=np.int32)

        island_face_count = np.bincount(island_ids, minlength=n_islands).astype(np.int32)
        island_area = np.bincount(island_ids, weights=self.tri_area, minlength=n_islands)
        island_occ = np.bincount(
            island_ids, weights=self.tri_area * self.tri_occlusion, minlength=n_islands
        ) / np.maximum(island_area, 1e-12)

        first_face = np.empty(n_islands, dtype=np.int32)
        first_face[island_ids[::-1]] = np.arange(self.n_faces - 1, -1, -1, dtype=np.int32)
        island_slot = slots[first_face].astype(np.int32)

        island_l0 = np.full(n_islands, self.n_layers, dtype=np.int32)
        island_l1 = np.zeros(n_islands, dtype=np.int32)
        np.minimum.at(island_l0, island_ids, self.l0)
        np.maximum.at(island_l1, island_ids, self.l1)

        rag_adj: list[dict[int, float]] = [{} for _ in range(n_islands)]
        if self.adj_u.size > 0:
            cross_mask = ~same_slot
            if np.any(cross_mask):
                iu = island_ids[self.adj_u[cross_mask]]
                iv = island_ids[self.adj_v[cross_mask]]
                blen = self.adj_len[cross_mask]
                valid_cross = (iu != iv) & (island_slot[iu] >= 0) & (island_slot[iv] >= 0)
                if np.any(valid_cross):
                    iu = iu[valid_cross].astype(np.int64)
                    iv = iv[valid_cross].astype(np.int64)
                    blen = blen[valid_cross]
                    a = np.minimum(iu, iv)
                    b = np.maximum(iu, iv)
                    pair_keys = a * n_islands + b
                    p_order = np.argsort(pair_keys, kind="quicksort")
                    pk_s = pair_keys[p_order]
                    bl_s = blen[p_order]
                    unique_mask = np.empty(pk_s.size, dtype=bool)
                    unique_mask[0] = True
                    unique_mask[1:] = pk_s[1:] != pk_s[:-1]
                    starts = np.flatnonzero(unique_mask)
                    summed_len = np.add.reduceat(bl_s, starts)
                    unique_pairs = pk_s[starts]
                    pa = (unique_pairs // n_islands).tolist()
                    pb = (unique_pairs % n_islands).tolist()
                    weights = summed_len.tolist()
                    for u_isl, v_isl, w in zip(pa, pb, weights):
                        rag_adj[u_isl][v_isl] = w
                        rag_adj[v_isl][u_isl] = w

        return (
            n_islands,
            island_ids,
            island_slot,
            island_face_count,
            island_area,
            island_occ,
            island_l0,
            island_l1,
            rag_adj,
        )

    def inspect_islands(self, face_slots: np.ndarray | None = None) -> list[IslandInfo]:
        """Return connected-component islands with area, occlusion, and dominant neighbor."""
        slots = self.face_slots if face_slots is None else np.asarray(face_slots, dtype=np.int32)
        (
            n_islands,
            island_ids,
            island_slot,
            island_faces,
            island_area,
            island_occ,
            _,
            _,
            rag_adj,
        ) = self._build_islands(slots)

        if n_islands == 0:
            return []

        isl_z_min = np.full(n_islands, np.inf, dtype=np.float64)
        isl_z_max = np.full(n_islands, -np.inf, dtype=np.float64)
        np.minimum.at(isl_z_min, island_ids, self.tri_z_min)
        np.maximum.at(isl_z_max, island_ids, self.tri_z_max)

        results: list[IslandInfo] = []
        for idx in range(n_islands):
            slot = int(island_slot[idx])
            nbs = rag_adj[idx]
            dom_slot: int | None = None
            if nbs:
                by_slot: dict[int, float] = {}
                slot_area: dict[int, float] = {}
                for nb, w in nbs.items():
                    ns = int(island_slot[nb])
                    if ns != slot and ns >= 0:
                        by_slot[ns] = by_slot.get(ns, 0.0) + w
                        slot_area[ns] = slot_area.get(ns, 0.0) + float(island_area[nb])
                if by_slot:
                    dom_slot = max(
                        by_slot,
                        key=lambda s: (by_slot[s], slot_area[s], -s),
                    )
            results.append(
                IslandInfo(
                    island_id=idx,
                    slot=slot,
                    face_count=int(island_faces[idx]),
                    area_mm2=float(island_area[idx]),
                    occlusion_score=float(island_occ[idx]),
                    z_min_mm=float(isl_z_min[idx]),
                    z_max_mm=float(isl_z_max[idx]),
                    dominant_neighbor_slot=dom_slot,
                )
            )
        return results

    def merge_small_islands(
        self,
        min_faces: int = 12,
        min_area_mm2: float = 4.0,
        target_swaps_slider: float = 0.5,
        face_slots: np.ndarray | None = None,
    ) -> OptimizationResult:
        """Deterministically merge tiny, noisy, or underside islands into dominant neighbors."""
        t0 = time.perf_counter()
        base_slots = (
            self.face_slots.copy()
            if face_slots is None
            else np.asarray(face_slots, dtype=np.int32).copy()
        )
        before_stats = self.analyze(base_slots)
        slider = _normalize_slider(target_swaps_slider)

        if self.n_faces == 0:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return OptimizationResult(
                before_swaps=0,
                after_swaps=0,
                swaps_saved=0,
                pct_saved=0.0,
                purge_grams_saved=0.0,
                extra_time_saved_s=0.0,
                merged_island_count=0,
                initial_island_count=0,
                remaining_island_count=0,
                before_stats=before_stats,
                after_stats=before_stats,
                updated_face_slots=base_slots,
                elapsed_ms=elapsed,
            )

        (
            n_islands,
            island_ids,
            island_slot,
            island_faces,
            island_area,
            island_occ,
            island_l0,
            island_l1,
            rag_adj,
        ) = self._build_islands(base_slots)

        if (min_faces <= 0 and min_area_mm2 <= 0.0 and slider <= 0.0) or n_islands <= 1:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return OptimizationResult(
                before_swaps=before_stats.total_swaps,
                after_swaps=before_stats.total_swaps,
                swaps_saved=0,
                pct_saved=0.0,
                purge_grams_saved=0.0,
                extra_time_saved_s=0.0,
                merged_island_count=0,
                initial_island_count=n_islands,
                remaining_island_count=n_islands,
                before_stats=before_stats,
                after_stats=before_stats,
                updated_face_slots=base_slots,
                elapsed_ms=elapsed,
            )

        # Connect isolated multi-shell islands to nearest different-slot island via spatial fallback.
        isolated = [r for r in range(n_islands) if not rag_adj[r] and island_slot[r] >= 0]
        if isolated:
            weighted_c = np.zeros((n_islands, 3), dtype=np.float64)
            for dim in range(3):
                weighted_c[:, dim] = np.bincount(
                    island_ids,
                    weights=self.tri_area * self.tri_centroids[:, dim],
                    minlength=n_islands,
                )
            island_centroids = weighted_c / np.maximum(island_area[:, None], 1e-12)
            tree = cKDTree(island_centroids)
            k_probe = min(n_islands, 24)
            dists_all, idxs_all = tree.query(island_centroids[isolated], k=k_probe)
            for row_idx, r in enumerate(isolated):
                cur_s = int(island_slot[r])
                d_row = np.atleast_1d(dists_all[row_idx])
                i_row = np.atleast_1d(idxs_all[row_idx])
                chosen_nb: int | None = None
                chosen_dist = 1.0
                for dist_val, cand_nb in zip(d_row, i_row):
                    nb_int = int(cand_nb)
                    if nb_int != r and island_slot[nb_int] >= 0 and island_slot[nb_int] != cur_s:
                        chosen_nb = nb_int
                        chosen_dist = float(dist_val)
                        break
                if chosen_nb is None:
                    diff_mask = (island_slot >= 0) & (island_slot != cur_s)
                    if np.any(diff_mask):
                        cand_ids = np.flatnonzero(diff_mask)
                        d_vec = np.linalg.norm(island_centroids[cand_ids] - island_centroids[r], axis=1)
                        best_pos = int(np.argmin(d_vec))
                        chosen_nb = int(cand_ids[best_pos])
                        chosen_dist = float(d_vec[best_pos])
                if chosen_nb is not None:
                    w = 1e-3 / max(chosen_dist, 1e-3)
                    rag_adj[r][chosen_nb] = w
                    rag_adj[chosen_nb][r] = w

        root_slot = island_slot.tolist()
        root_faces = island_faces.tolist()
        root_area = island_area.tolist()
        root_occ = island_occ.tolist()
        root_l0 = island_l0.tolist()
        root_l1 = island_l1.tolist()
        alive = [True] * n_islands
        alive_count = n_islands
        parent = list(range(n_islands))

        def find_root(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def pick_dominant_target(r: int) -> tuple[int, int] | None:
            cur_slot = root_slot[r]
            nbs = rag_adj[r]
            if not nbs:
                return None
            slot_weight: dict[int, float] = {}
            slot_area: dict[int, float] = {}
            best_nb_per_slot: dict[int, tuple[tuple[float, float, int], int]] = {}
            for nb_raw, w in list(nbs.items()):
                nb = find_root(nb_raw)
                if nb == r or not alive[nb]:
                    continue
                ns = root_slot[nb]
                if ns < 0 or ns == cur_slot:
                    continue
                slot_weight[ns] = slot_weight.get(ns, 0.0) + w
                slot_area[ns] = slot_area.get(ns, 0.0) + root_area[nb]
                score = (w, root_area[nb], -nb)
                prev = best_nb_per_slot.get(ns)
                if prev is None or score > prev[0]:
                    best_nb_per_slot[ns] = (score, nb)
            if not slot_weight:
                return None
            best_slot = max(
                slot_weight,
                key=lambda s: (slot_weight[s], slot_area[s], -s),
            )
            return best_slot, best_nb_per_slot[best_slot][1]

        def contract(r: int, target: int) -> None:
            nonlocal alive_count
            alive[r] = False
            alive_count -= 1
            parent[r] = target
            total_a = root_area[target] + root_area[r]
            if total_a > 1e-12:
                root_occ[target] = (
                    root_occ[target] * root_area[target] + root_occ[r] * root_area[r]
                ) / total_a
            root_area[target] = total_a
            root_faces[target] += root_faces[r]
            root_l0[target] = min(root_l0[target], root_l0[r])
            root_l1[target] = max(root_l1[target], root_l1[r])

            r_nbs = rag_adj[r]
            t_nbs = rag_adj[target]
            t_nbs.pop(r, None)
            for nb_raw, w in r_nbs.items():
                nb = find_root(nb_raw)
                if nb == r or nb == target or not alive[nb]:
                    continue
                rag_adj[nb].pop(r, None)
                new_w = t_nbs.get(nb, 0.0) + w
                t_nbs[nb] = new_w
                rag_adj[nb][target] = new_w
            r_nbs.clear()

        eff_min_faces = round(min_faces * (1.0 + 1.5 * slider))
        eff_min_area = float(min_area_mm2) * (1.0 + 1.5 * slider)
        hidden_face_cap = max(eff_min_faces * 2, round(20 + 60 * slider))
        hidden_area_cap = max(eff_min_area * 2.5, 8.0 + 32.0 * slider)
        # Preserve intentional small accent parts at low slider values; scale merge cap with slider.
        aggr = (max(0.0, (slider - 0.35) / 0.65)) ** 1.6
        major_area_floor = max(eff_min_area, (0.006 + 0.024 * slider + 0.18 * aggr) * self.total_area_mm2)
        major_face_floor = max(
            eff_min_faces,
            round(40 + 160 * slider + 160 * aggr),
            int((0.005 + 0.015 * slider + 0.20 * aggr) * self.n_faces),
        )
        max_merge_area = (0.004 + 0.030 * slider + 0.30 * aggr) * self.total_area_mm2

        def is_threshold_candidate(r: int) -> bool:
            if alive_count <= 1 or not alive[r] or root_slot[r] < 0 or not rag_adj[r]:
                return False
            f = root_faces[r]
            a = root_area[r]
            if f < eff_min_faces or a < eff_min_area:
                return True
            # Do not swallow major bottom bases unless they are still small.
            return root_occ[r] >= 0.72 and (f < hidden_face_cap or a < hidden_area_cap) and a < 0.04 * self.total_area_mm2

        merged_count = 0
        heap: list[tuple[float, int, int]] = []
        for idx in range(n_islands):
            if is_threshold_candidate(idx):
                heapq.heappush(heap, (root_area[idx], root_faces[idx], idx))

        # Pass 1: deterministic smallest-first cleanup of noisy/tiny/hidden islands.
        while heap and alive_count > 1:
            _, _, r = heapq.heappop(heap)
            if not is_threshold_candidate(r):
                continue
            choice = pick_dominant_target(r)
            if choice is None:
                continue
            _, target = choice
            contract(r, target)
            merged_count += 1

        # Pass 2: purge-driven cleanup when target_swaps_slider > 0.
        if slider > 0.0 and before_stats.total_swaps > 0 and alive_count > 1:
            max_reduction_frac = 0.85 * slider
            target_swaps = round(before_stats.total_swaps * (1.0 - max_reduction_frac))

            def current_face_slots() -> np.ndarray:
                lut = np.empty(n_islands, dtype=np.int32)
                for i in range(n_islands):
                    lut[i] = root_slot[find_root(i)]
                return lut[island_ids]

            cur_slots = current_face_slots()
            cur_stats = self.analyze(cur_slots)
            cur_swaps = cur_stats.total_swaps

            if cur_swaps > target_swaps:
                # Rank remaining non-major islands by lowest visual impact per Z-layer span.
                candidates: list[tuple[float, int]] = []
                for idx in range(n_islands):
                    if not alive[idx] or root_slot[idx] < 0:
                        continue
                    if root_area[idx] >= major_area_floor and root_faces[idx] >= major_face_floor:
                        continue
                    if root_area[idx] >= max_merge_area:
                        continue
                    layer_span = max(1, root_l1[idx] - root_l0[idx] + 1)
                    vis_weight = max(0.15, 1.0 - 0.75 * root_occ[idx])
                    score = (root_area[idx] * vis_weight) / float(layer_span)
                    candidates.append((score, idx))

                candidates.sort(key=lambda item: (item[0], root_faces[item[1]], item[1]))
                batch_size = max(1, len(candidates) // 16)
                pending_snapshot = (list(parent), list(alive), alive_count, list(root_faces), list(root_area), list(root_occ), list(root_l0), list(root_l1))
                batch_merges = 0

                for pos, (_, cand) in enumerate(candidates):
                    if cur_swaps <= target_swaps or alive_count <= 1:
                        break
                    r = find_root(cand)
                    if not alive[r]:
                        continue
                    if (
                        (root_area[r] >= major_area_floor and root_faces[r] >= major_face_floor)
                        or root_area[r] >= max_merge_area
                    ):
                        continue
                    choice = pick_dominant_target(r)
                    if choice is None:
                        continue
                    _, target = choice
                    contract(r, target)
                    merged_count += 1
                    batch_merges += 1

                    is_batch_end = (batch_merges >= batch_size) or (pos == len(candidates) - 1)
                    if is_batch_end:
                        trial_slots = current_face_slots()
                        trial_stats = self.analyze(trial_slots)
                        if trial_stats.total_swaps <= cur_swaps:
                            cur_swaps = trial_stats.total_swaps
                            pending_snapshot = (
                                list(parent),
                                list(alive),
                                alive_count,
                                list(root_faces),
                                list(root_area),
                                list(root_occ),
                                list(root_l0),
                                list(root_l1),
                            )
                        else:
                            # Revert batch if it increased swaps.
                            (
                                parent,
                                alive,
                                alive_count,
                                root_faces,
                                root_area,
                                root_occ,
                                root_l0,
                                root_l1,
                            ) = pending_snapshot
                            merged_count -= batch_merges
                            break
                        batch_merges = 0

        lut = np.empty(n_islands, dtype=np.int32)
        remaining_roots: set[int] = set()
        for i in range(n_islands):
            r = find_root(i)
            lut[i] = root_slot[r]
            remaining_roots.add(r)

        updated_slots = lut[island_ids]
        after_stats = self.analyze(updated_slots)

        swaps_saved = before_stats.total_swaps - after_stats.total_swaps
        pct_saved = (
            (100.0 * swaps_saved / before_stats.total_swaps)
            if before_stats.total_swaps > 0
            else 0.0
        )
        purge_saved = before_stats.estimated_purge_grams - after_stats.estimated_purge_grams
        time_saved = before_stats.estimated_extra_time_s - after_stats.estimated_extra_time_s
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return OptimizationResult(
            before_swaps=before_stats.total_swaps,
            after_swaps=after_stats.total_swaps,
            swaps_saved=swaps_saved,
            pct_saved=pct_saved,
            purge_grams_saved=purge_saved,
            extra_time_saved_s=time_saved,
            merged_island_count=merged_count,
            initial_island_count=n_islands,
            remaining_island_count=len(remaining_roots),
            before_stats=before_stats,
            after_stats=after_stats,
            updated_face_slots=updated_slots,
            elapsed_ms=elapsed_ms,
        )


def compute_swap_stats(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_slots: np.ndarray,
    layer_height_mm: float = 0.20,
    flush_grams_per_swap: float = 0.45,
    swap_seconds: float = 38.0,
) -> SwapStats:
    """Compute AMS Z-layer filament swap statistics for ``(vertices, faces, face_slots)``."""
    v_arr = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    s_arr = np.asarray(face_slots, dtype=np.int32)
    if f_arr.size == 0:
        return _count_swaps_from_bins(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            s_arr,
            0,
            float(layer_height_mm),
            float(flush_grams_per_swap),
            float(swap_seconds),
        )
    tri_z = v_arr[f_arr, 2]
    l0, l1, n_layers, _ = _compute_layer_bounds(
        tri_z.min(axis=1), tri_z.max(axis=1), float(layer_height_mm)
    )
    return _count_swaps_from_bins(
        l0,
        l1,
        s_arr,
        n_layers,
        float(layer_height_mm),
        float(flush_grams_per_swap),
        float(swap_seconds),
    )


def merge_small_islands(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_slots: np.ndarray,
    min_faces: int = 12,
    min_area_mm2: float = 4.0,
    target_swaps_slider: float = 0.5,
    layer_height_mm: float = 0.20,
    flush_grams_per_swap: float = 0.45,
    swap_seconds: float = 38.0,
) -> OptimizationResult:
    """One-shot wrapper around :class:`SwapPlanner.merge_small_islands`."""
    planner = SwapPlanner(
        vertices=vertices,
        faces=faces,
        face_slots=face_slots,
        layer_height_mm=layer_height_mm,
        flush_grams_per_swap=flush_grams_per_swap,
        swap_seconds=swap_seconds,
    )
    return planner.merge_small_islands(
        min_faces=min_faces,
        min_area_mm2=min_area_mm2,
        target_swaps_slider=target_swaps_slider,
    )


# ---------------------------------------------------------------------------
# Asymmetric CIELAB Directional Flush Volumes & Exact Held-Karp Per-Layer TSP
# ---------------------------------------------------------------------------

MAX_EXACT_TSP_SLOTS = 16


def _format_flush_value(val: float) -> str:
    """Format a purge volume (mm^3) as a compact Bambu/Orca config float string."""
    rounded = round(float(val), 1)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(round(rounded))
    return f"{rounded:.1f}"


def _flush_vector_from_matrix(mat: np.ndarray, default_vector_mm3: float = 140.0) -> np.ndarray:
    """Derive Bambu/Orca ``2*K`` interleaved ``[unload_i, load_i]`` vector from a flush matrix."""
    k = int(mat.shape[0])
    if k == 1:
        return np.array([default_vector_mm3, default_vector_mm3], dtype=np.float64)
    row_mean = mat.sum(axis=1) / float(k - 1)
    col_mean = mat.sum(axis=0) / float(k - 1)
    vec = np.empty(2 * k, dtype=np.float64)
    vec[0::2] = np.round(0.5 * row_mean, 1)
    vec[1::2] = np.round(0.5 * col_mean, 1)
    return vec


def _validate_flush_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate and coerce an ``(N, N)`` non-negative finite purge volume matrix."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"flush_matrix_mm3 must be a non-empty square 2D array, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("flush_matrix_mm3 must contain only finite values")
    if np.any(arr < 0.0):
        raise ValueError("flush_matrix_mm3 entries must be >= 0")
    return arr


def validate_flush_matrix_for_slots(matrix: Any, expected_slots: int) -> np.ndarray:
    """Validate an ``(expected_slots, expected_slots)`` flush matrix with zero diagonal."""
    try:
        arr = _validate_flush_matrix(matrix)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    if arr.shape != (expected_slots, expected_slots):
        raise ValueError(
            f"flush_matrix_mm3 shape {arr.shape} does not match rack slot count "
            f"({expected_slots}, {expected_slots})"
        )
    if not np.allclose(np.diag(arr), 0.0):
        raise ValueError("flush_matrix_mm3 diagonal entries must be 0")
    return arr


@dataclass(frozen=True, slots=True)
class FlushVolumeConfig:
    """Physically grounded asymmetric CIELAB purge volume parameters."""

    min_flush_mm3: float = 107.0
    max_flush_mm3: float = 800.0
    base_flush_mm3: float = 107.0
    delta_e_scale: float = 2.2
    dark_to_light_gain: float = 3.2
    light_to_dark_discount: float = 0.50
    chroma_carryover_gain: float = 1.2
    material_change_bonus_mm3: float = 120.0
    metric: Literal["ciede2000", "cie76"] = "ciede2000"
    global_multiplier: float = 1.0
    filament_density_g_cm3: float = 1.24
    default_vector_mm3: float = 140.0

    def __post_init__(self) -> None:
        if self.metric not in ("ciede2000", "cie76"):
            raise ValueError(f"metric must be 'ciede2000' or 'cie76', got {self.metric!r}")
        if self.min_flush_mm3 < 0.0 or self.base_flush_mm3 < 0.0:
            raise ValueError("min_flush_mm3 and base_flush_mm3 must be >= 0")
        if self.max_flush_mm3 < self.min_flush_mm3:
            raise ValueError("max_flush_mm3 must be >= min_flush_mm3")
        if not 0.0 < self.light_to_dark_discount <= 1.0:
            raise ValueError("light_to_dark_discount must be in (0, 1]")
        if self.global_multiplier < 0.0:
            raise ValueError("global_multiplier must be >= 0")
        if self.filament_density_g_cm3 <= 0.0:
            raise ValueError("filament_density_g_cm3 must be > 0")


@dataclass(slots=True)
class FlushMatrixResult:
    """Computed asymmetric purge matrix ``(K, K)`` and unload/load vector ``(2*K,)``."""

    matrix_mm3: np.ndarray
    vector_mm3: np.ndarray
    colors_hex: list[str]
    lab_colors: np.ndarray
    metric: str
    density_g_cm3: float = 1.24

    def to_project_settings_dict(self) -> dict[str, list[str]]:
        """Serialize as Bambu Studio / OrcaSlicer ``project_settings.config`` entries."""
        return {
            "flush_volumes_matrix": [_format_flush_value(v) for v in self.matrix_mm3.ravel().tolist()],
            "flush_volumes_vector": [_format_flush_value(v) for v in self.vector_mm3.tolist()],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "colors_hex": list(self.colors_hex),
            "matrix_mm3": np.round(self.matrix_mm3, 1).tolist(),
            "vector_mm3": np.round(self.vector_mm3, 1).tolist(),
            "density_g_cm3": self.density_g_cm3,
        }


def compute_flush_volumes_matrix(
    colors_hex: Sequence[str],
    *,
    config: FlushVolumeConfig | None = None,
    flush_multipliers: Sequence[float] | None = None,
    filament_types: Sequence[str] | None = None,
) -> FlushMatrixResult:
    """Compute an asymmetric directional purge matrix (mm^3) between filament colors.

    Dark-to-light transitions require substantially higher purge volumes than
    light-to-dark transitions because residual dark pigment stains lighter
    polymers in the hotend melt zone, while dark targets mask pale carryover.
    High-chroma sources transitioning into light low-chroma targets (such as
    red into white) also receive a chroma-carryover boost, and cross-polymer
    transitions (such as PLA <-> PETG) receive an extra immiscibility purge.
    """
    cfg = config or FlushVolumeConfig()
    norm_colors = [normalize_hex_color(c) for c in colors_hex]
    k = len(norm_colors)
    if k == 0:
        raise ValueError("colors_hex must contain at least one filament color")

    rgb = np.array([hex_to_rgb_f32(c) for c in norm_colors], dtype=np.float64)
    lab = srgb_to_lab(rgb)
    L = lab[:, 0]
    chroma = np.hypot(lab[:, 1], lab[:, 2])

    if cfg.metric == "ciede2000":
        delta_e = ciede2000(lab[:, None, :], lab[None, :, :])
    else:
        delta_e = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=-1)

    # Lightness polarity: dL > 0 is dark -> light (hard), dL < 0 is light -> dark (easy).
    dL = L[None, :] - L[:, None]
    source_darkness = 1.0 - np.clip(L[:, None] / 100.0, 0.0, 1.0)
    target_lightness = np.clip(L[None, :] / 100.0, 0.0, 1.0)

    dark_to_light = cfg.dark_to_light_gain * np.maximum(0.0, dL) * (1.0 + 0.35 * source_darkness)
    light_to_dark_scale = 1.0 - (1.0 - cfg.light_to_dark_discount) * np.clip(-dL / 100.0, 0.0, 1.0)
    chroma_carryover = (
        cfg.chroma_carryover_gain * np.maximum(0.0, chroma[:, None] - chroma[None, :]) * target_lightness
    )

    mat = cfg.base_flush_mm3 + cfg.delta_e_scale * delta_e * light_to_dark_scale + dark_to_light + chroma_carryover

    if filament_types is not None:
        if len(filament_types) != k:
            raise ValueError(f"filament_types length ({len(filament_types)}) must match colors_hex ({k})")
        ftypes = [t.strip().upper() for t in filament_types]
        for i in range(k):
            for j in range(k):
                if i != j and ftypes[i] != ftypes[j]:
                    mat[i, j] += cfg.material_change_bonus_mm3

    if flush_multipliers is not None:
        if len(flush_multipliers) != k:
            raise ValueError(f"flush_multipliers length ({len(flush_multipliers)}) must match colors_hex ({k})")
        mult = np.asarray(flush_multipliers, dtype=np.float64)
        if not np.all(np.isfinite(mult)) or np.any(mult < 0.0):
            raise ValueError("flush_multipliers must be finite and >= 0")
        pair_mult = 0.65 * mult[:, None] + 0.35 * mult[None, :]
        mat = mat * pair_mult

    mat = mat * cfg.global_multiplier
    floor_val = cfg.min_flush_mm3 if cfg.global_multiplier > 0.0 else 0.0
    mat = np.clip(mat, floor_val, cfg.max_flush_mm3)
    np.fill_diagonal(mat, 0.0)
    mat = np.round(mat, 1)

    vec = _flush_vector_from_matrix(mat, default_vector_mm3=cfg.default_vector_mm3)

    return FlushMatrixResult(
        matrix_mm3=mat,
        vector_mm3=vec,
        colors_hex=norm_colors,
        lab_colors=lab,
        metric=cfg.metric,
        density_g_cm3=cfg.filament_density_g_cm3,
    )


def compute_rack_flush_volumes(
    rack: SpoolRack,
    *,
    config: FlushVolumeConfig | None = None,
) -> FlushMatrixResult:
    """Compute asymmetric CIELAB flush matrix and vector directly from a :class:`SpoolRack`."""
    return compute_flush_volumes_matrix(
        colors_hex=[s.color_hex for s in rack.slots],
        config=config,
        flush_multipliers=[s.flush_multiplier for s in rack.slots],
        filament_types=[s.filament_type for s in rack.slots],
    )


@dataclass(slots=True)
class LayerSwapPlan:
    """Globally optimized per-layer filament swap order minimizing asymmetric purge waste."""

    layer_orders: list[tuple[int, ...]]
    total_flush_mm3: float
    total_flush_grams: float
    naive_flush_mm3: float
    flush_saved_mm3: float
    flush_pct_saved: float
    total_swaps: int
    naive_swaps: int
    layer_flush_mm3: np.ndarray
    used_exact_dp: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_layers": len(self.layer_orders),
            "total_flush_mm3": round(self.total_flush_mm3, 2),
            "total_flush_grams": round(self.total_flush_grams, 3),
            "naive_flush_mm3": round(self.naive_flush_mm3, 2),
            "flush_saved_mm3": round(self.flush_saved_mm3, 2),
            "flush_pct_saved": round(self.flush_pct_saved, 2),
            "total_swaps": self.total_swaps,
            "naive_swaps": self.naive_swaps,
            "used_exact_dp": self.used_exact_dp,
        }


@lru_cache(maxsize=16)
def _popcount_buckets(m: int) -> tuple[np.ndarray, ...]:
    """Group non-empty bitmasks in ``1..(1<<m)-2`` by popcount ``k = 1..m-1``."""
    masks = np.arange(1, (1 << m) - 1, dtype=np.int32)
    counts = np.zeros(masks.shape[0], dtype=np.int8)
    for bit in range(m):
        counts += ((masks >> bit) & 1).astype(np.int8)
    return tuple(masks[counts == k] for k in range(1, m))


def _held_karp_single_layer(
    w_loc: np.ndarray,
    entry_cost: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Exact vectorized Held-Karp DP for one layer with ``m <= 16`` active slots."""
    m = int(w_loc.shape[0])
    if m == 1:
        return entry_cost.astype(np.float64, copy=True), [(0,)]
    if m == 2:
        end_costs = np.array(
            [entry_cost[1] + w_loc[1, 0], entry_cost[0] + w_loc[0, 1]],
            dtype=np.float64,
        )
        return end_costs, [(1, 0), (0, 1)]

    n_masks = 1 << m
    dp = np.full((n_masks, m), np.inf, dtype=np.float64)
    parent = np.full((n_masks, m), -1, dtype=np.int8)
    for i in range(m):
        dp[1 << i, i] = entry_cost[i]

    buckets = _popcount_buckets(m)
    for masks_k in buckets:
        for j in range(m):
            bit_j = 1 << j
            sub_masks = masks_k[(masks_k & bit_j) == 0]
            if sub_masks.size == 0:
                continue
            scores = dp[sub_masks] + w_loc[:, j]
            best_i = np.argmin(scores, axis=1)
            next_masks = sub_masks | bit_j
            dp[next_masks, j] = scores[np.arange(sub_masks.size), best_i]
            parent[next_masks, j] = best_i.astype(np.int8)

    full_mask = n_masks - 1
    end_costs = dp[full_mask].copy()
    paths_by_end: list[tuple[int, ...]] = []
    for end_idx in range(m):
        rev_path: list[int] = []
        mask = full_mask
        cur = end_idx
        while cur >= 0:
            rev_path.append(cur)
            prev = int(parent[mask, cur])
            mask ^= 1 << cur
            cur = prev
        rev_path.reverse()
        paths_by_end.append(tuple(rev_path))
    return end_costs, paths_by_end


def _heuristic_single_layer(
    w_loc: np.ndarray,
    entry_cost: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Nearest-neighbor + 2-opt fallback for layers with ``> 16`` active slots."""
    m = int(w_loc.shape[0])
    end_costs = np.full(m, np.inf, dtype=np.float64)
    paths_by_end: list[tuple[int, ...]] = [tuple(range(m)) for _ in range(m)]
    for end_idx in range(m):
        remaining = [i for i in range(m) if i != end_idx]
        start_idx = min(remaining, key=lambda s: (float(entry_cost[s]), s))
        path = [start_idx]
        unvisited = set(remaining)
        unvisited.remove(start_idx)
        while unvisited:
            cur = path[-1]
            nxt = min(unvisited, key=lambda v: (float(w_loc[cur, v]), v))
            path.append(nxt)
            unvisited.remove(nxt)
        path.append(end_idx)
        cost = float(entry_cost[path[0]]) + sum(
            float(w_loc[path[i], path[i + 1]]) for i in range(m - 1)
        )
        end_costs[end_idx] = cost
        paths_by_end[end_idx] = tuple(path)
    return end_costs, paths_by_end


def _evaluate_layer_orders(
    orders: list[tuple[int, ...]],
    flush_matrix_mm3: np.ndarray,
) -> tuple[float, int, np.ndarray]:
    """Evaluate total asymmetric flush (mm^3), swap count, and per-layer flush array."""
    n_layers = len(orders)
    per_layer = np.zeros(n_layers, dtype=np.float64)
    total_flush = 0.0
    total_swaps = 0
    prev_slot: int | None = None

    for idx, order in enumerate(orders):
        if not order:
            continue
        layer_cost = 0.0
        for s in order:
            if prev_slot is not None and prev_slot != s:
                layer_cost += float(flush_matrix_mm3[prev_slot, s])
                total_swaps += 1
            prev_slot = s
        per_layer[idx] = layer_cost
        total_flush += layer_cost

    return total_flush, total_swaps, per_layer


def optimize_layer_swap_order(
    layer_active: np.ndarray,
    flush_matrix_mm3: np.ndarray,
    *,
    filament_density_g_cm3: float = 1.24,
) -> LayerSwapPlan:
    """Optimize per-layer filament print order via exact Held-Karp DP across Z layers.

    For every layer with ``<= 16`` active AMS slots, computes the globally optimal
    per-layer filament permutation sequence minimizing total directional flush
    volume (including cross-layer carryover transitions).
    """
    mat = _validate_flush_matrix(flush_matrix_mm3).copy()
    np.fill_diagonal(mat, 0.0)
    active = np.asarray(layer_active, dtype=bool)
    if active.ndim != 2:
        raise ValueError(f"layer_active must be 2D (L, K), got {active.shape}")
    n_layers, n_cols = active.shape
    if n_cols > mat.shape[0]:
        raise ValueError(
            f"layer_active has {n_cols} slots, but flush_matrix_mm3 has size {mat.shape[0]}"
        )
    if filament_density_g_cm3 <= 0.0:
        raise ValueError("filament_density_g_cm3 must be > 0")

    layer_slots: list[tuple[int, ...]] = [
        tuple(int(s) for s in np.flatnonzero(active[i])) for i in range(n_layers)
    ]
    non_empty_indices = [i for i, sl in enumerate(layer_slots) if sl]

    if not non_empty_indices:
        return LayerSwapPlan(
            layer_orders=[() for _ in range(n_layers)],
            total_flush_mm3=0.0,
            total_flush_grams=0.0,
            naive_flush_mm3=0.0,
            flush_saved_mm3=0.0,
            flush_pct_saved=0.0,
            total_swaps=0,
            naive_swaps=0,
            layer_flush_mm3=np.zeros(n_layers, dtype=np.float64),
            used_exact_dp=True,
        )

    used_exact = True
    prev_slots: tuple[int, ...] | None = None
    prev_dp: np.ndarray | None = None
    entry_prev_history: list[np.ndarray] = []
    paths_history: list[list[tuple[int, ...]]] = []
    local_mat_cache: dict[tuple[int, ...], np.ndarray] = {}
    dp_cache: dict[tuple[tuple[int, ...], tuple[float, ...]], tuple[np.ndarray, list[tuple[int, ...]]]] = {}

    for layer_idx in non_empty_indices:
        slots_t = layer_slots[layer_idx]
        m = len(slots_t)
        w_loc = local_mat_cache.get(slots_t)
        if w_loc is None:
            idx_arr = np.array(slots_t, dtype=np.intp)
            w_loc = mat[np.ix_(idx_arr, idx_arr)]
            local_mat_cache[slots_t] = w_loc

        if prev_dp is None or prev_slots is None:
            entry_cost = np.zeros(m, dtype=np.float64)
            entry_prev = np.full(m, -1, dtype=np.int32)
        else:
            prev_idx = np.array(prev_slots, dtype=np.intp)
            curr_idx = np.array(slots_t, dtype=np.intp)
            # trans[u, i] = prev_dp[u] + W[prev_slots[u], slots_t[i]]
            # Tiny 1e-12 nudge for non-carryover edges breaks zero-cost ties in favor of fewer swaps.
            boundary = mat[np.ix_(prev_idx, curr_idx)]
            swap_tie = (prev_idx[:, None] != curr_idx[None, :]).astype(np.float64) * 1e-12
            trans = prev_dp[:, None] + boundary + swap_tie
            best_u = np.argmin(trans, axis=0).astype(np.int32)
            entry_cost = prev_dp[best_u] + boundary[best_u, np.arange(m)]
            entry_prev = best_u

        c_min = float(entry_cost.min())
        norm_entry = entry_cost - c_min
        cache_key = (slots_t, tuple(np.round(norm_entry, 9).tolist()))
        cached = dp_cache.get(cache_key)
        if cached is not None:
            norm_end_costs, paths_by_end = cached
        elif m <= MAX_EXACT_TSP_SLOTS:
            norm_end_costs, paths_by_end = _held_karp_single_layer(w_loc, norm_entry)
            dp_cache[cache_key] = (norm_end_costs, paths_by_end)
        else:
            used_exact = False
            norm_end_costs, paths_by_end = _heuristic_single_layer(w_loc, norm_entry)
            dp_cache[cache_key] = (norm_end_costs, paths_by_end)

        curr_dp = norm_end_costs + c_min
        entry_prev_history.append(entry_prev)
        paths_history.append(paths_by_end)
        prev_slots = slots_t
        prev_dp = curr_dp

    assert prev_dp is not None
    best_end = int(np.argmin(prev_dp))
    opt_orders: list[tuple[int, ...]] = [() for _ in range(n_layers)]
    for step in range(len(non_empty_indices) - 1, -1, -1):
        layer_idx = non_empty_indices[step]
        slots_t = layer_slots[layer_idx]
        local_path = paths_history[step][best_end]
        opt_orders[layer_idx] = tuple(slots_t[loc] for loc in local_path)
        if step > 0:
            best_end = int(entry_prev_history[step][local_path[0]])

    opt_flush, opt_swaps, layer_flush = _evaluate_layer_orders(opt_orders, mat)
    naive_flush, naive_swaps, _ = _evaluate_layer_orders(layer_slots, mat)
    saved_mm3 = max(0.0, naive_flush - opt_flush)
    pct_saved = (100.0 * saved_mm3 / naive_flush) if naive_flush > 0.0 else 0.0
    total_grams = opt_flush * (filament_density_g_cm3 / 1000.0)

    return LayerSwapPlan(
        layer_orders=opt_orders,
        total_flush_mm3=opt_flush,
        total_flush_grams=total_grams,
        naive_flush_mm3=naive_flush,
        flush_saved_mm3=saved_mm3,
        flush_pct_saved=pct_saved,
        total_swaps=opt_swaps,
        naive_swaps=naive_swaps,
        layer_flush_mm3=layer_flush,
        used_exact_dp=used_exact,
    )


def plan_mesh_swap_order(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_slots: np.ndarray,
    flush_matrix_mm3: np.ndarray,
    *,
    layer_height_mm: float = 0.20,
    filament_density_g_cm3: float = 1.24,
) -> LayerSwapPlan:
    """One-shot wrapper computing optimal per-layer filament order for a painted mesh."""
    v_arr = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    s_arr = np.asarray(face_slots, dtype=np.int32)
    mat = _validate_flush_matrix(flush_matrix_mm3)
    if f_arr.size == 0:
        return optimize_layer_swap_order(
            np.zeros((0, mat.shape[0]), dtype=bool),
            mat,
            filament_density_g_cm3=filament_density_g_cm3,
        )
    tri_z = v_arr[f_arr, 2]
    l0, l1, n_layers, _ = _compute_layer_bounds(
        tri_z.min(axis=1), tri_z.max(axis=1), float(layer_height_mm)
    )
    layer_active, _ = _build_layer_active_matrix(
        l0, l1, s_arr, n_layers, min_slots=mat.shape[0]
    )
    return optimize_layer_swap_order(
        layer_active,
        mat,
        filament_density_g_cm3=filament_density_g_cm3,
    )
