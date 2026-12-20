"""Fast NumPy/SciPy Z-layer AMS swap counting and deterministic island cleanup."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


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

    valid = face_slots >= 0
    if not np.any(valid):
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

    v_l0 = l0[valid]
    v_l1 = l1[valid]
    v_slots = face_slots[valid].astype(np.int64, copy=False)
    n_slots = int(v_slots.max()) + 1

    # Difference array via bincount gives exact per-(layer, slot) active counts in <1ms.
    buf_len = (n_layers + 1) * n_slots
    start_idx = v_l0.astype(np.int64) * n_slots + v_slots
    end_idx = (v_l1.astype(np.int64) + 1) * n_slots + v_slots
    diff = np.bincount(start_idx, minlength=buf_len) - np.bincount(
        end_idx, minlength=buf_len
    )
    layer_counts = np.cumsum(diff.reshape(n_layers + 1, n_slots)[:-1], axis=0)
    layer_active = layer_counts > 0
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
    ) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.face_slots = np.asarray(face_slots, dtype=np.int32).copy()
        self.layer_height_mm = float(layer_height_mm)
        self.flush_grams_per_swap = float(flush_grams_per_swap)
        self.swap_seconds = float(swap_seconds)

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
