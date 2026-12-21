"""SAM 2.1 multi-view segmentation, native 3D part-field lifters, and graph lifting."""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import igraph as ig
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from transformers import Sam2Model, Sam2Processor

from amspaint.render.moderngl_views import RenderedView
from amspaint.segment._model_base import BaseVisionModel, ProgressCallback
from amspaint.segment._model_base import emit_progress as _emit

DEFAULT_SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"


@dataclass(frozen=True, slots=True)
class SamLifterConfig:
    """Hyperparameters for SAM 2.1 mask generation and 3D graph lifting."""

    model_id: str = DEFAULT_SAM2_MODEL_ID
    modalities: tuple[Literal["shaded", "normal"], ...] = ("shaded", "normal")
    points_per_side: int = 20
    points_per_batch: int = 64
    pred_iou_thresh: float = 0.50
    stability_score_thresh: float = 0.70
    stability_score_offset: float = 1.0
    nms_iou_thresh: float = 0.70
    min_mask_pixels: int = 36
    max_bg_leak_ratio: float = 0.45
    normal_grazing_threshold: float = 0.15
    face_vote_min_pixels: int | None = None
    cross_view_overlap_threshold: int | None = None
    connections_bin_pct: float = 0.125
    connections_min_ratio: float = 0.075
    min_component_ratio: float = 0.015
    fill_iterations: int = 64
    smoothness_lambda: float = 2.0
    leiden_resolution: float = 1.0
    repartition_sweeps: int = 1
    auto_symmetry: bool = True
    consolidate_regions: bool = True
    max_regions: int = 16
    smooth_merge_crease_ratio: float = 0.12
    min_region_area_ratio: float = 0.0025
    device: str | None = None


@dataclass(frozen=True, slots=True)
class RegionInfo:
    """Geometric metadata for a single contiguous 3D segmented region."""

    region_id: int
    face_count: int
    area_norm: float
    area_mm2: float
    centroid_norm: tuple[float, float, float]
    best_view_index: int
    best_view_pixel_count: int


@dataclass(slots=True)
class SegmentationResult:
    """Output of 3D mesh segmentation lifting (SAM 2.1, PartField, or P3-SAM)."""

    face_regions: np.ndarray  # (F,) int32, contiguous 0..R-1
    num_regions: int
    regions: list[RegionInfo]
    view_label_maps: list[np.ndarray]  # per-view (H, W) int32 merged 2D masks
    symmetric_pairs: list[tuple[int, int]] = field(default_factory=list)
    symmetry_score: float = 0.0
    backend_used: str = "sam2"


LifterBackend = Literal["auto", "sam2", "partfield", "p3sam"]
FaceFeatureExtractor = Callable[[trimesh.Trimesh], np.ndarray]


@dataclass(frozen=True, slots=True)
class PartFieldConfig:
    """Configuration for native 3D part-field lifters (PartField / P3-SAM)."""

    checkpoint_path: str | Path | None = None
    device: str | None = None
    clustering: Literal["agglomerative", "kmeans"] = "agglomerative"
    num_clusters: int | None = None
    feature_merge_cosine: float = 0.65
    geometry_crease_weight: float = 0.0
    proposal_score_thresh: float = 0.35
    proposal_nms_iou_thresh: float = 0.70
    min_proposal_faces: int = 1
    fallback_to_sam2: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.clustering not in ("agglomerative", "kmeans"):
            raise ValueError(
                f"clustering must be 'agglomerative' or 'kmeans', got {self.clustering!r}"
            )
        if self.num_clusters is not None and self.num_clusters < 1:
            raise ValueError(f"num_clusters must be >= 1, got {self.num_clusters}")
        if not -1.0 <= self.feature_merge_cosine <= 1.0:
            raise ValueError("feature_merge_cosine must be in [-1, 1]")
        if not 0.0 <= self.geometry_crease_weight <= 1.0:
            raise ValueError("geometry_crease_weight must be in [0, 1]")
        if self.min_proposal_faces < 1:
            raise ValueError("min_proposal_faces must be >= 1")


@dataclass(frozen=True, slots=True)
class PartMaskProposals:
    """Native 3D per-face part mask proposals (for example from P3-SAM)."""

    masks: np.ndarray  # (M, F) bool or float mask scores
    scores: np.ndarray  # (M,) float confidence / predicted IoU scores


PartProposalExtractor = Callable[[trimesh.Trimesh], PartMaskProposals | np.ndarray]


@runtime_checkable
class MeshSegmentationLifter(Protocol):
    """Pluggable protocol implemented by SAM 2.1 and native 3D part-field lifters."""

    backend_name: str

    def is_available(self) -> bool:
        """Return True when runtime packages/weights or custom extractors are ready."""
        ...

    def segment_mesh(
        self,
        mesh: trimesh.Trimesh,
        views: list[RenderedView] | None = None,
        *,
        config: SamLifterConfig | None = None,
        norm_scale: float = 1.0,
        progress_cb: ProgressCallback | None = None,
    ) -> SegmentationResult:
        """Segment ``mesh`` into contiguous 3D part regions."""
        ...

    def unload(self) -> None:
        """Release model weights and accelerator memory."""
        ...


def _sample_foreground_points(
    foreground_mask: np.ndarray,
    points_per_side: int,
    min_points: int = 32,
) -> np.ndarray:
    """Sample (x, y) prompt points strictly inside the rendered mesh foreground."""
    h, w = foreground_mask.shape
    ys_all, xs_all = np.where(foreground_mask)
    if len(xs_all) == 0:
        return np.empty((0, 2), dtype=np.float32)

    xs_lin = np.linspace(0.5, w - 1.5, points_per_side)
    ys_lin = np.linspace(0.5, h - 1.5, points_per_side)
    gx, gy = np.meshgrid(xs_lin, ys_lin)
    cand_x = gx.ravel()
    cand_y = gy.ravel()

    ix = np.clip(np.round(cand_x).astype(np.int64), 0, w - 1)
    iy = np.clip(np.round(cand_y).astype(np.int64), 0, h - 1)
    keep = foreground_mask[iy, ix]

    pts = np.stack([cand_x[keep], cand_y[keep]], axis=1).astype(np.float32)
    if len(pts) < min_points:
        step = max(1, len(xs_all) // max(min_points, 1))
        extra = np.stack([xs_all[::step], ys_all[::step]], axis=1).astype(np.float32)
        if len(pts) == 0:
            pts = extra[: max(min_points, len(extra))]
        else:
            pts = np.concatenate([pts, extra[: min_points - len(pts)]], axis=0)
    return pts


def _nms_masks(
    masks: torch.Tensor,
    scores: torch.Tensor,
    iou_thresh: float,
) -> list[np.ndarray]:
    """Deduplicate binary masks (N, H, W) using greedy mask-IoU NMS on GPU/CPU."""
    if masks.numel() == 0:
        return []
    order = torch.argsort(scores, descending=True)
    masks_sorted = masks[order]
    flat = masks_sorted.reshape(masks_sorted.shape[0], -1).to(torch.float16 if masks.is_cuda else torch.float32)
    areas = flat.sum(dim=1)

    kept_indices: list[int] = []
    suppressed = torch.zeros(flat.shape[0], dtype=torch.bool, device=flat.device)
    for i in range(flat.shape[0]):
        if suppressed[i]:
            continue
        kept_indices.append(i)
        if i + 1 >= flat.shape[0]:
            break
        inter = (flat[i + 1 :] @ flat[i]).to(torch.float32)
        union = areas[i + 1 :].to(torch.float32) + areas[i].to(torch.float32) - inter
        ious = inter / union.clamp_min(1.0)
        suppressed[i + 1 :] |= ious > iou_thresh

    kept_cpu = masks_sorted[kept_indices].cpu().numpy().astype(bool)
    return [kept_cpu[k] for k in range(kept_cpu.shape[0])]


def _combine_bmasks(
    masks: list[np.ndarray],
    foreground_mask: np.ndarray,
    *,
    min_mask_pixels: int,
) -> np.ndarray:
    """Sort masks largest-to-smallest and paint 1..M onto a single 2D label canvas."""
    h, w = foreground_mask.shape
    canvas = np.zeros((h, w), dtype=np.int32)
    if not masks:
        return canvas

    # Largest masks first so smaller detail masks (eyes, buckles, horns) overwrite cleanly
    areas = [int(np.count_nonzero(m & foreground_mask)) for m in masks]
    order = sorted(range(len(masks)), key=lambda idx: areas[idx], reverse=True)

    next_label = 1
    for idx in order:
        if areas[idx] < min_mask_pixels:
            continue
        m = masks[idx] & foreground_mask
        canvas[m] = next_label
        next_label += 1

    # Remove tiny residual islands left after overwriting
    if min_mask_pixels > 1:
        cleaned = np.zeros_like(canvas)
        out_id = 1
        for lbl in range(1, next_label):
            region = canvas == lbl
            if not np.any(region):
                continue
            cc_map, num_cc = ndimage.label(region, structure=np.ones((3, 3), dtype=np.int32))
            if num_cc == 1:
                if int(np.count_nonzero(region)) >= min_mask_pixels:
                    cleaned[region] = out_id
                    out_id += 1
            else:
                counts = np.bincount(cc_map.ravel())
                keep_ccs = np.where(counts >= min_mask_pixels)[0]
                keep_ccs = keep_ccs[keep_ccs != 0]
                if len(keep_ccs) > 0:
                    cleaned[np.isin(cc_map, keep_ccs)] = out_id
                    out_id += 1
        canvas = cleaned

    canvas[~foreground_mask] = 0
    return canvas


def _lift_labels_from_views(
    views: list[RenderedView],
    view_label_maps: list[np.ndarray],
    num_faces: int,
    config: SamLifterConfig,
) -> np.ndarray:
    """Lift per-view 2D labels to 3D faces via SAMesh mutual best-buddy Leiden clustering."""
    if config.face_vote_min_pixels is not None:
        min_pixels = config.face_vote_min_pixels
    elif num_faces >= 25_000:
        min_pixels = 1
    elif num_faces >= 10_000:
        min_pixels = 2
    else:
        min_pixels = 3
    overlap_thresh = (
        config.cross_view_overlap_threshold
        if config.cross_view_overlap_threshold is not None
        else (0 if num_faces < 15_000 else 16)
    )

    view_face_counters: list[dict[int, Counter[int]]] = []
    view_face_argmax: list[dict[int, int]] = []
    global_offset = 1

    for view, cmask in zip(views, view_label_maps):
        max_lbl = int(cmask.max())
        if max_lbl <= 0:
            view_face_counters.append({})
            view_face_argmax.append({})
            continue

        # Filter grazing angles using view-space normal Z component
        nz = (view.normal_map[..., 2].astype(np.float32) / 255.0) * 2.0 - 1.0
        valid = (
            (view.face_id_map >= 0)
            & (cmask > 0)
            & (nz > config.normal_grazing_threshold)
        )
        if not np.any(valid):
            view_face_counters.append({})
            view_face_argmax.append({})
            continue

        fids = view.face_id_map[valid].astype(np.int64)
        lbls = (cmask[valid].astype(np.int64) - 1) + global_offset
        global_offset += max_lbl

        keys = lbls * num_faces + fids
        uniq_keys, counts = np.unique(keys, return_counts=True)
        keep = counts >= min_pixels
        if not np.any(keep):
            # Fallback without min_pixels if mesh has tiny faces
            keep = counts >= 1

        uniq_keys = uniq_keys[keep]
        counts = counts[keep]
        u_lbls = (uniq_keys // num_faces).astype(np.int32)
        u_fids = (uniq_keys % num_faces).astype(np.int32)

        f2c: dict[int, Counter[int]] = defaultdict(Counter)
        for fid, lbl, cnt in zip(u_fids.tolist(), u_lbls.tolist(), counts.tolist()):
            f2c[fid][lbl] += cnt

        f2best = {fid: cnt.most_common(1)[0][0] for fid, cnt in f2c.items()}
        view_face_counters.append(f2c)
        view_face_argmax.append(f2best)

    total_labels = global_offset
    if total_labels <= 1:
        return np.zeros(num_faces, dtype=np.int32)

    # Cross-view shared-face overlap counting
    connections: dict[int, Counter[int]] = defaultdict(Counter)
    num_views = len(views)
    for i in range(num_views):
        map_i = view_face_argmax[i]
        if not map_i:
            continue
        for j in range(i + 1, num_views):
            map_j = view_face_argmax[j]
            if not map_j:
                continue
            shared_faces = map_i.keys() & map_j.keys()
            for fid in shared_faces:
                l1 = map_i[fid]
                l2 = map_j[fid]
                connections[l1][l2] += 1
                connections[l2][l1] += 1

    # Prune weak overlaps & compute outgoing ratios
    ratios: dict[int, dict[int, float]] = {}
    degrees: list[int] = []
    for l1, nbrs in connections.items():
        filtered = {l2: cnt for l2, cnt in nbrs.items() if cnt > overlap_thresh}
        if not filtered:
            continue
        total = float(sum(filtered.values()))
        ratios[l1] = {l2: cnt / total for l2, cnt in filtered.items()}
        degrees.append(len(filtered))

    if ratios:
        deg_cap = max(float(np.percentile(degrees, 95)), 16.0)
        for l1 in list(ratios.keys()):
            if len(ratios[l1]) > deg_cap:
                del ratios[l1]

        all_ratio_vals = np.array(
            [r for nbrs in ratios.values() for r in nbrs.values()],
            dtype=np.float64,
        )
        if len(all_ratio_vals) > 0:
            hist, _ = np.histogram(all_ratio_vals, bins=100, range=(0.0, 1.0))
            cum = np.cumsum(hist)
            target = config.connections_bin_pct * float(cum[-1])
            accum_bin = int(np.searchsorted(cum, target))
            ratio_thresh = max(accum_bin / 100.0, config.connections_min_ratio)
        else:
            ratio_thresh = config.connections_min_ratio

        edges: list[tuple[int, int]] = []
        for l1, nbrs in ratios.items():
            for l2, r12 in nbrs.items():
                if l1 < l2 and r12 > ratio_thresh:
                    r21 = ratios.get(l2, {}).get(l1, 0.0)
                    if r21 > ratio_thresh:
                        edges.append((l1, l2))

        if edges:
            g = ig.Graph(n=total_labels, edges=edges, directed=False)
            partition = g.community_leiden(
                objective_function="modularity",
                resolution=float(config.leiden_resolution),
            )
            remap = np.arange(total_labels, dtype=np.int32)
            for comm in partition:
                if len(comm) > 1:
                    canonical = min(comm)
                    for member in comm:
                        remap[member] = canonical
        else:
            remap = np.arange(total_labels, dtype=np.int32)
    else:
        remap = np.arange(total_labels, dtype=np.int32)

    # Merge view counters using Leiden community canonical IDs
    merged: list[Counter[int]] = [Counter() for _ in range(num_faces)]
    for f2c in view_face_counters:
        for fid, cnt in f2c.items():
            fc = merged[fid]
            for lbl, votes in cnt.items():
                fc[int(remap[lbl])] += votes

    face_labels = np.zeros(num_faces, dtype=np.int32)
    for fid in range(num_faces):
        if merged[fid]:
            face_labels[fid] = merged[fid].most_common(1)[0][0]
    return face_labels


def detect_bilateral_symmetry(
    mesh: trimesh.Trimesh,
    *,
    min_score: float = 0.85,
    dist_tol_ratio: float = 0.03,
    normal_dot_min: float = 0.65,
) -> tuple[np.ndarray | None, float]:
    """Detect bilateral reflection symmetry across world X/Y or horizontal PCA planes.

    Returns ``(mirror_face_indices, best_score)`` when ``best_score >= min_score``,
    otherwise ``(None, best_score)``.
    """
    num_faces = len(mesh.faces)
    if num_faces < 4:
        return None, 0.0

    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.maximum(np.asarray(mesh.area_faces, dtype=np.float64), 1e-12)
    bmin = centers.min(axis=0)
    bmax = centers.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 1e-12:
        return None, 0.0

    b_mid = 0.5 * (bmin + bmax)
    w_mean = (centers * areas[:, None]).sum(axis=0) / max(float(areas.sum()), 1e-12)

    candidates: list[tuple[np.ndarray, np.ndarray]] = [
        (np.array([1.0, 0.0, 0.0], dtype=np.float64), b_mid),
        (np.array([0.0, 1.0, 0.0], dtype=np.float64), b_mid),
    ]
    try:
        cov = np.cov((centers - w_mean).T, aweights=areas)
        _, eigvecs = np.linalg.eigh(cov)
        for i in range(3):
            axis_n = eigvecs[:, i]
            # Restrict to horizontal-ish planes so up/down geometry is never mirrored
            if abs(float(axis_n[2])) < 0.35:
                candidates.append((axis_n, w_mean))
                candidates.append((axis_n, b_mid))
    except (np.linalg.LinAlgError, ValueError):
        pass

    tree = cKDTree(centers)
    tol = dist_tol_ratio * diag
    best_score = 0.0
    best_mirror: np.ndarray | None = None

    for raw_n, origin in candidates:
        n_len = float(np.linalg.norm(raw_n))
        if n_len <= 1e-12:
            continue
        axis_n = raw_n / n_len
        rel = centers - origin[None, :]
        reflected = centers - 2.0 * ((rel @ axis_n)[:, None] * axis_n[None, :])
        dists, idx = tree.query(reflected, k=1, workers=-1)
        ref_normals = normals - 2.0 * ((normals @ axis_n)[:, None] * axis_n[None, :])
        ndot = np.sum(ref_normals * normals[idx], axis=1)
        score = float(np.mean((dists < tol) & (ndot > normal_dot_min)))
        if score > best_score:
            best_score = score
            best_mirror = idx.astype(np.int32)

    if best_score >= min_score and best_mirror is not None:
        return best_mirror, best_score
    return None, best_score


def clean_and_consolidate_regions(
    mesh: trimesh.Trimesh,
    face_regions: np.ndarray,
    *,
    max_regions: int = 16,
    smooth_merge_crease_ratio: float = 0.12,
    min_region_area_ratio: float = 0.0025,
) -> np.ndarray:
    """Merge smooth convex SAM view-stitch splits while preserving CAD creases and concave valleys."""
    fr = np.asarray(face_regions, dtype=np.int32).copy()
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = max(float(areas.sum()), 1e-8)

    if len(adj) > 0:
        ang = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
        convex = np.asarray(mesh.face_adjacency_convex, dtype=bool)
        deg = np.rad2deg(ang)
        is_crease = (deg >= 25.0) | ((~convex) & (deg >= 4.0))

        # Pass 1: Merge pairs separated mostly by smooth convex triangles (stop before <3 regions)
        for _ in range(24):
            if len(np.unique(fr)) <= 2:
                break
            u_r = fr[adj[:, 0]]
            v_r = fr[adj[:, 1]]
            diff = u_r != v_r
            if not np.any(diff):
                break
            pair_total: dict[tuple[int, int], int] = {}
            pair_crease: dict[tuple[int, int], int] = {}
            for ur, vr, cr in zip(u_r[diff].tolist(), v_r[diff].tolist(), is_crease[diff].tolist()):
                key = (ur, vr) if ur < vr else (vr, ur)
                pair_total[key] = pair_total.get(key, 0) + 1
                if cr:
                    pair_crease[key] = pair_crease.get(key, 0) + 1
            best_pair: tuple[int, int] | None = None
            best_ratio = float(smooth_merge_crease_ratio)
            for key, tot in pair_total.items():
                if tot < 8:
                    continue
                cr_ratio = pair_crease.get(key, 0) / float(tot)
                if cr_ratio < best_ratio:
                    best_ratio = cr_ratio
                    best_pair = key
            if best_pair is None:
                break
            a, b = best_pair
            fr[fr == b] = a

        # Pass 2: Merge tiny speckles or over-split excess into the lowest-dihedral adjacent neighbor
        min_keep = min(4, max(1, int(max_regions)))
        while True:
            uniq = np.unique(fr)
            if len(uniq) <= min_keep:
                break
            reg_areas = {r: float(areas[fr == r].sum()) for r in uniq.tolist()}
            smallest = min(reg_areas, key=lambda r: (reg_areas[r], r))
            if reg_areas[smallest] >= min_region_area_ratio * total_area and len(uniq) <= max_regions:
                break
            m_u = fr[adj[:, 0]] == smallest
            m_v = fr[adj[:, 1]] == smallest
            nbrs = np.concatenate([fr[adj[m_u, 1]], fr[adj[m_v, 0]]])
            angs = np.concatenate([ang[m_u], ang[m_v]])
            keep = nbrs != smallest
            if not np.any(keep):
                break
            nb_ids = nbrs[keep]
            nb_angs = angs[keep]
            best_nb = min(set(nb_ids.tolist()), key=lambda nb: (float(nb_angs[nb_ids == nb].mean()), nb))
            fr[fr == smallest] = best_nb

    uniq = np.unique(fr)
    order = sorted(uniq.tolist(), key=lambda r: float(areas[fr == r].sum()), reverse=True)
    out = np.empty_like(fr)
    for new_id, old_id in enumerate(order):
        out[fr == old_id] = new_id
    return out


def _find_symmetric_pairs(
    face_regions: np.ndarray,
    num_regions: int,
    mirror_idx: np.ndarray | None,
) -> list[tuple[int, int]]:
    if mirror_idx is None or num_regions <= 1:
        return []
    pairs: list[tuple[int, int]] = []
    seen: set[int] = set()
    for rid in range(num_regions):
        if rid in seen:
            continue
        mf = face_regions[mirror_idx[face_regions == rid]]
        if len(mf) == 0:
            continue
        top_m, top_cnt = Counter(mf.tolist()).most_common(1)[0]
        if top_m != rid and top_cnt >= 0.65 * len(mf):
            a, b = (rid, top_m) if rid < top_m else (top_m, rid)
            pairs.append((a, b))
            seen.add(a)
            seen.add(b)
    return pairs


def _reconcile_mirror_labels(
    labels: np.ndarray,
    mirror_idx: np.ndarray,
    face_areas: np.ndarray,
    min_part_area: float,
) -> np.ndarray:
    """Propagate unilateral real parts across mirror planes while dropping tiny noise."""
    uniq = np.unique(labels)
    area_map = {int(u): float(face_areas[labels == u].sum()) for u in uniq.tolist()}
    l_mir = labels[mirror_idx]
    dis = labels != l_mir
    if not np.any(dis):
        return labels
    a_self = np.array([area_map[int(x)] for x in labels], dtype=np.float64)
    a_mir = np.array([area_map[int(x)] for x in l_mir], dtype=np.float64)
    both_real = (a_self >= min_part_area) & (a_mir >= min_part_area)
    take_specific = both_real & ((a_mir < a_self) | ((a_mir == a_self) & (l_mir < labels)))
    take_dominant = (~both_real) & ((a_mir > a_self) | ((a_mir == a_self) & (l_mir < labels)))
    return np.where(dis & (take_specific | take_dominant), l_mir, labels)


def _refine_and_smooth_regions(
    mesh: trimesh.Trimesh,
    face_labels: np.ndarray,
    config: SamLifterConfig,
    *,
    mirror_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Remove small islands, unify symmetry pairs, fill holes, min-cut smooth, and consolidate."""
    num_faces = len(mesh.faces)
    labels = face_labels.astype(np.int32, copy=True)
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adj) == 0:
        _, inv = np.unique(labels, return_inverse=True)
        return inv.astype(np.int32)

    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)

    # 1. Remove small noisy connected components (keeping 0 = unlabeled)
    same_edge = labels[adj[:, 0]] == labels[adj[:, 1]]
    nonzero_edge = (labels[adj[:, 0]] > 0) & same_edge
    g_same = ig.Graph(n=num_faces, edges=adj[nonzero_edge].tolist(), directed=False)
    comps = g_same.connected_components()
    comp_faces = [c for c in comps if labels[c[0]] > 0]
    if comp_faces:
        counts = np.array([len(c) for c in comp_faces], dtype=np.int64)
        areas = np.array([float(face_areas[c].sum()) for c in comp_faces], dtype=np.float64)
        max_count = max(int(counts.max()), 1)
        max_area = max(float(areas.max()), 1e-12)
        min_count = config.min_component_ratio * max_count
        min_area = config.min_component_ratio * max_area
        for c, cnt, area in zip(comp_faces, counts, areas):
            if cnt < min_count and area < min_area:
                labels[c] = 0

    # 1b. Unify mutually mirrored raw SAM labels and recover single-sided misses
    if mirror_idx is not None:
        valid = (labels > 0) & (labels[mirror_idx] > 0)
        if np.any(valid):
            u_l = labels[valid]
            v_l = labels[mirror_idx[valid]]
            pair_cnt = Counter(zip(u_l.tolist(), v_l.tolist()))
            lbl_cnt = Counter(u_l.tolist())
            max_lbl = int(labels.max()) + 1
            m_edges = [
                (l1, l2)
                for (l1, l2), cnt in pair_cnt.items()
                if l1 < l2 and cnt / max(lbl_cnt[l1], 1) > 0.25 and cnt / max(lbl_cnt[l2], 1) > 0.25
            ]
            if m_edges:
                mg = ig.Graph(n=max_lbl, edges=m_edges, directed=False)
                remap = np.arange(max_lbl, dtype=np.int32)
                for comp in mg.connected_components():
                    if len(comp) > 1:
                        cmin = min(comp)
                        for item in comp:
                            remap[item] = cmin
                labels = remap[labels]
        only_m = (labels == 0) & (labels[mirror_idx] > 0)
        if np.any(only_m):
            labels[only_m] = labels[mirror_idx[only_m]]

    # 2. Iterative neighbor majority-vote fill for unlabeled (0) faces
    src = adj[:, 0]
    dst = adj[:, 1]
    nbrs: list[list[int]] = [[] for _ in range(num_faces)]
    for u, v in zip(src.tolist(), dst.tolist()):
        nbrs[u].append(v)
        nbrs[v].append(u)

    for _ in range(config.fill_iterations):
        zero_faces = np.where(labels == 0)[0]
        if len(zero_faces) == 0:
            break
        updates: list[tuple[int, int]] = []
        for f in zero_faces.tolist():
            nl = [labels[n] for n in nbrs[f] if labels[n] > 0]
            if nl:
                updates.append((f, Counter(nl).most_common(1)[0][0]))
        if not updates:
            break
        for f, new_l in updates:
            labels[f] = new_l

    # Fallback KD-tree fill if disconnected shells had 0 seen views
    still_zero = np.where(labels == 0)[0]
    labeled_mask = labels > 0
    if len(still_zero) > 0 and np.any(labeled_mask):
        labeled_idx = np.where(labeled_mask)[0]
        centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
        tree = cKDTree(centroids[labeled_idx])
        _, nn = tree.query(centroids[still_zero], k=1, workers=-1)
        labels[still_zero] = labels[labeled_idx[nn]]
    elif np.all(labels == 0):
        labels[:] = 1

    min_part_area = max(float(config.min_region_area_ratio), 0.004) * max(float(face_areas.sum()), 1e-8)
    if mirror_idx is not None:
        labels = _reconcile_mirror_labels(labels, mirror_idx, face_areas, min_part_area)

    # 3. CAD-crease and concave-valley weighted alpha-expansion min-cut BEFORE component split
    if config.repartition_sweeps > 0 and config.smoothness_lambda > 0.0:
        angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
        convex = np.asarray(mesh.face_adjacency_convex, dtype=bool)
        deg = np.rad2deg(angles)
        base_caps = float(config.smoothness_lambda) * np.exp(-angles / 0.28)
        base_caps = np.where(deg >= 25.0, base_caps * 0.08, base_caps)
        base_caps = np.where((~convex) & (deg >= 3.5), base_caps * 0.18, base_caps)
        base_caps = np.where(convex & (deg < 15.0), base_caps * 2.2, base_caps)
        smooth_caps = np.maximum(1e-4, base_caps)

        _, inv = np.unique(labels, return_inverse=True)
        labels = _alpha_expansion_igraph(
            num_faces=num_faces,
            adj=adj,
            smooth_caps=smooth_caps,
            labels=inv.astype(np.int32),
            sweeps=config.repartition_sweeps,
        )

    # Reconcile residual left/right disagreements before splitting connected appendages
    if mirror_idx is not None:
        labels = _reconcile_mirror_labels(labels, mirror_idx, face_areas, min_part_area)

    # 4. Split disconnected components into distinct contiguous region IDs (0..R-1)
    labels = _split_disconnected_components(num_faces, adj, labels)

    # 5. Consolidate smooth convex view-stitch boundaries and tiny islands
    if config.consolidate_regions:
        labels = clean_and_consolidate_regions(
            mesh,
            labels,
            max_regions=config.max_regions,
            smooth_merge_crease_ratio=config.smooth_merge_crease_ratio,
            min_region_area_ratio=config.min_region_area_ratio,
        )

    return labels


def _split_disconnected_components(
    num_faces: int,
    adj: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    same_edges = adj[labels[adj[:, 0]] == labels[adj[:, 1]]]
    g = ig.Graph(n=num_faces, edges=same_edges.tolist(), directed=False)
    comps = g.connected_components()
    # Sort components largest-first so region 0 is the dominant part
    comps_sorted = sorted(comps, key=len, reverse=True)
    out = np.empty(num_faces, dtype=np.int32)
    for rid, comp in enumerate(comps_sorted):
        out[comp] = rid
    return out


def _alpha_expansion_igraph(
    *,
    num_faces: int,
    adj: np.ndarray,
    smooth_caps: np.ndarray,
    labels: np.ndarray,
    sweeps: int,
) -> np.ndarray:
    """Fast Boykov-Kolmogorov alpha-expansion over face adjacency via igraph.st_mincut."""
    out = labels.copy()
    source_node = num_faces
    sink_node = num_faces + 1
    face_indices = np.arange(num_faces, dtype=np.int64)

    # Build static base adjacency edge list once (undirected -> add both directions or undirected capacity)
    adj_u = adj[:, 0]
    adj_v = adj[:, 1]

    for _ in range(sweeps):
        uniq_labels, counts = np.unique(out, return_counts=True)
        if len(uniq_labels) <= 1:
            break
        # Expand largest-to-smallest regions (cap to top 48 active regions for interactive speed)
        order = np.argsort(-counts)[:48]
        changed = False

        for alpha in uniq_labels[order].tolist():
            # Skip if alpha has no boundary with other labels
            boundary = (out[adj_u] == alpha) ^ (out[adj_v] == alpha)
            if not np.any(boundary):
                continue

            # Undirected s-t graph:
            # - source -> face: cost of assigning face to NOT alpha (1.0 if currently alpha else 0.0? Wait:
            #   Standard alpha-expansion: source = keep current label, sink = switch to alpha.
            #   Cutting (source, f) means f joins sink (alpha); cost = data_cost(f, alpha) = 0 if out[f]==alpha else 1.
            #   Cutting (f, sink) means f keeps current label; cost = data_cost(f, out[f]) = 0, EXCEPT if out[f]==alpha then inf!)
            is_alpha = out == alpha
            src_faces = face_indices[is_alpha]
            snk_faces = face_indices[~is_alpha]

            edges_u = np.concatenate([
                adj_u,
                np.full(len(src_faces), source_node, dtype=np.int64),
                snk_faces,
            ])
            edges_v = np.concatenate([
                adj_v,
                src_faces,
                np.full(len(snk_faces), sink_node, dtype=np.int64),
            ])
            # Smoothness penalty applies on edges where endpoints differ across the cut
            caps = np.concatenate([
                smooth_caps,
                np.full(len(src_faces), 1e6, dtype=np.float64),
                np.ones(len(snk_faces), dtype=np.float64),
            ])

            g = ig.Graph(n=num_faces + 2, edges=list(zip(edges_u.tolist(), edges_v.tolist())), directed=False)
            cut = g.st_mincut(source_node, sink_node, capacity=caps.tolist())
            # Nodes remaining on the source_node side join alpha (their sink edge was cut).
            alpha_part = cut.partition[0] if source_node in cut.partition[0] else cut.partition[1]
            alpha_side = np.array([n for n in alpha_part if n < num_faces], dtype=np.int64)
            if len(alpha_side) > 0:
                newly_flipped = alpha_side[~is_alpha[alpha_side]]
                if len(newly_flipped) > 0:
                    out[newly_flipped] = alpha
                    changed = True
        if not changed:
            break

    return out


def _finalize_face_segmentation(
    mesh: trimesh.Trimesh,
    views: list[RenderedView],
    raw_face_labels: np.ndarray,
    config: SamLifterConfig,
    *,
    norm_scale: float = 1.0,
    view_label_maps: list[np.ndarray] | None = None,
    progress_cb: ProgressCallback | None = None,
    stage_prefix: str = "sam2",
    backend_used: str = "sam2",
) -> SegmentationResult:
    """Run shared symmetry detection, smoothing, consolidation, and region metadata extraction."""
    num_faces = len(mesh.faces)
    mirror_idx: np.ndarray | None = None
    sym_score = 0.0
    if config.auto_symmetry:
        _emit(
            progress_cb,
            f"{stage_prefix}_smooth",
            0.86,
            "Detecting bilateral symmetry and anatomical seams...",
        )
        mirror_idx, sym_score = detect_bilateral_symmetry(mesh)
    else:
        _emit(
            progress_cb,
            f"{stage_prefix}_smooth",
            0.86,
            "Refining 3D components and snapping boundaries...",
        )

    face_regions = _refine_and_smooth_regions(
        mesh, raw_face_labels, config, mirror_idx=mirror_idx
    )
    num_regions = int(face_regions.max()) + 1 if len(face_regions) > 0 else 0
    sym_pairs = _find_symmetric_pairs(face_regions, num_regions, mirror_idx)

    regions = compute_region_metadata(
        mesh, views, face_regions, num_regions, norm_scale=norm_scale
    )
    _emit(
        progress_cb,
        f"{stage_prefix}_done",
        1.0,
        f"Segmented {num_regions} 3D parts across {num_faces:,} faces"
        + (f" ({len(sym_pairs)} symmetric pairs)." if sym_pairs else "."),
    )

    return SegmentationResult(
        face_regions=face_regions,
        num_regions=num_regions,
        regions=regions,
        view_label_maps=view_label_maps if view_label_maps is not None else [],
        symmetric_pairs=sym_pairs,
        symmetry_score=round(sym_score, 4),
        backend_used=backend_used,
    )


class Sam2MeshLifter(BaseVisionModel):
    """Reusable GPU SAM 2.1 model wrapper for multi-view 3D mesh segmentation."""

    backend_name: str = "sam2"
    _model_cls = Sam2Model
    _processor_cls = Sam2Processor
    _cuda_dtype = torch.bfloat16

    def __init__(
        self,
        model_id: str = DEFAULT_SAM2_MODEL_ID,
        *,
        device: str | None = None,
    ) -> None:
        super().__init__(model_id, device=device)

    def is_available(self) -> bool:
        """Return True because ``Sam2Model`` and ``Sam2Processor`` are bundled dependencies."""
        return True

    def segment_mesh(
        self,
        mesh: trimesh.Trimesh,
        views: list[RenderedView] | None = None,
        *,
        config: SamLifterConfig | None = None,
        norm_scale: float = 1.0,
        progress_cb: ProgressCallback | None = None,
    ) -> SegmentationResult:
        if not views:
            raise ValueError("Sam2MeshLifter requires at least one rendered view.")
        return self.segment_mesh_views(mesh, views, config=config, norm_scale=norm_scale, progress_cb=progress_cb)

    @torch.no_grad()
    def _segment_image(
        self,
        image_rgb: np.ndarray,
        foreground_mask: np.ndarray,
        points: np.ndarray,
        config: SamLifterConfig,
    ) -> list[np.ndarray]:
        if len(points) == 0:
            return []

        model, processor = self._ensure_loaded()
        pil_img = Image.fromarray(image_rgb)

        img_inputs = processor(images=pil_img, return_tensors="pt")
        pixel_values = img_inputs["pixel_values"].to(self.device, dtype=self.dtype)
        original_sizes = img_inputs["original_sizes"]
        image_embeddings = model.get_image_embeddings(pixel_values)

        bg_mask = ~foreground_mask
        bg_total = max(int(np.count_nonzero(bg_mask)), 1)
        fg_t = torch.from_numpy(foreground_mask).to(self.device)
        bg_t = ~fg_t

        candidate_masks: list[torch.Tensor] = []
        candidate_scores: list[torch.Tensor] = []

        batch_size = max(1, int(config.points_per_batch))
        offset = float(config.stability_score_offset)

        for start in range(0, len(points), batch_size):
            batch_pts = points[start : start + batch_size]
            nested_pts = [[[float(x), float(y)]] for x, y in batch_pts]
            nested_lbls = [[1] for _ in batch_pts]
            pt_inputs = processor(
                images=pil_img,
                input_points=[nested_pts],
                input_labels=[nested_lbls],
                return_tensors="pt",
            )
            in_pts = pt_inputs["input_points"].to(self.device, dtype=self.dtype)
            in_lbls = pt_inputs["input_labels"].to(self.device)

            outputs = model(
                image_embeddings=image_embeddings,
                input_points=in_pts,
                input_labels=in_lbls,
                multimask_output=True,
            )

            # pred_masks: (1, B, 3, 256, 256), iou_scores: (1, B, 3)
            raw_logits = outputs.pred_masks[0]  # (B, 3, 256, 256)
            ious = outputs.iou_scores[0].float()  # (B, 3)

            inter = (raw_logits > offset).sum(dim=(-2, -1)).float()
            union = (raw_logits > -offset).sum(dim=(-2, -1)).float().clamp_min(1.0)
            stability = inter / union

            valid_mask = (ious >= config.pred_iou_thresh) & (
                stability >= config.stability_score_thresh
            )
            if not torch.any(valid_mask):
                continue

            # Upscale only surviving masks to save memory/time
            flat_logits = raw_logits[valid_mask]  # (K, 256, 256)
            flat_scores = (ious[valid_mask] + stability[valid_mask]) * 0.5
            upscaled = processor.post_process_masks(
                flat_logits.unsqueeze(0).unsqueeze(0).float().cpu(),
                original_sizes,
            )[0][0]  # (K, H, W) bool/float logits? post_process_masks returns bool masks!

            up_dev = upscaled.to(self.device)
            if up_dev.dtype != torch.bool:
                up_dev = up_dev > 0.0

            fg_areas = (up_dev & fg_t.unsqueeze(0)).sum(dim=(-2, -1))
            bg_areas = (up_dev & bg_t.unsqueeze(0)).sum(dim=(-2, -1))
            bg_ratios = bg_areas.float() / float(bg_total)

            keep = (fg_areas >= config.min_mask_pixels) & (bg_ratios <= config.max_bg_leak_ratio)
            if torch.any(keep):
                candidate_masks.append(up_dev[keep] & fg_t.unsqueeze(0))
                candidate_scores.append(flat_scores.to(self.device)[keep])

        if not candidate_masks:
            return []

        all_masks = torch.cat(candidate_masks, dim=0)
        all_scores = torch.cat(candidate_scores, dim=0)
        return _nms_masks(all_masks, all_scores, iou_thresh=config.nms_iou_thresh)

    def segment_mesh_views(
        self,
        mesh: trimesh.Trimesh,
        views: list[RenderedView],
        *,
        config: SamLifterConfig | None = None,
        norm_scale: float = 1.0,
        progress_cb: ProgressCallback | None = None,
    ) -> SegmentationResult:
        """Run SAM 2.1 across multi-view renders and lift into 3D mesh regions."""
        cfg = config or SamLifterConfig()
        num_faces = len(mesh.faces)
        if num_faces == 0:
            raise ValueError("Cannot segment an empty mesh.")
        if not views:
            raise ValueError("At least one rendered view is required.")

        _emit(progress_cb, "sam2_load", 0.05, f"Loading {cfg.model_id}...")
        self._ensure_loaded()

        view_label_maps: list[np.ndarray] = []
        total_views = len(views)
        for idx, view in enumerate(views):
            _emit(
                progress_cb,
                "sam2_views",
                0.10 + 0.60 * (idx / total_views),
                f"SAM 2.1 segmenting view {idx + 1}/{total_views}...",
            )
            pts = _sample_foreground_points(view.foreground_mask, cfg.points_per_side)
            view_masks: list[np.ndarray] = []
            for mod in cfg.modalities:
                img = view.shaded_image if mod == "shaded" else view.normal_map
                view_masks.extend(
                    self._segment_image(img, view.foreground_mask, pts, cfg)
                )
            cmask = _combine_bmasks(
                view_masks,
                view.foreground_mask,
                min_mask_pixels=cfg.min_mask_pixels,
            )
            view_label_maps.append(cmask)

        _emit(progress_cb, "sam2_lift", 0.78, "Lifting 2D masks via cross-view Leiden clustering...")
        raw_face_labels = _lift_labels_from_views(views, view_label_maps, num_faces, cfg)

        return _finalize_face_segmentation(
            mesh,
            views,
            raw_face_labels,
            cfg,
            norm_scale=norm_scale,
            view_label_maps=view_label_maps,
            progress_cb=progress_cb,
            stage_prefix="sam2",
            backend_used=self.backend_name,
        )


def compute_region_metadata(
    mesh: trimesh.Trimesh,
    views: list[RenderedView],
    face_regions: np.ndarray,
    num_regions: int,
    *,
    norm_scale: float = 1.0,
) -> list[RegionInfo]:
    """Compute per-region face counts, areas, centroids, and best visible camera view."""
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    face_centroids = np.asarray(mesh.triangles_center, dtype=np.float64)

    # Accumulate per-(view, region) visible pixel counts cleanly
    view_region_counts = np.zeros((len(views), num_regions), dtype=np.int64)
    for v_idx, view in enumerate(views):
        fg = view.face_id_map >= 0
        if not np.any(fg):
            continue
        rids = face_regions[view.face_id_map[fg]]
        counts = np.bincount(rids, minlength=num_regions)
        view_region_counts[v_idx, : len(counts)] = counts[:num_regions]

    regions: list[RegionInfo] = []
    area_scale_mm2 = float(norm_scale) ** 2
    for rid in range(num_regions):
        mask = face_regions == rid
        fcnt = int(np.count_nonzero(mask))
        area_n = float(face_areas[mask].sum()) if fcnt > 0 else 0.0
        if fcnt > 0:
            weights = np.maximum(face_areas[mask], 1e-12)
            centroid = np.average(face_centroids[mask], axis=0, weights=weights)
        else:
            centroid = np.zeros(3, dtype=np.float64)

        best_v = int(np.argmax(view_region_counts[:, rid])) if len(views) > 0 else 0
        best_px = int(view_region_counts[best_v, rid]) if len(views) > 0 else 0

        regions.append(
            RegionInfo(
                region_id=rid,
                face_count=fcnt,
                area_norm=area_n,
                area_mm2=area_n * area_scale_mm2,
                centroid_norm=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                best_view_index=best_v,
                best_view_pixel_count=best_px,
            )
        )
    return regions


def _kmeans_part_features(
    norm_features: np.ndarray,
    face_areas: np.ndarray,
    num_clusters: int,
    seed: int = 0,
    max_iter: int = 30,
) -> np.ndarray:
    """Deterministic area-weighted k-means++ over L2-normalized per-face 3D part features."""
    n_faces = norm_features.shape[0]
    k = max(1, min(int(num_clusters), n_faces))
    if k == 1:
        return np.ones(n_faces, dtype=np.int32)

    weights = np.maximum(face_areas, 1e-12)
    rng = np.random.default_rng(seed)

    # Deterministic k-means++ seeding biased by face area.
    centers = np.empty((k, norm_features.shape[1]), dtype=np.float64)
    first_idx = int(np.argmax(weights))
    centers[0] = norm_features[first_idx]
    min_d2 = np.sum((norm_features - centers[0]) ** 2, axis=1)

    for c_idx in range(1, k):
        probs = min_d2 * weights
        total_p = float(probs.sum())
        if total_p <= 1e-15:
            next_idx = int(rng.integers(0, n_faces))
        else:
            next_idx = int(np.argmax(probs))
        centers[c_idx] = norm_features[next_idx]
        d2 = np.sum((norm_features - centers[c_idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    labels = np.zeros(n_faces, dtype=np.int32)
    for _ in range(max_iter):
        sims = norm_features @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if not np.any(mask):
                continue
            w_sub = weights[mask][:, None]
            mean_vec = (norm_features[mask] * w_sub).sum(axis=0)
            norm_val = float(np.linalg.norm(mean_vec))
            if norm_val > 1e-12:
                centers[c_idx] = mean_vec / norm_val

    return labels + 1


def cluster_part_field_features(
    mesh: trimesh.Trimesh,
    face_features: np.ndarray,
    *,
    config: PartFieldConfig | None = None,
) -> np.ndarray:
    """Cluster per-face 3D part-field embeddings into 1-based raw face labels.

    Uses connectivity-constrained feature contraction and agglomerative merging
    over ``mesh.face_adjacency`` by default (matching PartField), or deterministic
    area-weighted k-means++ when ``clustering='kmeans'``.
    """
    cfg = config or PartFieldConfig()
    num_faces = len(mesh.faces)
    feats = np.asarray(face_features, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] != num_faces or feats.shape[1] < 1:
        raise ValueError(
            f"face_features must have shape ({num_faces}, D>=1), got {feats.shape}"
        )
    if not np.all(np.isfinite(feats)):
        raise ValueError("face_features must contain only finite values")

    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norm_feats = np.divide(feats, np.maximum(norms, 1e-12))
    face_areas = np.maximum(np.asarray(mesh.area_faces, dtype=np.float64), 1e-12)

    if cfg.clustering == "kmeans":
        k = cfg.num_clusters if cfg.num_clusters is not None else min(8, max(1, num_faces))
        return _kmeans_part_features(
            norm_feats,
            face_areas,
            num_clusters=k,
            seed=cfg.seed,
        )

    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adj) == 0:
        return np.arange(1, num_faces + 1, dtype=np.int32)

    cos_sim = np.clip(np.sum(norm_feats[adj[:, 0]] * norm_feats[adj[:, 1]], axis=1), -1.0, 1.0)
    if cfg.geometry_crease_weight > 0.0:
        angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
        crease_pen = cfg.geometry_crease_weight * np.clip(angles / np.pi, 0.0, 1.0)
        edge_sim = cos_sim - crease_pen
    else:
        edge_sim = cos_sim

    # Stage 1: Contract strong same-part adjacency edges into super-nodes.
    strong = edge_sim >= cfg.feature_merge_cosine
    g_strong = ig.Graph(n=num_faces, edges=adj[strong].tolist(), directed=False)
    comps = g_strong.connected_components()
    n_comp = len(comps)
    comp_ids = np.empty(num_faces, dtype=np.int32)
    comp_sums = np.zeros((n_comp, norm_feats.shape[1]), dtype=np.float64)
    comp_areas = np.zeros(n_comp, dtype=np.float64)
    for cid, members in enumerate(comps):
        comp_ids[members] = cid
        w = face_areas[members]
        comp_areas[cid] = float(w.sum())
        comp_sums[cid] = (norm_feats[members] * w[:, None]).sum(axis=0)

    # Build super-node adjacency for cross-component boundary merges.
    comp_adj: list[set[int]] = [set() for _ in range(n_comp)]
    cross = ~strong
    if np.any(cross):
        cu = comp_ids[adj[cross, 0]]
        cv = comp_ids[adj[cross, 1]]
        diff_c = cu != cv
        for u_c, v_c in zip(cu[diff_c].tolist(), cv[diff_c].tolist()):
            comp_adj[u_c].add(v_c)
            comp_adj[v_c].add(u_c)

    # Stage 2: Greedy agglomerative merge of super-nodes above threshold (or down to num_clusters).
    parent = list(range(n_comp))
    alive = [True] * n_comp
    alive_count = n_comp
    target_k = cfg.num_clusters

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _unit_vec(cid: int) -> np.ndarray:
        v = comp_sums[cid]
        nv = float(np.linalg.norm(v))
        return v / nv if nv > 1e-12 else v

    unit_cache = [_unit_vec(c) for c in range(n_comp)]

    while alive_count > 1:
        best_sim = -2.0
        best_pair: tuple[int, int] | None = None
        for a in range(n_comp):
            if not alive[a]:
                continue
            va = unit_cache[a]
            for b in comp_adj[a]:
                if b <= a or not alive[b]:
                    continue
                sim = float(np.dot(va, unit_cache[b]))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (a, b)

        need_forced_merge = target_k is not None and alive_count > target_k
        if best_pair is None or (not need_forced_merge and best_sim < cfg.feature_merge_cosine):
            if not need_forced_merge:
                break
            # Disconnected shells still exceed target_k: merge globally closest alive pair.
            alive_ids = [c for c in range(n_comp) if alive[c]]
            best_sim = -2.0
            best_pair = None
            for idx_i, a in enumerate(alive_ids):
                va = unit_cache[a]
                for b in alive_ids[idx_i + 1 :]:
                    sim = float(np.dot(va, unit_cache[b]))
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (a, b)
            if best_pair is None:
                break

        a, b = best_pair
        if comp_areas[b] > comp_areas[a]:
            a, b = b, a
        parent[b] = a
        alive[b] = False
        alive_count -= 1
        comp_areas[a] += comp_areas[b]
        comp_sums[a] += comp_sums[b]
        unit_cache[a] = _unit_vec(a)
        comp_adj[a].discard(b)
        for nb in list(comp_adj[b]):
            comp_adj[nb].discard(b)
            if nb != a and alive[nb]:
                comp_adj[a].add(nb)
                comp_adj[nb].add(a)
        comp_adj[b].clear()

    root_to_label: dict[int, int] = {}
    lut = np.empty(n_comp, dtype=np.int32)
    for cid in range(n_comp):
        root = _find(cid)
        lbl = root_to_label.get(root)
        if lbl is None:
            lbl = len(root_to_label) + 1
            root_to_label[root] = lbl
        lut[cid] = lbl
    return lut[comp_ids]


def fuse_part_mask_proposals(
    mesh: trimesh.Trimesh,
    proposals: PartMaskProposals,
    *,
    config: PartFieldConfig | None = None,
) -> np.ndarray:
    """Fuse 3D per-face part mask proposals via face-IoU NMS and area-ordered painting."""
    cfg = config or PartFieldConfig()
    num_faces = len(mesh.faces)
    masks_arr = np.asarray(proposals.masks)
    scores_arr = np.asarray(proposals.scores, dtype=np.float64)

    if masks_arr.ndim != 2 or masks_arr.shape[1] != num_faces:
        raise ValueError(
            f"proposals.masks must have shape (M, {num_faces}), got {masks_arr.shape}"
        )
    if scores_arr.shape != (masks_arr.shape[0],):
        raise ValueError(
            f"proposals.scores must have shape ({masks_arr.shape[0]},), got {scores_arr.shape}"
        )
    if masks_arr.shape[0] == 0:
        return np.zeros(num_faces, dtype=np.int32)

    bool_masks = masks_arr if masks_arr.dtype == np.bool_ else (masks_arr > 0.5)
    face_counts = bool_masks.sum(axis=1)
    valid = (scores_arr >= cfg.proposal_score_thresh) & (face_counts >= cfg.min_proposal_faces)
    if not np.any(valid):
        return np.zeros(num_faces, dtype=np.int32)

    v_masks = bool_masks[valid]
    v_scores = scores_arr[valid]
    order = np.argsort(-v_scores, kind="mergesort")
    v_masks = v_masks[order]

    # Greedy 3D face-IoU NMS deduplication in descending score order.
    kept: list[np.ndarray] = []
    areas_u = v_masks.sum(axis=1).astype(np.float64)
    suppressed = np.zeros(v_masks.shape[0], dtype=bool)
    for i in range(v_masks.shape[0]):
        if suppressed[i]:
            continue
        m_i = v_masks[i]
        kept.append(m_i)
        if i + 1 >= v_masks.shape[0]:
            break
        inter = np.sum(v_masks[i + 1 :] & m_i[None, :], axis=1, dtype=np.float64)
        union = areas_u[i + 1 :] + areas_u[i] - inter
        ious = inter / np.maximum(union, 1.0)
        suppressed[i + 1 :] |= ious > cfg.proposal_nms_iou_thresh

    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    kept.sort(key=lambda m: float(face_areas[m].sum()), reverse=True)

    raw_labels = np.zeros(num_faces, dtype=np.int32)
    for lbl_id, mask in enumerate(kept, start=1):
        raw_labels[mask] = lbl_id
    return raw_labels


class BasePartFieldLifter:
    """Shared base adapter for native 3D part-field lifters with automatic SAM 2.1 fallback."""

    backend_name: str = "partfield"
    _package_name: str = "partfield"
    _env_checkpoint_var: str = "AMSPAINT_PARTFIELD_CKPT"

    def __init__(
        self,
        *,
        partfield_config: PartFieldConfig | None = None,
        feature_extractor: FaceFeatureExtractor | None = None,
        fallback_lifter: MeshSegmentationLifter | None = None,
    ) -> None:
        self.partfield_config = partfield_config or PartFieldConfig()
        self._feature_extractor = feature_extractor
        self._fallback_lifter = fallback_lifter
        self._native_model: Any = None

    def resolved_checkpoint(self) -> Path | None:
        """Return configured checkpoint path from config or environment variable, if any."""
        raw = self.partfield_config.checkpoint_path or os.environ.get(self._env_checkpoint_var)
        return Path(raw) if raw else None

    def is_package_installed(self) -> bool:
        """Probe optional third-party 3D part-field runtime package without importing it."""
        return importlib.util.find_spec(self._package_name) is not None

    def _has_custom_extractor(self) -> bool:
        return self._feature_extractor is not None

    def is_available(self) -> bool:
        """Return True when a custom extractor or both optional package and checkpoint are present."""
        if self._has_custom_extractor():
            return True
        if not self.is_package_installed():
            return False
        ckpt = self.resolved_checkpoint()
        return ckpt is not None and ckpt.exists()

    def _get_fallback_lifter(self, config: SamLifterConfig) -> MeshSegmentationLifter:
        if self._fallback_lifter is None:
            self._fallback_lifter = Sam2MeshLifter(
                model_id=config.model_id,
                device=config.device,
            )
        return self._fallback_lifter

    def _load_native_runtime(self) -> Any:
        """Load optional native package lazily; raises RuntimeError if unavailable."""
        if self._native_model is None:
            if not self.is_package_installed():
                raise RuntimeError(
                    f"Optional package {self._package_name!r} is not installed."
                )
            ckpt = self.resolved_checkpoint()
            if ckpt is None or not ckpt.exists():
                raise RuntimeError(
                    f"Checkpoint for {self.backend_name} not found. Set checkpoint_path or "
                    f"{self._env_checkpoint_var}."
                )
            mod = importlib.import_module(self._package_name)
            loader = getattr(mod, "load_model", None)
            if loader is None:
                raise RuntimeError(
                    f"Package {self._package_name!r} does not expose a load_model(checkpoint, device) adapter."
                )
            device = self.partfield_config.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._native_model = loader(str(ckpt), device=device)
        return self._native_model

    def _extract_raw_labels(self, mesh: trimesh.Trimesh) -> np.ndarray:
        if self._feature_extractor is not None:
            feats = self._feature_extractor(mesh)
        else:
            model = self._load_native_runtime()
            feats = model.extract_face_features(mesh)
        return cluster_part_field_features(mesh, feats, config=self.partfield_config)

    def segment_mesh(
        self,
        mesh: trimesh.Trimesh,
        views: list[RenderedView] | None = None,
        *,
        config: SamLifterConfig | None = None,
        norm_scale: float = 1.0,
        progress_cb: ProgressCallback | None = None,
    ) -> SegmentationResult:
        """Lift 3D part clusters natively, or fall back automatically to SAM 2.1 when unavailable."""
        cfg = config or SamLifterConfig()
        if len(mesh.faces) == 0:
            raise ValueError("Cannot segment an empty mesh.")

        if not self.is_available():
            if not self.partfield_config.fallback_to_sam2:
                raise RuntimeError(
                    f"{self.backend_name} lifter unavailable (requires optional package "
                    f"{self._package_name!r} and weights via {self._env_checkpoint_var}, or an "
                    "injected extractor) and fallback_to_sam2 is disabled."
                )
            _emit(
                progress_cb,
                f"{self.backend_name}_fallback",
                0.05,
                f"{self.backend_name} weights/package absent; falling back to SAM 2.1 lifter...",
            )
            fallback = self._get_fallback_lifter(cfg)
            return fallback.segment_mesh(
                mesh,
                views,
                config=cfg,
                norm_scale=norm_scale,
                progress_cb=progress_cb,
            )

        _emit(
            progress_cb,
            f"{self.backend_name}_extract",
            0.25,
            f"Extracting native 3D part features with {self.backend_name}...",
        )
        raw_labels = self._extract_raw_labels(mesh)
        return _finalize_face_segmentation(
            mesh,
            views or [],
            raw_labels,
            cfg,
            norm_scale=norm_scale,
            view_label_maps=[],
            progress_cb=progress_cb,
            stage_prefix=self.backend_name,
            backend_used=self.backend_name,
        )

    def unload(self) -> None:
        """Release native 3D lifter weights and any initialized fallback lifter."""
        self._native_model = None
        if self._fallback_lifter is not None:
            self._fallback_lifter.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class PartFieldLifter(BasePartFieldLifter):
    """Native 3D continuous part-field lifter adapter (PartField) with SAM 2.1 fallback."""

    backend_name: str = "partfield"
    _package_name: str = "partfield"
    _env_checkpoint_var: str = "AMSPAINT_PARTFIELD_CKPT"


class P3SamLifter(BasePartFieldLifter):
    """Native 3D point-promptable part lifter adapter (P3-SAM) with SAM 2.1 fallback.

    Accepts either per-face 3D part mask proposals (``PartMaskProposals``),
    direct per-face 1D label arrays, or continuous per-face feature embeddings.
    """

    backend_name: str = "p3sam"
    _package_name: str = "p3sam"
    _env_checkpoint_var: str = "AMSPAINT_P3SAM_CKPT"

    def __init__(
        self,
        *,
        proposal_extractor: PartProposalExtractor | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._proposal_extractor = proposal_extractor

    def _has_custom_extractor(self) -> bool:
        return self._proposal_extractor is not None or self._feature_extractor is not None

    def _extract_raw_labels(self, mesh: trimesh.Trimesh) -> np.ndarray:
        if self._proposal_extractor is not None:
            output = self._proposal_extractor(mesh)
        elif self._feature_extractor is not None:
            output = self._feature_extractor(mesh)
        else:
            model = self._load_native_runtime()
            if hasattr(model, "predict_part_proposals"):
                output = model.predict_part_proposals(mesh)
            else:
                output = model.extract_face_features(mesh)

        if isinstance(output, PartMaskProposals):
            return fuse_part_mask_proposals(mesh, output, config=self.partfield_config)

        arr = np.asarray(output)
        if arr.ndim == 1:
            if arr.shape[0] != len(mesh.faces):
                raise ValueError(
                    f"1D part label array must have length {len(mesh.faces)}, got {arr.shape[0]}"
                )
            labels = arr.astype(np.int32, copy=True)
            if labels.size > 0 and int(labels.min()) <= 0:
                labels = np.where(labels >= 0, labels + 1, 0).astype(np.int32)
            return labels
        return cluster_part_field_features(mesh, arr, config=self.partfield_config)


def create_mesh_lifter(
    backend: LifterBackend = "auto",
    *,
    sam_config: SamLifterConfig | None = None,
    partfield_config: PartFieldConfig | None = None,
    feature_extractor: FaceFeatureExtractor | None = None,
    proposal_extractor: PartProposalExtractor | None = None,
    fallback_lifter: MeshSegmentationLifter | None = None,
) -> MeshSegmentationLifter:
    """Instantiate a pluggable 3D segmentation lifter (``auto``, ``partfield``, ``p3sam``, ``sam2``)."""
    mode = backend.strip().lower()
    if mode not in ("auto", "sam2", "partfield", "p3sam"):
        raise ValueError(
            f"Invalid lifter backend {backend!r}; expected one of: auto, sam2, partfield, p3sam"
        )
    sam_cfg = sam_config or SamLifterConfig()

    if mode == "partfield":
        return PartFieldLifter(
            partfield_config=partfield_config,
            feature_extractor=feature_extractor,
            fallback_lifter=fallback_lifter,
        )
    if mode == "p3sam":
        return P3SamLifter(
            partfield_config=partfield_config,
            feature_extractor=feature_extractor,
            proposal_extractor=proposal_extractor,
            fallback_lifter=fallback_lifter,
        )
    if mode == "sam2":
        return Sam2MeshLifter(model_id=sam_cfg.model_id, device=sam_cfg.device)

    # auto: prefer native 3D part-field lifter when available, else SAM 2.1.
    pf = PartFieldLifter(
        partfield_config=partfield_config,
        feature_extractor=feature_extractor,
        fallback_lifter=fallback_lifter,
    )
    if pf.is_available():
        return pf
    p3 = P3SamLifter(
        partfield_config=partfield_config,
        feature_extractor=feature_extractor,
        proposal_extractor=proposal_extractor,
        fallback_lifter=fallback_lifter,
    )
    if p3.is_available():
        return p3
    return fallback_lifter or Sam2MeshLifter(model_id=sam_cfg.model_id, device=sam_cfg.device)


def segment_mesh_multiview(
    mesh: trimesh.Trimesh,
    views: list[RenderedView] | None,
    *,
    config: SamLifterConfig | None = None,
    norm_scale: float = 1.0,
    progress_cb: ProgressCallback | None = None,
    lifter: MeshSegmentationLifter | None = None,
    lifter_backend: LifterBackend = "sam2",
    partfield_config: PartFieldConfig | None = None,
) -> SegmentationResult:
    """Convenience one-shot wrapper for 3D mesh segmentation via SAM 2.1 or native 3D lifters."""
    active_lifter = lifter or create_mesh_lifter(
        lifter_backend,
        sam_config=config,
        partfield_config=partfield_config,
    )
    owns_lifter = lifter is None
    try:
        return active_lifter.segment_mesh(
            mesh, views, config=config, norm_scale=norm_scale, progress_cb=progress_cb
        )
    finally:
        if owns_lifter:
            active_lifter.unload()
