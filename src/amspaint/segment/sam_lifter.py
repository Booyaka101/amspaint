"""SAM 2.1 multi-view segmentation and SAMesh-style 2D-to-3D graph lifting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import igraph as ig
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from transformers import Sam2Model, Sam2Processor

from amspaint import ensure_hf_home
from amspaint.render.moderngl_views import RenderedView

ProgressCallback = Callable[[str, float, str], None]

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
    smoothness_lambda: float = 6.0
    repartition_sweeps: int = 1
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
    """Output of SAM 2.1 multi-view 3D lifting on a proxy mesh."""

    face_regions: np.ndarray  # (F,) int32, contiguous 0..R-1
    num_regions: int
    regions: list[RegionInfo]
    view_label_maps: list[np.ndarray]  # per-view (H, W) int32 merged 2D masks


def _emit(
    progress_cb: ProgressCallback | None,
    stage: str,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))), message)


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
    min_pixels = (
        config.face_vote_min_pixels
        if config.face_vote_min_pixels is not None
        else min(16, max(3, num_faces // 1500))
    )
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
        keep = counts > min_pixels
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
            partition = g.community_leiden(objective_function="modularity", resolution=0.0)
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


def _refine_and_smooth_regions(
    mesh: trimesh.Trimesh,
    face_labels: np.ndarray,
    config: SamLifterConfig,
) -> np.ndarray:
    """Remove small islands, fill unlabeled holes, split disconnected components, and min-cut smooth."""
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

    # 3. Split disconnected components into distinct contiguous region IDs (0..R-1)
    labels = _split_disconnected_components(num_faces, adj, labels)

    # 4. Fast vectorized igraph alpha-expansion min-cut boundary snapping onto geometric creases
    if config.repartition_sweeps > 0 and config.smoothness_lambda > 0.0:
        angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
        smooth_caps = np.maximum(
            1e-4,
            -float(config.smoothness_lambda) * np.log(np.clip(angles / np.pi, 0.0, 1.0) + 1e-20),
        )
        labels = _alpha_expansion_igraph(
            num_faces=num_faces,
            adj=adj,
            smooth_caps=smooth_caps,
            labels=labels,
            sweeps=config.repartition_sweeps,
        )
        labels = _split_disconnected_components(num_faces, adj, labels)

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
            # Nodes in sink partition (partition[1]) switch to alpha
            sink_side = np.array([n for n in cut.partition[1] if n < num_faces], dtype=np.int64)
            if len(sink_side) > 0:
                newly_flipped = sink_side[~is_alpha[sink_side]]
                if len(newly_flipped) > 0:
                    out[newly_flipped] = alpha
                    changed = True
        if not changed:
            break

    return out


class Sam2MeshLifter:
    """Reusable GPU SAM 2.1 model wrapper for multi-view 3D mesh segmentation."""

    def __init__(
        self,
        model_id: str = DEFAULT_SAM2_MODEL_ID,
        *,
        device: str | None = None,
    ) -> None:
        ensure_hf_home()
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self._processor: Sam2Processor | None = None
        self._model: Sam2Model | None = None

    def _ensure_loaded(self) -> tuple[Sam2Model, Sam2Processor]:
        if self._model is None or self._processor is None:
            self._processor = Sam2Processor.from_pretrained(self.model_id)
            self._model = (
                Sam2Model.from_pretrained(self.model_id)
                .to(self.device, dtype=self.dtype)
                .eval()
            )
        return self._model, self._processor

    def unload(self) -> None:
        """Release GPU memory held by SAM 2.1."""
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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

        _emit(progress_cb, "sam2_smooth", 0.90, "Refining 3D components and snapping boundaries...")
        face_regions = _refine_and_smooth_regions(mesh, raw_face_labels, cfg)
        num_regions = int(face_regions.max()) + 1 if len(face_regions) > 0 else 0

        regions = compute_region_metadata(
            mesh, views, face_regions, num_regions, norm_scale=norm_scale
        )
        _emit(
            progress_cb,
            "sam2_done",
            1.0,
            f"Segmented {num_regions} contiguous 3D regions across {num_faces:,} faces.",
        )

        return SegmentationResult(
            face_regions=face_regions,
            num_regions=num_regions,
            regions=regions,
            view_label_maps=view_label_maps,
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


def segment_mesh_multiview(
    mesh: trimesh.Trimesh,
    views: list[RenderedView],
    *,
    config: SamLifterConfig | None = None,
    norm_scale: float = 1.0,
    progress_cb: ProgressCallback | None = None,
) -> SegmentationResult:
    """Convenience one-shot wrapper for SAM 2.1 multi-view 3D mesh segmentation."""
    lifter = Sam2MeshLifter(
        model_id=(config.model_id if config else DEFAULT_SAM2_MODEL_ID),
        device=(config.device if config else None),
    )
    try:
        return lifter.segment_mesh_views(
            mesh, views, config=config, norm_scale=norm_scale, progress_cb=progress_cb
        )
    finally:
        lifter.unload()
