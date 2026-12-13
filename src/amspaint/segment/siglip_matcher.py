"""SigLIP zero-shot region-to-spool matching with geometric & dominant-part fallback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from transformers import SiglipModel, SiglipProcessor

from amspaint import ensure_hf_home
from amspaint.render.moderngl_views import RenderedView
from amspaint.segment.sam_lifter import RegionInfo, SegmentationResult

ProgressCallback = Callable[[str, float, str], None]

DEFAULT_SIGLIP_MODEL_ID = "google/siglip-base-patch16-384"


@dataclass(frozen=True, slots=True)
class SpoolTarget:
    """Target AMS spool slot and optional semantic prompt / reference image."""

    slot: int  # 0-based index (0..K-1)
    name: str
    color_hex: str
    prompt: str = ""
    material: str = "PLA"
    reference_image: str | Path | Image.Image | None = None


@dataclass(frozen=True, slots=True)
class MatchConfig:
    """Configuration for SigLIP region crop scoring and fallback assignment."""

    model_id: str = DEFAULT_SIGLIP_MODEL_ID
    top_k_views: int = 3
    crop_padding_ratio: float = 0.28
    min_crop_size: int = 64
    context_dim_alpha: float = 0.55
    min_confidence: float = 1e-5
    min_margin_ratio: float = 1.05
    ref_image_weight: float = 0.45
    dominant_slot: int | None = None
    device: str | None = None


@dataclass(slots=True)
class MatchResult:
    """Per-region and per-face spool assignments with full SigLIP confidence breakdown."""

    face_slots: np.ndarray  # (F,) int32, 0..K-1
    region_slots: dict[int, int]  # region_id -> slot
    region_scores: dict[int, dict[int, float]]  # region_id -> {slot: confidence}
    region_reasons: dict[int, str]  # region_id -> assignment reason
    active_slots: list[int] = field(default_factory=list)


def _emit(
    progress_cb: ProgressCallback | None,
    stage: str,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))), message)


def _build_region_crop(
    view: RenderedView,
    face_regions: np.ndarray,
    region_id: int,
    *,
    padding_ratio: float,
    min_crop_size: int,
    context_dim_alpha: float,
) -> tuple[Image.Image, int] | None:
    """Create a tight padded RGB crop highlighting region_id with muted context."""
    fg = view.face_id_map >= 0
    if not np.any(fg):
        return None

    region_px = np.zeros_like(fg)
    region_px[fg] = face_regions[view.face_id_map[fg]] == region_id
    ys, xs = np.where(region_px)
    px_count = len(xs)
    if px_count == 0:
        return None

    h, w = fg.shape
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    bw = max(x1 - x0, min_crop_size)
    bh = max(y1 - y0, min_crop_size)
    side = round(max(bw, bh) * (1.0 + 2.0 * padding_ratio))
    side = min(max(side, min_crop_size), max(h, w))

    cy = 0.5 * (y0 + y1)
    cx = 0.5 * (x0 + x1)
    cy0 = max(0, min(h - side, round(cy - side * 0.5)))
    cx0 = max(0, min(w - side, round(cx - side * 0.5)))
    cy1 = min(h, cy0 + side)
    cx1 = min(w, cx0 + side)

    patch = view.shaded_image[cy0:cy1, cx0:cx1].astype(np.float32)
    mask_patch = region_px[cy0:cy1, cx0:cx1]
    fg_patch = fg[cy0:cy1, cx0:cx1]

    # Softly fade non-target foreground so SigLIP isolates the region while keeping silhouette cues
    other_fg = fg_patch & (~mask_patch)
    if np.any(other_fg) and context_dim_alpha > 0.0:
        bg_val = 240.0
        patch[other_fg] = patch[other_fg] * (1.0 - context_dim_alpha) + bg_val * context_dim_alpha

    crop_img = Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8))
    return crop_img, px_count


def _build_prompt_variants(spool: SpoolTarget) -> list[str]:
    raw = spool.prompt.strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return []
    joined = ", ".join(parts)
    prompts: list[str] = [f"3D printed {joined} part", joined]
    if len(parts) > 1:
        for p in parts[:4]:
            prompts.append(f"3D model {p}")
    return list(dict.fromkeys(prompts))


def _extract_image_tensor(feats: object) -> torch.Tensor:
    if isinstance(feats, torch.Tensor):
        return feats
    if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
        return feats.pooler_output
    return feats[0]  # type: ignore[index]


def _load_reference_image(ref: str | Path | Image.Image | None) -> Image.Image | None:
    if ref is None:
        return None
    if isinstance(ref, Image.Image):
        return ref.convert("RGB")
    path = Path(ref)
    if path.exists():
        with Image.open(path) as img:
            return img.convert("RGB")
    return None


class SiglipRegionMatcher:
    """Reusable GPU SigLIP model wrapper for matching 3D regions to AMS spools."""

    def __init__(
        self,
        model_id: str = DEFAULT_SIGLIP_MODEL_ID,
        *,
        device: str | None = None,
    ) -> None:
        ensure_hf_home()
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._processor: SiglipProcessor | None = None
        self._model: SiglipModel | None = None

    def _ensure_loaded(self) -> tuple[SiglipModel, SiglipProcessor]:
        if self._model is None or self._processor is None:
            self._processor = SiglipProcessor.from_pretrained(self.model_id)
            self._model = (
                SiglipModel.from_pretrained(self.model_id)
                .to(self.device, dtype=self.dtype)
                .eval()
            )
        return self._model, self._processor

    def unload(self) -> None:
        """Release GPU memory held by SigLIP."""
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def match_regions(
        self,
        mesh: trimesh.Trimesh,
        views: list[RenderedView],
        segmentation: SegmentationResult,
        spools: list[SpoolTarget],
        *,
        config: MatchConfig | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> MatchResult:
        """Score every segmented 3D region against user spool prompts and reference images."""
        cfg = config or MatchConfig()
        if not spools:
            raise ValueError("At least one SpoolTarget is required.")

        face_regions = segmentation.face_regions
        num_regions = segmentation.num_regions
        num_faces = len(face_regions)
        if num_faces == 0 or num_regions == 0:
            return MatchResult(
                face_slots=np.zeros(num_faces, dtype=np.int32),
                region_slots={},
                region_scores={},
                region_reasons={},
                active_slots=[],
            )

        sorted_spools = sorted(spools, key=lambda s: s.slot)
        all_slot_ids = [s.slot for s in sorted_spools]

        # Collect active text prompts and optional reference images per spool
        prompt_texts: list[str] = []
        prompt_owner_slots: list[int] = []
        ref_images: list[Image.Image] = []
        ref_owner_slots: list[int] = []

        for sp in sorted_spools:
            variants = _build_prompt_variants(sp)
            for v in variants:
                prompt_texts.append(v)
                prompt_owner_slots.append(sp.slot)
            ref_img = _load_reference_image(sp.reference_image)
            if ref_img is not None:
                ref_images.append(ref_img)
                ref_owner_slots.append(sp.slot)

        has_semantic_targets = bool(prompt_texts) or bool(ref_images)
        dominant_slot = _choose_dominant_slot(sorted_spools, cfg.dominant_slot)

        # Geometric fallback if user supplied zero prompts and zero reference images
        if not has_semantic_targets:
            _emit(progress_cb, "siglip_fallback", 0.5, "No semantic prompts; assigning geometric part colors...")
            return _geometric_partition_assignment(
                regions=segmentation.regions,
                face_regions=face_regions,
                slot_ids=all_slot_ids,
                dominant_slot=dominant_slot,
            )

        _emit(progress_cb, "siglip_load", 0.10, f"Loading {cfg.model_id}...")
        model, processor = self._ensure_loaded()

        # Precompute pixel counts per (view, region) to pick top_k_views per region
        view_region_px = np.zeros((len(views), num_regions), dtype=np.int64)
        for v_idx, view in enumerate(views):
            fg = view.face_id_map >= 0
            if np.any(fg):
                rids = face_regions[view.face_id_map[fg]]
                counts = np.bincount(rids, minlength=num_regions)
                view_region_px[v_idx, : len(counts)] = counts[:num_regions]

        crops: list[Image.Image] = []
        crop_meta: list[tuple[int, int]] = []  # (region_id, pixel_weight)
        for rid in range(num_regions):
            top_views = np.argsort(-view_region_px[:, rid])[: max(1, cfg.top_k_views)]
            for v_idx in top_views.tolist():
                if view_region_px[v_idx, rid] <= 0:
                    continue
                built = _build_region_crop(
                    views[v_idx],
                    face_regions,
                    rid,
                    padding_ratio=cfg.crop_padding_ratio,
                    min_crop_size=cfg.min_crop_size,
                    context_dim_alpha=cfg.context_dim_alpha,
                )
                if built is not None:
                    crop_img, px_cnt = built
                    crops.append(crop_img)
                    crop_meta.append((rid, px_cnt))

        region_scores: dict[int, dict[int, float]] = {
            rid: {slot: 0.0 for slot in all_slot_ids} for rid in range(num_regions)
        }

        if crops:
            _emit(progress_cb, "siglip_score", 0.45, f"Scoring {len(crops)} multi-view region crops...")

            # Compute reference image embeddings once if any reference images were provided
            ref_embeds_by_slot: dict[int, torch.Tensor] = {}
            if ref_images:
                ref_inp = processor(images=ref_images, return_tensors="pt").to(self.device)
                if "pixel_values" in ref_inp:
                    ref_inp["pixel_values"] = ref_inp["pixel_values"].to(self.dtype)
                ref_feats = _extract_image_tensor(model.get_image_features(**ref_inp))
                ref_feats = ref_feats / ref_feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                for idx, slot in enumerate(ref_owner_slots):
                    ref_embeds_by_slot[slot] = ref_feats[idx]

            # Score crops in batches to bound VRAM cleanly
            crop_slot_scores = np.zeros((len(crops), len(all_slot_ids)), dtype=np.float64)
            slot_to_col = {slot: col for col, slot in enumerate(all_slot_ids)}
            batch_size = 24

            for start in range(0, len(crops), batch_size):
                batch_imgs = crops[start : start + batch_size]
                if prompt_texts:
                    # CRITICAL: SigLIP requires padding="max_length" and sigmoid (not softmax)
                    inputs = processor(
                        text=prompt_texts,
                        images=batch_imgs,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).to(self.device)
                    if "pixel_values" in inputs:
                        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
                    outputs = model(**inputs)
                    probs = torch.sigmoid(outputs.logits_per_image).float().cpu().numpy()
                    crop_embeds = outputs.image_embeds
                else:
                    img_inp = processor(images=batch_imgs, return_tensors="pt").to(self.device)
                    if "pixel_values" in img_inp:
                        img_inp["pixel_values"] = img_inp["pixel_values"].to(self.dtype)
                    crop_embeds = _extract_image_tensor(model.get_image_features(**img_inp))
                    crop_embeds = crop_embeds / crop_embeds.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    probs = None

                # Aggregate text prompt variant scores per spool (max over variants per spool)
                if probs is not None:
                    for p_idx, owner_slot in enumerate(prompt_owner_slots):
                        col = slot_to_col[owner_slot]
                        crop_slot_scores[start : start + len(batch_imgs), col] = np.maximum(
                            crop_slot_scores[start : start + len(batch_imgs), col],
                            probs[:, p_idx],
                        )

                # Blend optional reference image cosine similarity
                if ref_embeds_by_slot:
                    crop_embeds_norm = crop_embeds / crop_embeds.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    for slot, ref_vec in ref_embeds_by_slot.items():
                        cos_sim = (crop_embeds_norm @ ref_vec).float().cpu().numpy()
                        ref_prob = np.clip(0.5 * (cos_sim + 1.0), 0.0, 1.0)
                        col = slot_to_col[slot]
                        if prompt_texts and slot in prompt_owner_slots:
                            w_ref = cfg.ref_image_weight
                            crop_slot_scores[start : start + len(batch_imgs), col] = (
                                (1.0 - w_ref) * crop_slot_scores[start : start + len(batch_imgs), col]
                                + w_ref * ref_prob
                            )
                        else:
                            crop_slot_scores[start : start + len(batch_imgs), col] = ref_prob

            # Pixel-weighted aggregation across top_k_views per region
            weight_sums = np.zeros(num_regions, dtype=np.float64)
            weighted_scores = np.zeros((num_regions, len(all_slot_ids)), dtype=np.float64)
            for idx, (rid, px_cnt) in enumerate(crop_meta):
                w = float(max(px_cnt, 1))
                weight_sums[rid] += w
                weighted_scores[rid] += w * crop_slot_scores[idx]

            for rid in range(num_regions):
                if weight_sums[rid] > 0:
                    avg = weighted_scores[rid] / weight_sums[rid]
                    for col, slot in enumerate(all_slot_ids):
                        region_scores[rid][slot] = float(avg[col])

        _emit(progress_cb, "siglip_assign", 0.85, "Assigning regions with geometric fallback...")
        active_prompted_slots = sorted(set(prompt_owner_slots) | set(ref_owner_slots))
        region_slots, region_reasons = _assign_regions_with_fallback(
            mesh=mesh,
            regions=segmentation.regions,
            face_regions=face_regions,
            region_scores=region_scores,
            active_prompted_slots=active_prompted_slots,
            all_slot_ids=all_slot_ids,
            dominant_slot=dominant_slot,
            config=cfg,
        )

        face_slots = np.empty(num_faces, dtype=np.int32)
        for rid, slot in region_slots.items():
            face_slots[face_regions == rid] = int(slot)

        active_used = sorted({int(s) for s in region_slots.values()})
        _emit(
            progress_cb,
            "siglip_done",
            1.0,
            f"Matched {num_regions} regions onto {len(active_used)} AMS spool slots.",
        )

        return MatchResult(
            face_slots=face_slots,
            region_slots=region_slots,
            region_scores=region_scores,
            region_reasons=region_reasons,
            active_slots=active_used,
        )


def _choose_dominant_slot(spools: list[SpoolTarget], explicit_dominant: int | None) -> int:
    if explicit_dominant is not None:
        return int(explicit_dominant)
    body_keywords = ("body", "base", "main", "shell", "skin", "scales", "armor", "hull", "torso")
    for sp in spools:
        txt = f"{sp.name} {sp.prompt}".lower()
        if any(kw in txt for kw in body_keywords):
            return sp.slot
    # Prefer first spool without an eyes/accent-only prompt, else slot 0
    detail_keywords = ("eye", "pupil", "claw", "tooth", "teeth", "buckle", "button", "trim")
    for sp in spools:
        txt = f"{sp.name} {sp.prompt}".lower()
        if not any(kw in txt for kw in detail_keywords):
            return sp.slot
    return spools[0].slot


def _geometric_partition_assignment(
    *,
    regions: list[RegionInfo],
    face_regions: np.ndarray,
    slot_ids: list[int],
    dominant_slot: int,
) -> MatchResult:
    """Assign regions deterministically by area rank when no semantic prompts exist."""
    ordered_regions = sorted(regions, key=lambda r: r.area_norm, reverse=True)
    non_dom = [s for s in slot_ids if s != dominant_slot]
    cycle = [dominant_slot] + non_dom

    region_slots: dict[int, int] = {}
    region_scores: dict[int, dict[int, float]] = {}
    region_reasons: dict[int, str] = {}
    for rank, reg in enumerate(ordered_regions):
        assigned = cycle[rank % len(cycle)]
        region_slots[reg.region_id] = assigned
        region_scores[reg.region_id] = {s: (1.0 if s == assigned else 0.0) for s in slot_ids}
        region_reasons[reg.region_id] = "geometric_partition"

    face_slots = np.empty(len(face_regions), dtype=np.int32)
    for rid, slot in region_slots.items():
        face_slots[face_regions == rid] = slot

    return MatchResult(
        face_slots=face_slots,
        region_slots=region_slots,
        region_scores=region_scores,
        region_reasons=region_reasons,
        active_slots=sorted(set(region_slots.values())),
    )


def _assign_regions_with_fallback(
    *,
    mesh: trimesh.Trimesh,
    regions: list[RegionInfo],
    face_regions: np.ndarray,
    region_scores: dict[int, dict[int, float]],
    active_prompted_slots: list[int],
    all_slot_ids: list[int],
    dominant_slot: int,
    config: MatchConfig,
) -> tuple[dict[int, int], dict[int, str]]:
    """Assign each region to its best SigLIP spool, falling back cleanly when ambiguous."""
    region_slots: dict[int, int] = {}
    region_reasons: dict[int, str] = {}
    single_prompt_mode = len(active_prompted_slots) == 1 and len(all_slot_ids) > 1

    # Single-prompt case: e.g. user only labeled "eyes" -> pick confident/smaller regions for that prompt,
    # and assign remaining dominant body regions to dominant_slot
    if single_prompt_mode:
        target_slot = active_prompted_slots[0]
        scores_arr = np.array([region_scores[r.region_id][target_slot] for r in regions], dtype=np.float64)
        median_score = float(np.median(scores_arr)) if len(scores_arr) > 0 else 0.0
        for reg in regions:
            sc = region_scores[reg.region_id][target_slot]
            if sc >= max(config.min_confidence, median_score) and dominant_slot != target_slot:
                region_slots[reg.region_id] = target_slot
                region_reasons[reg.region_id] = "siglip"
            else:
                region_slots[reg.region_id] = dominant_slot
                region_reasons[reg.region_id] = "fallback_dominant"
        return region_slots, region_reasons

    # Multi-prompt case: assign confident SigLIP winners first.
    # Normalize per-prompt bias across regions when >=3 regions exist so a single
    # high-bias prompt does not sweep unrelated parts of a monochrome clay render.
    num_r = len(regions)
    calibrated: dict[int, dict[int, float]] = {r.region_id: {} for r in regions}
    if num_r >= 3:
        col_stats: dict[int, tuple[float, float]] = {}
        global_max = 1e-8
        for slot in active_prompted_slots:
            col_vals = np.array([region_scores[r.region_id][slot] for r in regions], dtype=np.float64)
            c_min = float(np.min(col_vals))
            c_max = float(np.max(col_vals))
            col_stats[slot] = (c_min, c_max)
            global_max = max(global_max, c_max)

        for slot in active_prompted_slots:
            c_min, c_max = col_stats[slot]
            eligible = (c_max >= config.min_confidence) and (c_max >= 0.005 * global_max)
            span = c_max - c_min
            for r in regions:
                raw_v = region_scores[r.region_id][slot]
                global_rel = raw_v / max(global_max, 1e-8)
                if eligible and span > 1e-8:
                    min_max = (raw_v - c_min) / span
                    calibrated[r.region_id][slot] = 0.85 * min_max + 0.15 * global_rel
                else:
                    calibrated[r.region_id][slot] = 0.15 * global_rel
    else:
        for r in regions:
            for slot in active_prompted_slots:
                calibrated[r.region_id][slot] = region_scores[r.region_id][slot]

    unassigned: list[int] = []
    for reg in regions:
        rid = reg.region_id
        cand_scores = [(slot, calibrated[rid][slot]) for slot in active_prompted_slots]
        cand_scores.sort(key=lambda pair: pair[1], reverse=True)
        best_slot, best_score = cand_scores[0]
        raw_best = region_scores[rid][best_slot]
        second_score = cand_scores[1][1] if len(cand_scores) > 1 else 0.0

        margin_ok = best_score >= max(second_score * config.min_margin_ratio, 1e-12)
        if raw_best >= config.min_confidence and (margin_ok or raw_best >= 0.05):
            region_slots[rid] = best_slot
            region_reasons[rid] = "siglip"
        else:
            unassigned.append(rid)

    if unassigned:
        # Build region adjacency from mesh faces to inherit from dominant neighbor when possible
        adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
        adj_regions: dict[int, list[int]] = {r.region_id: [] for r in regions}
        if len(adj) > 0:
            r_u = face_regions[adj[:, 0]]
            r_v = face_regions[adj[:, 1]]
            diff = r_u != r_v
            for u, v in zip(r_u[diff].tolist(), r_v[diff].tolist()):
                adj_regions[u].append(v)
                adj_regions[v].append(u)

        area_by_rid = {r.region_id: r.area_norm for r in regions}
        for rid in unassigned:
            assigned_nbrs = [n for n in adj_regions.get(rid, []) if n in region_slots]
            if assigned_nbrs:
                slot_area: dict[int, float] = {}
                for n in assigned_nbrs:
                    s = region_slots[n]
                    slot_area[s] = slot_area.get(s, 0.0) + area_by_rid.get(n, 1.0)
                region_slots[rid] = max(slot_area.items(), key=lambda kv: kv[1])[0]
                region_reasons[rid] = "fallback_adjacent"
            else:
                region_slots[rid] = dominant_slot
                region_reasons[rid] = "fallback_dominant"

    return region_slots, region_reasons


def match_regions_to_spools(
    mesh: trimesh.Trimesh,
    views: list[RenderedView],
    segmentation: SegmentationResult,
    spools: list[SpoolTarget],
    *,
    config: MatchConfig | None = None,
    progress_cb: ProgressCallback | None = None,
) -> MatchResult:
    """Convenience one-shot wrapper for SigLIP region-to-spool matching."""
    matcher = SiglipRegionMatcher(
        model_id=(config.model_id if config else DEFAULT_SIGLIP_MODEL_ID),
        device=(config.device if config else None),
    )
    try:
        return matcher.match_regions(
            mesh,
            views,
            segmentation,
            spools,
            config=config,
            progress_cb=progress_cb,
        )
    finally:
        matcher.unload()
