"""Local Qwen3-VL Set-of-Mark (SoM) holistic 3D part naming and filament assignment."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from amspaint import ensure_hf_home
from amspaint.render.moderngl_views import RenderConfig, render_multiview, turntable_views
from amspaint.segment._model_base import BaseVisionModel, ProgressCallback
from amspaint.segment._model_base import emit_progress as _emit
from amspaint.segment.sam_lifter import SegmentationResult
from amspaint.segment.siglip_matcher import (
    MatchResult,
    SpoolTarget,
    _choose_dominant_slot,
    _load_reference_image,
)

try:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
except ImportError:  # pragma: no cover - guarded by runtime check
    AutoProcessor = None  # type: ignore[assignment,misc]
    Qwen3VLForConditionalGeneration = None  # type: ignore[assignment,misc]

DEFAULT_VLM_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"

# Distinct, matte-friendly colors for the 2x2 Set-of-Mark sheet (never clash with dark badge pills)
SOM_COLOR_PALETTE: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("red", (0.88, 0.25, 0.25)),
    ("blue", (0.24, 0.50, 0.90)),
    ("green", (0.22, 0.74, 0.36)),
    ("yellow", (0.94, 0.80, 0.18)),
    ("purple", (0.64, 0.34, 0.88)),
    ("cyan", (0.18, 0.78, 0.82)),
    ("orange", (0.94, 0.52, 0.18)),
    ("pink", (0.92, 0.42, 0.72)),
    ("lime", (0.58, 0.84, 0.22)),
    ("teal", (0.16, 0.58, 0.56)),
    ("indigo", (0.36, 0.36, 0.86)),
    ("coral", (0.92, 0.46, 0.44)),
    ("olive", (0.62, 0.66, 0.22)),
    ("sky", (0.42, 0.76, 0.96)),
    ("magenta", (0.82, 0.22, 0.62)),
    ("brown", (0.66, 0.44, 0.28)),
    ("mint", (0.46, 0.88, 0.68)),
    ("gold", (0.84, 0.68, 0.26)),
    ("crimson", (0.72, 0.16, 0.28)),
    ("azure", (0.18, 0.64, 0.92)),
    ("emerald", (0.16, 0.66, 0.44)),
    ("amber", (0.92, 0.68, 0.14)),
    ("violet", (0.52, 0.28, 0.78)),
    ("aqua", (0.34, 0.86, 0.86)),
    ("tangerine", (0.96, 0.42, 0.20)),
    ("rose", (0.88, 0.34, 0.56)),
)

_VIEW_TITLES = ("Front-Right", "Rear-Right", "Rear-Left", "Front-Left")


def region_letter_label(region_id: int) -> str:
    """Convert a 0-based region index to a disjoint alphabetic Set-of-Mark ID (A..Z, AA..)."""
    if region_id < 0:
        return "?"
    if region_id < 26:
        return chr(ord("A") + region_id)
    q, r = divmod(region_id - 26, 26)
    return f"{chr(ord('A') + q)}{chr(ord('A') + r)}"


def bay_label_for_slot(slot_index: int) -> str:
    """Format a 0-based AMS slot index as A1..A4, B1..B4, etc."""
    return f"{chr(ord('A') + (slot_index // 4))}{(slot_index % 4) + 1}"


def is_qwen_vl_cached(model_id: str = DEFAULT_VLM_MODEL_ID) -> bool:
    """Return True if ``model_id`` has a valid config snapshot inside HF_HOME."""
    hf_home = ensure_hf_home()
    snapshots_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not snapshots_dir.exists():
        return False
    try:
        return any(
            snap.is_dir() and (snap / "config.json").exists()
            for snap in snapshots_dir.iterdir()
        )
    except OSError:
        return False


def is_qwen_vl_available(*, require_cached: bool = False, model_id: str = DEFAULT_VLM_MODEL_ID) -> bool:
    """Check whether CUDA, transformers Qwen3-VL classes, and (optionally) local cache exist."""
    if Qwen3VLForConditionalGeneration is None or AutoProcessor is None:
        return False
    if not torch.cuda.is_available():
        return False
    if require_cached:
        return is_qwen_vl_cached(model_id)
    return True


@dataclass(frozen=True, slots=True)
class VlmPaintConfig:
    """Configuration for Set-of-Mark rendering and Qwen3-VL inference."""

    model_id: str = DEFAULT_VLM_MODEL_ID
    cell_size: int = 440
    camera_distance: float = 3.55
    style_prompt: str = ""
    enforce_symmetry: bool = True
    max_new_tokens: int = 900
    device: str | None = None


def _load_badge_fonts() -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, ImageFont.ImageFont | ImageFont.FreeTypeFont]:
    for font_name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            badge_font = ImageFont.truetype(font_name, 15)
            title_font = ImageFont.truetype(font_name, 13)
            return badge_font, title_font
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=15), ImageFont.load_default(size=13)
    except TypeError:
        default = ImageFont.load_default()
        return default, default


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    bx: int,
    by: int,
    label: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    l, t, r, b = draw.textbbox((0, 0), label, font=font)
    tw, th = r - l, b - t
    pad_x, pad_y = 6, 3
    half_w = max(11, round(tw * 0.5) + pad_x)
    half_h = max(10, round(th * 0.5) + pad_y)
    draw.rounded_rectangle(
        [bx - half_w, by - half_h, bx + half_w, by + half_h],
        radius=4,
        fill=(15, 17, 22),
        outline=(255, 255, 255),
        width=2,
    )
    tx = bx - l - tw * 0.5
    ty = by - t - th * 0.5
    draw.text((tx, ty), label, fill=(255, 255, 255), font=font)


def render_som_contact_sheet(
    mesh: trimesh.Trimesh,
    face_regions: np.ndarray,
    num_regions: int,
    *,
    cell_size: int = 440,
    camera_distance: float = 3.55,
) -> Image.Image:
    """Render a framed 2x2 Set-of-Mark upright contact sheet with interior letter badges."""
    n_reg = max(1, int(num_regions))
    palette = np.array(
        [SOM_COLOR_PALETTE[i % len(SOM_COLOR_PALETTE)][1] for i in range(n_reg)],
        dtype=np.float32,
    )
    fcols = palette[np.clip(face_regions, 0, n_reg - 1)]
    cameras = turntable_views(
        azimuths_deg=(35.0, 125.0, 215.0, 305.0),
        elevation_deg=22.0,
        camera_distance=camera_distance,
        fov_deg=40.0,
    )
    views = render_multiview(
        mesh,
        config=RenderConfig(
            num_views=4,
            image_size=cell_size,
            camera_distance=camera_distance,
            fov_deg=40.0,
            background_rgb=(242, 244, 248),
        ),
        face_colors=fcols,
        cameras=cameras,
    )

    pad = 12
    total_size = pad * 3 + cell_size * 2
    sheet = Image.new("RGB", (total_size, total_size), (26, 28, 34))
    draw = ImageDraw.Draw(sheet)
    badge_font, title_font = _load_badge_fonts()

    badged_regions: set[int] = set()
    best_small: dict[int, tuple[int, int, int]] = {}  # rid -> (area, bx, by)

    for si, view in enumerate(views):
        ox = pad + (si % 2) * (cell_size + pad)
        oy = pad + (si // 2) * (cell_size + pad)
        sheet.paste(Image.fromarray(view.shaded_image), (ox, oy))
        draw.rectangle(
            [ox, oy, ox + cell_size - 1, oy + cell_size - 1],
            outline=(58, 64, 76),
            width=2,
        )
        title = _VIEW_TITLES[si] if si < len(_VIEW_TITLES) else f"View {si + 1}"
        tl, tt, tr, tb = draw.textbbox((0, 0), title, font=title_font)
        tw, th = tr - tl, tb - tt
        pill_w = max(84, tw + 14)
        pill_h = max(20, th + 8)
        draw.rounded_rectangle(
            [ox + 8, oy + 8, ox + 8 + pill_w, oy + 8 + pill_h],
            radius=4,
            fill=(26, 28, 34),
        )
        draw.text((ox + 15 - tl, oy + 8 + (pill_h - th) * 0.5 - tt), title, fill=(222, 226, 236), font=title_font)

        fg = view.face_id_map >= 0
        if not np.any(fg):
            continue
        rmap = np.full(view.face_id_map.shape, -1, dtype=np.int32)
        rmap[fg] = face_regions[view.face_id_map[fg]]

        for rid in range(num_regions):
            mask = rmap == rid
            px_area = int(np.count_nonzero(mask))
            if px_area < 12:
                continue
            dist = ndimage.distance_transform_edt(mask)
            cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
            bx, by = ox + int(cx), oy + int(cy)
            if px_area >= 80:
                _draw_badge(draw, bx, by, region_letter_label(rid), badge_font)
                badged_regions.add(rid)
            elif rid not in best_small or px_area > best_small[rid][0]:
                best_small[rid] = (px_area, bx, by)

    # Guarantee small detail parts (eyes, small fins, chimney rims) appear at least once
    for rid in range(num_regions):
        if rid not in badged_regions and rid in best_small:
            _, bx, by = best_small[rid]
            _draw_badge(draw, bx, by, region_letter_label(rid), badge_font)

    return sheet


def build_region_geometry_summary(
    mesh: trimesh.Trimesh,
    face_regions: np.ndarray,
    num_regions: int,
    symmetric_pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
) -> str:
    """Summarize each 3D region's SoM badge color, Z-height span, area %, and normal shape."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    centers = verts[faces].mean(axis=1)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total_area = max(float(areas.sum()), 1e-8)

    zmin = float(verts[:, 2].min()) if len(verts) > 0 else 0.0
    zmax = float(verts[:, 2].max()) if len(verts) > 0 else 1.0
    zspan = max(zmax - zmin, 1e-6)

    lines: list[str] = []
    for rid in range(num_regions):
        mask = face_regions == rid
        if not np.any(mask):
            continue
        area_pct = 100.0 * float(areas[mask].sum()) / total_area
        zs = (centers[mask, 2] - zmin) / zspan * 100.0
        zlo = int(np.percentile(zs, 5))
        zhi = int(np.percentile(zs, 95))
        nz_mean = float(np.abs(normals[mask, 2]).mean())
        if nz_mean > 0.65:
            orient = "flat/horizontal"
        elif nz_mean < 0.35:
            orient = "vertical walls"
        else:
            orient = "curved 3D"
        cname = SOM_COLOR_PALETTE[rid % len(SOM_COLOR_PALETTE)][0]
        lbl = region_letter_label(rid)
        lines.append(
            f"- Region {lbl} (colored {cname}): Z-height {zlo}%..{zhi}%, area {area_pct:.1f}%, {orient}"
        )

    if symmetric_pairs:
        pair_text = ", ".join(
            f"{region_letter_label(a)}&{region_letter_label(b)}" for a, b in symmetric_pairs
        )
        lines.append(
            f"Symmetric left/right mirror pairs (MUST share the same AMS bay): {pair_text}"
        )
    return "\n".join(lines)


def _strip_json_wrappers(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    decoder = json.JSONDecoder()
    pos = 0
    while (start := cleaned.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return cleaned[start:end]
        except json.JSONDecodeError:
            pass
        pos = start + 1
    return cleaned


_COLOR_WORD_PATTERN = re.compile(
    r"^(?:" + "|".join(re.escape(name) for name, _ in SOM_COLOR_PALETTE) + r")\s+",
    flags=re.IGNORECASE,
)


def _clean_part_name(raw_name: str, label: str) -> str:
    stripped = _COLOR_WORD_PATTERN.sub("", raw_name.strip()).strip()
    if not stripped:
        return f"Part {label}"
    return stripped[0].upper() + stripped[1:]


def _resolve_bay_slot(
    bay_raw: Any,
    bay_to_slot: dict[str, int],
    spool_name_lookup: dict[str, int],
    default_slot: int,
) -> tuple[int, bool]:
    if bay_raw is None:
        return default_slot, False
    token = str(bay_raw).strip().upper()
    if token in bay_to_slot:
        return bay_to_slot[token], True
    head = token.split()[0].strip(",.:;()[]") if token else ""
    if head in bay_to_slot:
        return bay_to_slot[head], True
    bay_match = re.search(r"\b([A-D][1-4])\b", token)
    if bay_match and bay_match.group(1) in bay_to_slot:
        return bay_to_slot[bay_match.group(1)], True
    if token.isdigit():
        idx_1 = int(token) - 1
        if idx_1 in bay_to_slot.values():
            return idx_1, True
    lower_tok = str(bay_raw).strip().lower()
    # Check longer names first so "dark red" matches before "red"
    for sp_name, slot_idx in sorted(spool_name_lookup.items(), key=lambda kv: len(kv[0]), reverse=True):
        if sp_name and sp_name in lower_tok:
            return slot_idx, True
    return default_slot, False


def parse_vlm_paint_response(
    raw_text: str,
    num_regions: int,
    bay_to_slot: dict[str, int],
    *,
    spool_names: dict[int, str] | None = None,
    dominant_slot: int = 0,
    symmetric_pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
    enforce_symmetry: bool = True,
) -> tuple[str, dict[int, int], dict[int, str], dict[int, str]]:
    """Parse VLM JSON into object name, slot mapping, part names, and reasons."""
    json_str = _strip_json_wrappers(raw_text)
    parsed: dict[str, Any] = {}
    try:
        loaded = json.loads(json_str)
        if isinstance(loaded, dict):
            parsed = loaded
    except json.JSONDecodeError:
        parsed = {}

    object_name = str(parsed.get("object", "")).strip()
    raw_regions = parsed.get("regions", {})
    if not isinstance(raw_regions, dict):
        raw_regions = {}

    # Normalize keys to uppercase so "a", "A", or "Region A" all match
    norm_regions: dict[str, Any] = {}
    for k, v in raw_regions.items():
        norm_key = str(k).strip().upper()
        if norm_key.startswith("REGION "):
            norm_key = norm_key[7:].strip()
        norm_regions[norm_key] = v
    spool_name_lookup = {name.lower(): idx for idx, name in (spool_names or {}).items() if name}

    region_slots: dict[int, int] = {}
    region_names: dict[int, str] = {}
    region_reasons: dict[int, str] = {}
    matched_flag: dict[int, bool] = {}

    for rid in range(num_regions):
        lbl = region_letter_label(rid)
        entry = norm_regions.get(lbl)
        part_name = ""
        bay_val: Any = None
        if isinstance(entry, dict):
            part_name = str(entry.get("part", "")).strip()
            bay_val = entry.get("bay")
        elif isinstance(entry, str):
            bay_val = entry

        slot_idx, matched = _resolve_bay_slot(bay_val, bay_to_slot, spool_name_lookup, dominant_slot)
        region_slots[rid] = slot_idx
        matched_flag[rid] = matched
        clean_part = _clean_part_name(part_name, lbl)
        region_names[rid] = clean_part
        region_reasons[rid] = f"qwen3-vl: {clean_part}" if matched else f"fallback: {clean_part}"

    if enforce_symmetry and symmetric_pairs:
        for a, b in symmetric_pairs:
            if a not in region_slots or b not in region_slots:
                continue
            # Prefer larger region `a` unless only `b` had a valid match
            if matched_flag.get(b, False) and not matched_flag.get(a, False):
                chosen = region_slots[b]
                donor_part = region_names[b]
                region_slots[a] = chosen
                region_names[a] = donor_part
                region_reasons[a] = f"qwen3-vl (symmetry): {donor_part}"
            elif region_slots[a] != region_slots[b]:
                chosen = region_slots[a]
                region_slots[b] = chosen
                region_reasons[b] = f"qwen3-vl (symmetry): {region_names[a]}"

    return object_name, region_slots, region_names, region_reasons


class QwenVLPainter(BaseVisionModel):
    """Holistic Set-of-Mark VLM painter backed by local Qwen3-VL-4B-Instruct."""

    _model_cls = Qwen3VLForConditionalGeneration
    _processor_cls = AutoProcessor
    _cuda_dtype = torch.bfloat16
    _load_with_dtype = True

    def __init__(
        self,
        model_id: str = DEFAULT_VLM_MODEL_ID,
        *,
        device: str | None = None,
    ) -> None:
        if Qwen3VLForConditionalGeneration is None or AutoProcessor is None:
            raise RuntimeError(
                "transformers in this environment does not expose Qwen3VLForConditionalGeneration."
            )
        super().__init__(model_id, device=device)

    @torch.no_grad()
    def paint_regions(
        self,
        mesh: trimesh.Trimesh,
        segmentation: SegmentationResult,
        spools: list[SpoolTarget],
        *,
        config: VlmPaintConfig | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> MatchResult:
        """Name all 3D segmented regions and assign AMS filament bays holistically."""
        cfg = config or VlmPaintConfig()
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
                backend_used="qwen_vl",
            )

        sorted_spools = sorted(spools, key=lambda s: s.slot)
        bay_to_slot = {bay_label_for_slot(s.slot): s.slot for s in sorted_spools}
        spool_names = {s.slot: s.name for s in sorted_spools}
        dominant_slot = _choose_dominant_slot(sorted_spools, None)

        _emit(progress_cb, "vlm_render", 0.12, "Rendering Set-of-Mark multi-angle sheet...")
        som_img = render_som_contact_sheet(
            mesh,
            face_regions,
            num_regions,
            cell_size=cfg.cell_size,
            camera_distance=cfg.camera_distance,
        )
        reg_summary = build_region_geometry_summary(
            mesh,
            face_regions,
            num_regions,
            segmentation.symmetric_pairs,
        )

        # Gather any user-supplied bay reference images cleanly
        images: list[Image.Image] = [som_img]
        ref_content_items: list[dict[str, Any]] = []
        spool_lines: list[str] = []
        has_any_prompt = any(bool(s.prompt.strip()) for s in sorted_spools)
        for sp in sorted_spools:
            bay = bay_label_for_slot(sp.slot)
            hint = sp.prompt.strip() or "no fixed part restriction (assign naturally if appropriate)"
            spool_lines.append(f"- {bay} ({sp.name}, {sp.color_hex}, {sp.material}): {hint}")
            ref_img = _load_reference_image(sp.reference_image)
            if ref_img is not None:
                images.append(ref_img)
                ref_content_items.append(
                    {"type": "text", "text": f"Reference photo for AMS Bay {bay} ({sp.name}):"}
                )
                ref_content_items.append({"type": "image", "image": ref_img})

        letter_list = ", ".join(region_letter_label(r) for r in range(num_regions))
        bay_range = ", ".join(bay_to_slot.keys())
        style_line = f"\nUser style preference: {cfg.style_prompt.strip()}\n" if cfg.style_prompt.strip() else ""
        blank_guidance = (
            ""
            if has_any_prompt
            else "\nSince no bay-specific part hints were provided, choose realistic, cohesive colors across the listed filaments so main body and small details contrast cleanly.\n"
        )

        prompt_text = (
            f"You are an expert 3D printing colorist preparing a multi-color Bambu Lab AMS print.\n"
            f"The main 2x2 image shows 4 upright angles (Front-Right, Rear-Right, Rear-Left, Front-Left) of ONE 3D model divided into {num_regions} regions labeled {letter_list}.\n"
            f"Region geometry facts (color in image, Z height from bottom 0% to top 100%, area %, shape):\n{reg_summary}\n\n"
            f"Available AMS Filament Bays:\n" + "\n".join(spool_lines) + "\n"
            f"{style_line}{blank_guidance}\n"
            f"Instructions:\n"
            f"1. Identify what 3D object this model represents (e.g. 'tugboat', 'cow', 'duck swim ring', 'goldfish', 'robot').\n"
            f"2. For EVERY letter ({letter_list}), first state the specific physical part name seen in the image (2-4 words, without naming the temporary mask color like red/blue/green/purple/coral), then assign the single best AMS bay ({bay_range}).\n"
            f"3. Any listed symmetric mirror pairs MUST share the same AMS bay.\n"
            f'Return ONLY valid JSON: {{"object": "...", "regions": {{"A": {{"part": "physical part name", "bay": "A1"}}}}}}'
        )

        content: list[dict[str, Any]] = [{"type": "image", "image": som_img}, *ref_content_items, {"type": "text", "text": prompt_text}]
        messages = [{"role": "user", "content": content}]

        _emit(progress_cb, "vlm_load", 0.35, f"Loading {cfg.model_id}...")
        model, processor = self._ensure_loaded()

        _emit(progress_cb, "vlm_infer", 0.60, f"Reasoning over {num_regions} 3D parts with Qwen3-VL...")
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[chat_text],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        generated = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
        )
        out_ids = generated[:, inputs.input_ids.shape[1] :]
        raw_reply = processor.batch_decode(out_ids, skip_special_tokens=True)[0]

        _emit(progress_cb, "vlm_assign", 0.90, "Applying holistic part-to-bay assignments...")
        object_name, region_slots, region_names, region_reasons = parse_vlm_paint_response(
            raw_reply,
            num_regions,
            bay_to_slot,
            spool_names=spool_names,
            dominant_slot=dominant_slot,
            symmetric_pairs=segmentation.symmetric_pairs,
            enforce_symmetry=cfg.enforce_symmetry,
        )

        slot_ids = [s.slot for s in sorted_spools]
        region_scores: dict[int, dict[int, float]] = {
            rid: {s: (1.0 if s == region_slots[rid] else 0.0) for s in slot_ids}
            for rid in range(num_regions)
        }

        face_slots = np.full(num_faces, int(dominant_slot), dtype=np.int32)
        for rid, slot in region_slots.items():
            face_slots[face_regions == rid] = int(slot)

        active_used = sorted({int(s) for s in region_slots.values()})
        label_info = f" ({object_name})" if object_name else ""
        _emit(
            progress_cb,
            "vlm_done",
            1.0,
            f"Painted {num_regions} named parts{label_info} onto {len(active_used)} AMS bays.",
        )

        return MatchResult(
            face_slots=face_slots,
            region_slots=region_slots,
            region_scores=region_scores,
            region_reasons=region_reasons,
            active_slots=active_used,
            region_names=region_names,
            object_name=object_name,
            backend_used="qwen_vl",
        )
