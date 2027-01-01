"""FastAPI studio backend, SSE job streaming, and shared headless pipeline helpers."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import trimesh
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from amspaint import DEFAULT_HF_HOME, __version__, ensure_hf_home
from amspaint.export.bambu_3mf import Bambu3MFData, export_bambu_3mf, read_bambu_3mf
from amspaint.export.project_io import AmspaintProject
from amspaint.mesh.loader import (
    MeshBundle,
    MeshLoadError,
    MeshStats,
    emit_progress,
    load_and_prepare_mesh,
)
from amspaint.optimize.swap_planner import (
    FlushVolumeConfig,
    LayerSwapPlan,
    OptimizationResult,
    SwapPlanner,
    SwapStats,
    _flush_vector_from_matrix,
    compute_rack_flush_volumes,
    validate_flush_matrix_for_slots,
)
from amspaint.presets.spools import (
    FILAMENT_PRESETS,
    SpoolRack,
    SpoolSlot,
    default_rack,
    presets_by_series,
)
from amspaint.segment.texture_painter import (
    TexturePaintConfig,
    TextureRegionInfo,
    auto_pick_spools_for_bundle,
    paint_textured_mesh,
)

if TYPE_CHECKING:
    from amspaint.segment.sam_lifter import SegmentationResult
    from amspaint.segment.siglip_matcher import SpoolTarget

DEFAULT_SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"
DEFAULT_VLM_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_SIGLIP_MODEL_ID = "google/siglip-base-patch16-384"

STATIC_DIR = Path(__file__).parent / "static"
MAX_SESSIONS = 16
MAX_JOBS = 24

ProgressCallback = Callable[[str, float, str], None]


FlushMetric = Literal["ciede2000", "cie76"]
LifterChoice = Literal["auto", "sam2", "partfield", "p3sam"]


def _probe_optional_lifter(package_name: str, env_var: str) -> bool:
    """Probe optional 3D part-field runtime and checkpoint without importing torch."""
    if importlib.util.find_spec(package_name) is None:
        return False
    raw_ckpt = os.environ.get(env_var)
    return bool(raw_ckpt and Path(raw_ckpt).exists())


def _is_painted_bambu_3mf(data: Bambu3MFData) -> bool:
    """Return True when a parsed Bambu/Orca .3mf carries painted slot assignments."""
    if not data.is_bambu_3mf or len(data.faces) == 0 or len(data.vertices) == 0:
        return False
    if int(data.face_slots.max()) >= len(data.rack.slots):
        return False
    return data.painted_face_count > 0 or len(np.unique(data.face_slots)) > 1


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def format_bytes(num_bytes: int) -> str:
    """Format byte count into human-readable KB/MB/GB string."""
    if num_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(num_bytes)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}" if unit in ("GB", "TB") else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _hf_model_cache_status(repo_id: str, hf_home: Path) -> dict[str, Any]:
    repo_dir_name = "models--" + repo_id.replace("/", "--")
    hub_dir = hf_home / "hub" / repo_dir_name
    snapshots_dir = hub_dir / "snapshots"
    blobs_dir = hub_dir / "blobs"

    cached = False
    snapshot_path: str | None = None
    if snapshots_dir.exists():
        for snap in snapshots_dir.iterdir():
            if snap.is_dir() and (snap / "config.json").exists():
                cached = True
                snapshot_path = str(snap)
                break

    size_bytes = _dir_size_bytes(blobs_dir) if blobs_dir.exists() else _dir_size_bytes(hub_dir)
    if size_bytes == 0 and snapshot_path:
        size_bytes = _dir_size_bytes(Path(snapshot_path))

    return {
        "repo_id": repo_id,
        "cached": cached,
        "gated": False,
        "disk_bytes": size_bytes,
        "disk_human": format_bytes(size_bytes),
        "snapshot_path": snapshot_path,
    }


def detect_slicers() -> list[dict[str, str]]:
    """Detect installed Bambu Studio, OrcaSlicer, PrusaSlicer, and vaseweld binaries."""
    found: list[dict[str, str]] = []
    seen_paths: set[str] = set()

    def _add(name: str, candidate: Path | str | None) -> None:
        if not candidate:
            return
        p = Path(candidate)
        if p.exists() and p.is_file():
            norm = str(p.resolve()).lower()
            if norm not in seen_paths:
                seen_paths.add(norm)
                found.append({"name": name, "path": str(p)})

    env_slicer = os.environ.get("AMSP_SLICER_PATH")
    if env_slicer:
        _add("Custom Slicer", env_slicer)

    candidates: list[tuple[str, list[Path]]] = [
        (
            "Bambu Studio",
            [
                Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe"),
                Path(r"D:\tmp\slicers\bambu\bambu-studio.exe"),
            ],
        ),
        (
            "OrcaSlicer",
            [
                Path(r"C:\Program Files\OrcaSlicer\orca-slicer.exe"),
                Path(r"D:\tmp\slicers\orca\orca-slicer.exe"),
            ],
        ),
        (
            "PrusaSlicer",
            [
                Path(r"C:\Program Files\Prusa3D\PrusaSlicer\prusa-slicer-console.exe"),
                Path(r"D:\tmp\slicers\PrusaSlicer-2.9.6\prusa-slicer-console.exe"),
                Path(r"D:\tmp\cwdtest\Programs\PrusaSlicer-2.9.9\prusa-slicer-console.exe"),
            ],
        ),
    ]

    for name, paths in candidates:
        exe = shutil.which(name.lower().replace(" ", "-"))
        if exe:
            _add(name, exe)
        for p in paths:
            _add(name, p)

    vaseweld_exe = shutil.which("vaseweld")
    if vaseweld_exe:
        _add("vaseweld", vaseweld_exe)
    else:
        vaseweld_repo = Path(r"D:\Repos\ideas\vaseweld\vaseweld.py")
        if vaseweld_repo.exists():
            _add("vaseweld (local script)", vaseweld_repo)

    return found


def inspect_environment() -> dict[str, Any]:
    """Gather Python, CUDA, VRAM, ModernGL, HuggingFace cache, and slicer diagnostics."""
    hf_home = ensure_hf_home()

    torch_version = "not installed"
    cuda_available = False
    gpu_name = "none"
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    bf16_supported = False
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total_gb = round(props.total_memory / (1024**3), 2)
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                vram_free_gb = round(free_b / (1024**3), 2)
            except Exception:
                vram_free_gb = 0.0
            bf16_supported = bool(torch.cuda.is_bf16_supported())
    except ImportError:
        pass

    moderngl_ok = False
    moderngl_version = "not installed"
    opengl_renderer = ""
    try:
        import moderngl

        moderngl_version = moderngl.__version__
        ctx = moderngl.create_standalone_context(require=330)
        try:
            opengl_renderer = str(ctx.info.get("GL_RENDERER", ""))
            moderngl_ok = True
        finally:
            ctx.release()
    except Exception as exc:
        opengl_renderer = f"error: {exc}"

    sam_cache = _hf_model_cache_status(DEFAULT_SAM2_MODEL_ID, hf_home)
    vlm_cache = _hf_model_cache_status(DEFAULT_VLM_MODEL_ID, hf_home)
    siglip_cache = _hf_model_cache_status(DEFAULT_SIGLIP_MODEL_ID, hf_home)
    slicers = detect_slicers()

    try:
        from amspaint.segment.vlm_painter import is_qwen_vl_available

        vlm_ready = bool(cuda_available and vlm_cache["cached"] and is_qwen_vl_available())
    except Exception:
        vlm_ready = False

    available_lifters = {
        "sam2": bool(
            torch_version != "not installed"
            and importlib.util.find_spec("transformers") is not None
        ),
        "partfield": _probe_optional_lifter("partfield", "AMSPAINT_PARTFIELD_CKPT"),
        "p3sam": _probe_optional_lifter("p3sam", "AMSPAINT_P3SAM_CKPT"),
    }

    return {
        "version": __version__,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "bf16_supported": bf16_supported,
        "moderngl_ok": moderngl_ok,
        "moderngl_version": moderngl_version,
        "opengl_renderer": opengl_renderer,
        "hf_home": str(hf_home),
        "default_hf_home_exists": DEFAULT_HF_HOME.exists(),
        "vlm_ready": vlm_ready,
        "available_lifters": available_lifters,
        "models": [sam_cache, vlm_cache, siglip_cache],
        "slicers": slicers,
    }


# ---------------------------------------------------------------------------
# Shared Headless Paint Pipeline
# ---------------------------------------------------------------------------


def _decode_ref_image(ref_b64: str | None) -> Image.Image | None:
    if not ref_b64:
        return None
    raw_str = ref_b64.strip()
    if "," in raw_str and raw_str.startswith("data:"):
        raw_str = raw_str.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(raw_str)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
    except Exception:
        return None


def rack_to_spool_targets(rack: SpoolRack) -> list[SpoolTarget]:
    """Convert a ``SpoolRack`` into ``SpoolTarget`` items for SigLIP matching."""
    from amspaint.segment.siglip_matcher import SpoolTarget

    targets: list[SpoolTarget] = []
    for slot in rack.slots:
        ref_img = _decode_ref_image(slot.reference_image_b64)
        targets.append(
            SpoolTarget(
                slot=slot.slot_index,
                name=slot.name,
                color_hex=slot.color_hex,
                prompt=slot.prompt,
                material=slot.filament_type,
                reference_image=ref_img,
            )
        )
    return targets


@dataclass(slots=True)
class _LightweightSegmentation:
    """CPU-only SegmentationResult-compatible container used by Texture Mode."""

    face_regions: np.ndarray
    num_regions: int
    regions: list[TextureRegionInfo]
    view_label_maps: list[np.ndarray] = field(default_factory=list)
    symmetry_score: float = 0.0
    symmetric_pairs: list[tuple[int, int]] = field(default_factory=list)


@dataclass(slots=True)
class _LightweightMatchResult:
    """CPU-only MatchResult-compatible container used by Texture Mode."""

    face_slots: np.ndarray
    region_slots: dict[int, int]
    region_scores: dict[int, dict[int, float]]
    region_reasons: dict[int, str]
    active_slots: list[int] = field(default_factory=list)
    region_names: dict[int, str] = field(default_factory=dict)
    object_name: str = ""
    backend_used: str = "texture"


@dataclass(slots=True)
class PaintPipelineResult:
    """Complete output of AI Clay or CPU Texture painting plus swap optimization."""

    bundle: MeshBundle
    segmentation: Any
    match_result: Any
    full_face_regions: np.ndarray
    raw_face_slots: np.ndarray
    optimization: OptimizationResult
    planner: SwapPlanner
    elapsed_s: float
    rack: SpoolRack | None = None
    mode: str = "ai"
    subdivided: bool = False
    mean_delta_e: float | None = None


def resolve_paint_mode(
    requested_mode: str,
    bundle: MeshBundle,
    rack: SpoolRack,
    *,
    has_explicit_prompts: bool | None = None,
) -> Literal["ai", "texture"]:
    """Resolve ``auto`` / ``ai`` / ``texture`` paint mode from mesh color data and spool prompts."""
    mode = requested_mode.strip().lower()
    if mode not in ("auto", "ai", "texture"):
        raise ValueError(f"Invalid mode {requested_mode!r}; expected 'auto', 'ai', or 'texture'.")
    if mode == "texture":
        if not bundle.color_source.has_color:
            raise ValueError(
                "Texture mode requires a mesh with UV textures, vertex colors, or face colors. "
                "Use --mode ai for untextured meshes."
            )
        return "texture"
    if mode == "ai":
        return "ai"
    prompts_force_ai = (
        has_explicit_prompts
        if has_explicit_prompts is not None
        else any(slot.prompt.strip() for slot in rack.slots)
    )
    if bundle.color_source.has_color and not prompts_force_ai:
        return "texture"
    return "ai"


def _build_bundle_from_trimesh(
    full_mesh: trimesh.Trimesh,
    *,
    source_path: str,
    file_format: str,
    raw_vertices: int | None = None,
    raw_faces: int | None = None,
    degenerate_faces_removed: int = 0,
    duplicate_faces_removed: int = 0,
    manifold_repaired: bool = False,
    color_source: Any | None = None,
) -> MeshBundle:
    """Build a normalized ``MeshBundle`` and ``MeshStats`` from an in-memory ``Trimesh``."""
    from amspaint.mesh.loader import MeshColorSource

    bounds = np.asarray(full_mesh.bounds, dtype=np.float64)
    bmin, bmax = bounds[0], bounds[1]
    extents = bmax - bmin
    norm_center = 0.5 * (bmin + bmax)
    norm_scale = float(max(np.max(extents) * 0.5, 1e-8))
    norm_verts = (np.asarray(full_mesh.vertices, dtype=np.float64) - norm_center[None, :]) / norm_scale
    proxy = trimesh.Trimesh(
        vertices=norm_verts,
        faces=np.asarray(full_mesh.faces, dtype=np.int64),
        process=False,
    )
    stats = MeshStats(
        source_path=source_path,
        file_format=file_format,
        raw_vertices=len(full_mesh.vertices) if raw_vertices is None else raw_vertices,
        raw_faces=len(full_mesh.faces) if raw_faces is None else raw_faces,
        cleaned_vertices=len(full_mesh.vertices),
        cleaned_faces=len(full_mesh.faces),
        proxy_vertices=len(proxy.vertices),
        proxy_faces=len(proxy.faces),
        degenerate_faces_removed=degenerate_faces_removed,
        duplicate_faces_removed=duplicate_faces_removed,
        is_decimated=False,
        is_watertight=bool(full_mesh.is_watertight),
        manifold_repaired=manifold_repaired,
        bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        extents_mm=(float(extents[0]), float(extents[1]), float(extents[2])),
        surface_area_mm2=float(full_mesh.area),
    )
    return MeshBundle(
        full_mesh=full_mesh,
        proxy_mesh=proxy,
        norm_center=norm_center,
        norm_scale=norm_scale,
        is_decimated=False,
        stats=stats,
        color_source=color_source if color_source is not None else MeshColorSource(),
    )


def _rebuild_bundle_with_mesh(bundle: MeshBundle, new_mesh: trimesh.Trimesh) -> MeshBundle:
    """Create an updated MeshBundle after adaptive edge subdivision."""
    st = bundle.stats
    return _build_bundle_from_trimesh(
        new_mesh,
        source_path=st.source_path,
        file_format=st.file_format,
        raw_vertices=st.raw_vertices,
        raw_faces=st.raw_faces,
        degenerate_faces_removed=st.degenerate_faces_removed,
        duplicate_faces_removed=st.duplicate_faces_removed,
        manifold_repaired=st.manifold_repaired,
        color_source=bundle.color_source,
    )


def execute_texture_paint_pipeline(
    bundle: MeshBundle,
    rack: SpoolRack,
    *,
    subdivide_edges: bool = True,
    auto_spools: int | None = None,
    layer_height_mm: float = 0.20,
    min_faces: int = 12,
    min_area_mm2: float = 4.0,
    slider: float = 0.5,
    flush_grams_per_swap: float = 0.45,
    progress_cb: ProgressCallback | None = None,
) -> PaintPipelineResult:
    """Run CPU-only UV-texture / vertex-color quantization -> AMS swap optimization."""
    t0 = time.perf_counter()

    tex_res = paint_textured_mesh(
        bundle,
        rack,
        config=TexturePaintConfig(
            subdivide_edges=subdivide_edges,
            auto_spools=auto_spools,
        ),
        progress_cb=lambda s, f, m: emit_progress(progress_cb, s, 0.05 + 0.85 * f, m),
    )

    out_bundle = (
        _rebuild_bundle_with_mesh(bundle, tex_res.mesh)
        if tex_res.subdivided or len(tex_res.mesh.vertices) != len(bundle.full_mesh.vertices)
        else bundle
    )

    emit_progress(progress_cb, "optimize", 0.92, "Optimizing AMS Z-layer swaps...")
    planner = SwapPlanner(
        vertices=np.asarray(out_bundle.full_mesh.vertices, dtype=np.float64),
        faces=np.asarray(out_bundle.full_mesh.faces, dtype=np.int64),
        face_slots=tex_res.face_slots,
        layer_height_mm=layer_height_mm,
        flush_grams_per_swap=flush_grams_per_swap,
    )
    opt = planner.merge_small_islands(
        min_faces=min_faces,
        min_area_mm2=min_area_mm2,
        target_swaps_slider=slider,
        face_slots=tex_res.face_slots,
    )

    seg = _LightweightSegmentation(
        face_regions=tex_res.face_regions,
        num_regions=len(tex_res.regions),
        regions=tex_res.regions,
    )
    match_res = _LightweightMatchResult(
        face_slots=tex_res.face_slots,
        region_slots=tex_res.region_slots,
        region_scores=tex_res.region_scores,
        region_reasons=tex_res.region_reasons,
        active_slots=tex_res.active_slots,
    )

    elapsed_s = time.perf_counter() - t0
    emit_progress(progress_cb, "optimize", 1.0, f"Quantized texture in {elapsed_s:.2f}s")
    return PaintPipelineResult(
        bundle=out_bundle,
        segmentation=seg,
        match_result=match_res,
        full_face_regions=tex_res.face_regions,
        raw_face_slots=tex_res.face_slots,
        optimization=opt,
        planner=planner,
        elapsed_s=elapsed_s,
        rack=tex_res.rack,
        mode="texture",
        subdivided=tex_res.subdivided,
        mean_delta_e=tex_res.mean_delta_e,
    )


def execute_paint_pipeline(
    bundle: MeshBundle,
    rack: SpoolRack,
    *,
    num_views: int = 16,
    image_size: int = 1024,
    layer_height_mm: float = 0.20,
    min_faces: int = 12,
    min_area_mm2: float = 4.0,
    slider: float = 0.15,
    flush_grams_per_swap: float = 0.45,
    matcher_backend: Literal["auto", "qwen_vl", "siglip"] = "auto",
    lifter_backend: Literal["auto", "sam2", "partfield", "p3sam"] = "auto",
    style_prompt: str = "",
    auto_symmetry: bool = True,
    existing_segmentation: SegmentationResult | None = None,
    progress_cb: ProgressCallback | None = None,
) -> PaintPipelineResult:
    """Run 3D segmentation lifting (PartField/P3-SAM/SAM 2.1) -> Qwen3-VL / SigLIP -> Swap optimization."""
    from amspaint.render.moderngl_views import RenderConfig, render_multiview
    from amspaint.segment.vlm_painter import (
        QwenVLPainter,
        VlmPaintConfig,
        is_qwen_vl_available,
    )

    t0 = time.perf_counter()

    if matcher_backend == "qwen_vl":
        if not is_qwen_vl_available(require_cached=False):
            raise RuntimeError("Qwen3-VL requires a CUDA GPU and transformers Qwen3VL support.")
        use_vlm = True
    elif matcher_backend == "siglip":
        use_vlm = False
    else:
        use_vlm = is_qwen_vl_available(require_cached=True)

    views: list[Any] = []
    if existing_segmentation is not None:
        seg = existing_segmentation
        emit_progress(progress_cb, "sam", 0.35, f"Reusing {seg.num_regions} segmented 3D parts...")
        if not use_vlm:
            views = render_multiview(
                bundle.proxy_mesh,
                config=RenderConfig(num_views=min(8, num_views), image_size=min(512, image_size)),
            )
    else:
        from amspaint.segment.sam_lifter import SamLifterConfig, create_mesh_lifter

        lifter = create_mesh_lifter(lifter_backend)
        if lifter.backend_name != "sam2" and lifter.is_available() and use_vlm:
            views = []
        else:
            # 1. Multi-view ModernGL render
            emit_progress(progress_cb, "render", 0.02, f"Rendering {num_views} Fibonacci sphere views...")
            render_cfg = RenderConfig(num_views=num_views, image_size=image_size)
            views = render_multiview(
                bundle.proxy_mesh,
                config=render_cfg,
                progress_cb=lambda _s, f, m: emit_progress(progress_cb, "render", 0.02 + 0.18 * f, m),
            )

        # 2. 3D segmentation & lifting (native 3D part-field or SAM 2.1 fallback)
        emit_progress(progress_cb, "sam", 0.20, f"Running {lifter.backend_name} 3D segmentation...")
        try:
            seg = lifter.segment_mesh(
                bundle.proxy_mesh,
                views,
                config=SamLifterConfig(auto_symmetry=auto_symmetry),
                norm_scale=bundle.norm_scale,
                progress_cb=lambda _s, f, m: emit_progress(progress_cb, "sam", 0.20 + 0.45 * f, m),
            )
        finally:
            lifter.unload()

    # 3. Region-to-spool matching (Qwen3-VL Set-of-Mark primary, SigLIP fallback)
    targets = rack_to_spool_targets(rack)
    match_start = 0.40 if existing_segmentation is not None else 0.66
    match_span = 0.89 - match_start

    if use_vlm:
        emit_progress(progress_cb, "vlm", match_start, "Painting 3D parts holistically with Qwen3-VL...")
        painter = QwenVLPainter()
        try:
            match_res = painter.paint_regions(
                bundle.proxy_mesh,
                seg,
                targets,
                config=VlmPaintConfig(
                    style_prompt=style_prompt,
                    enforce_symmetry=auto_symmetry,
                ),
                progress_cb=lambda _s, f, m: emit_progress(progress_cb, "vlm", match_start + match_span * f, m),
            )
        finally:
            painter.unload()
    else:
        from amspaint.segment.siglip_matcher import MatchConfig, SiglipRegionMatcher

        emit_progress(progress_cb, "siglip", match_start, "Matching 3D regions to AMS spools with SigLIP...")
        matcher = SiglipRegionMatcher()
        try:
            match_res = matcher.match_regions(
                bundle.proxy_mesh,
                views,
                seg,
                targets,
                config=MatchConfig(),
                progress_cb=lambda _s, f, m: emit_progress(progress_cb, "siglip", match_start + match_span * f, m),
            )
        finally:
            matcher.unload()

    # 4. Project proxy labels back to full-resolution mesh if decimated
    if bundle.is_decimated:
        emit_progress(progress_cb, "optimize", 0.91, "Projecting labels onto full-resolution mesh...")
        full_face_regions = bundle.project_labels_to_full(seg.face_regions)
        raw_face_slots = bundle.project_labels_to_full(match_res.face_slots)
    else:
        full_face_regions = seg.face_regions.copy()
        raw_face_slots = match_res.face_slots.copy()

    # 5. Swap optimization
    emit_progress(progress_cb, "optimize", 0.94, "Optimizing AMS Z-layer swaps...")
    planner = SwapPlanner(
        vertices=np.asarray(bundle.full_mesh.vertices, dtype=np.float64),
        faces=np.asarray(bundle.full_mesh.faces, dtype=np.int64),
        face_slots=raw_face_slots,
        layer_height_mm=layer_height_mm,
        flush_grams_per_swap=flush_grams_per_swap,
    )
    opt = planner.merge_small_islands(
        min_faces=min_faces,
        min_area_mm2=min_area_mm2,
        target_swaps_slider=slider,
        face_slots=raw_face_slots,
    )

    elapsed_s = time.perf_counter() - t0
    emit_progress(progress_cb, "optimize", 1.0, f"Painted in {elapsed_s:.2f}s")
    return PaintPipelineResult(
        bundle=bundle,
        segmentation=seg,
        match_result=match_res,
        full_face_regions=full_face_regions,
        raw_face_slots=raw_face_slots,
        optimization=opt,
        planner=planner,
        elapsed_s=elapsed_s,
    )


def render_preview_png(
    mesh: trimesh.Trimesh,
    face_slots: np.ndarray,
    rack: SpoolRack,
    out_png: Path,
    image_size: int = 768,
) -> Path:
    """Render a 3/4 shaded preview PNG of the painted mesh using ModernGL."""
    from amspaint.render.moderngl_views import ModernGLRenderer, RenderConfig

    palette = np.array([slot.rgb_f32 for slot in rack.slots], dtype=np.float32)
    clamped = np.clip(face_slots, 0, len(palette) - 1)
    face_colors = palette[clamped]

    norm_mesh = mesh.copy()
    verts = np.asarray(norm_mesh.vertices, dtype=np.float64)
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    scale = max(float(np.max(verts.max(axis=0) - verts.min(axis=0))) * 0.5, 1e-8)
    norm_mesh.vertices = (verts - center[None, :]) / scale

    cfg = RenderConfig(num_views=4, image_size=image_size, background_rgb=(16, 22, 35))
    with ModernGLRenderer(image_size=image_size) as renderer:
        views = renderer.render_mesh_views(norm_mesh, config=cfg, face_colors=face_colors)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(views[1].shaded_image).save(out_png)
    return out_png


# ---------------------------------------------------------------------------
# Studio Session & Job State
# ---------------------------------------------------------------------------


def _build_swap_summary(
    before_stats: SwapStats,
    after_stats: SwapStats,
    merged_island_count: int = 0,
    elapsed_ms: float = 0.0,
) -> dict[str, Any]:
    before = before_stats.total_swaps
    after = after_stats.total_swaps
    saved = max(0, before - after)
    pct = (100.0 * saved / before) if before > 0 else 0.0
    grams_saved = max(0.0, before_stats.estimated_purge_grams - after_stats.estimated_purge_grams)
    time_saved = max(0.0, before_stats.estimated_extra_time_s - after_stats.estimated_extra_time_s)
    return {
        "before_swaps": before,
        "after_swaps": after,
        "swaps_saved": saved,
        "pct_saved": round(pct, 2),
        "purge_grams_saved": round(grams_saved, 3),
        "extra_time_saved_s": round(time_saved, 1),
        "merged_island_count": merged_island_count,
        "elapsed_ms": round(elapsed_ms, 2),
        "before_stats": before_stats.to_dict(),
        "after_stats": after_stats.to_dict(),
    }


@dataclass(slots=True)
class StudioSession:
    """In-memory interactive workbench session for one loaded 3D model."""

    session_id: str
    mesh_name: str
    bundle: MeshBundle
    rack: SpoolRack
    planner: SwapPlanner
    face_slots: np.ndarray
    raw_face_slots: np.ndarray
    face_regions: np.ndarray
    source_bundle: MeshBundle | None = None
    paint_mode: str = "ai"
    has_painted: bool = False
    layer_height_mm: float = 0.20
    min_faces: int = 12
    min_area_mm2: float = 4.0
    slider: float = 0.15
    flush_grams_per_swap: float = 0.45
    flush_multiplier: float = 1.0
    flush_metric: FlushMetric = "ciede2000"
    flush_matrix_override: np.ndarray | None = None
    regions: list[dict[str, Any]] = field(default_factory=list)
    region_scores: dict[int, dict[int, float]] = field(default_factory=dict)
    region_slots: dict[int, int] = field(default_factory=dict)
    manual_face_overrides: dict[int, int] = field(default_factory=dict)
    cached_segmentation: SegmentationResult | None = None
    cached_seg_symmetry: bool = True
    object_name: str = ""
    painter_backend: str = ""
    symmetry_score: float = 0.0
    symmetric_pairs: list[tuple[int, int]] = field(default_factory=list)
    before_stats: SwapStats | None = None
    after_stats: SwapStats | None = None
    merged_island_count: int = 0
    last_opt_ms: float = 0.0
    _face_adj: list[list[tuple[int, float]]] | None = None
    _face_centroids_z: np.ndarray | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def get_face_adjacency(self) -> tuple[list[list[tuple[int, float]]], np.ndarray]:
        """Lazily build per-face ``(neighbor, dihedral_rad)`` graph and face Z centroids."""
        if self._face_adj is None or self._face_centroids_z is None:
            mesh = self.bundle.full_mesh
            n_faces = len(mesh.faces)
            adj: list[list[tuple[int, float]]] = [[] for _ in range(n_faces)]
            pairs = np.asarray(mesh.face_adjacency, dtype=np.int64)
            angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
            for (u, v), ang in zip(pairs.tolist(), angles.tolist()):
                adj[u].append((v, ang))
                adj[v].append((u, ang))
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            self._face_adj = adj
            self._face_centroids_z = verts[faces, 2].mean(axis=1)
        return self._face_adj, self._face_centroids_z

    def spool_usage(self) -> list[dict[str, Any]]:
        """Compute per-bay triangle count, area percentage, and footprint."""
        n_slots = len(self.rack.slots)
        n_faces = max(1, len(self.face_slots))
        if len(self.face_slots) > 0:
            clamped = np.clip(self.face_slots, 0, n_slots - 1)
            counts = np.bincount(clamped, minlength=n_slots)
            areas = np.bincount(clamped, weights=self.planner.tri_area, minlength=n_slots)
        else:
            counts = np.zeros(n_slots, dtype=np.int64)
            areas = np.zeros(n_slots, dtype=np.float64)
        rows: list[dict[str, Any]] = []
        for idx, slot in enumerate(self.rack.slots):
            fc = int(counts[idx])
            rows.append(
                {
                    "slot_index": slot.slot_index,
                    "ams_label": slot.ams_label,
                    "name": slot.name,
                    "color_hex": slot.color_hex,
                    "face_count": fc,
                    "face_pct": round(100.0 * fc / n_faces, 1),
                    "area_mm2": round(float(areas[idx]), 2),
                }
            )
        return rows

    def flush_config(self) -> FlushVolumeConfig:
        """Return active asymmetric CIELAB flush configuration."""
        return FlushVolumeConfig(
            metric=self.flush_metric,
            global_multiplier=self.flush_multiplier,
        )

    def resolve_flush_matrix(self) -> tuple[np.ndarray, np.ndarray, FlushVolumeConfig, bool]:
        """Return ``(matrix_mm3, vector_mm3, config, is_override)`` for the current rack."""
        cfg = self.flush_config()
        n_slots = len(self.rack.slots)
        if (
            self.flush_matrix_override is not None
            and self.flush_matrix_override.shape == (n_slots, n_slots)
        ):
            mat = self.flush_matrix_override.copy()
            vec = _flush_vector_from_matrix(mat, default_vector_mm3=cfg.default_vector_mm3)
            return mat, vec, cfg, True
        res = compute_rack_flush_volumes(self.rack, config=cfg)
        return res.matrix_mm3, res.vector_mm3, cfg, False

    def _plan_active_swaps(
        self,
        mat: np.ndarray,
        cfg: FlushVolumeConfig,
    ) -> LayerSwapPlan:
        n_slots = len(self.rack.slots)
        plan_slots = (
            np.clip(self.face_slots, 0, n_slots - 1)
            if len(self.face_slots) > 0 and n_slots > 0
            else self.face_slots
        )
        return self.planner.plan_swap_order(
            flush_matrix_mm3=mat,
            face_slots=plan_slots,
            flush_config=cfg,
        )

    def swap_summary(self) -> dict[str, Any]:
        after = self.after_stats or self.planner.analyze(self.face_slots)
        before = self.before_stats or self.planner.analyze(self.raw_face_slots)
        summary = _build_swap_summary(
            before, after, self.merged_island_count, self.last_opt_ms
        )
        mat, vec, cfg, is_override = self.resolve_flush_matrix()
        plan = self._plan_active_swaps(mat, cfg)
        summary["spool_usage"] = self.spool_usage()
        summary["asymmetric_purge_mm3"] = round(plan.total_flush_mm3, 2)
        summary["asymmetric_purge_grams"] = round(plan.total_flush_grams, 3)
        summary["flush_multiplier"] = round(self.flush_multiplier, 3)
        summary["flush_metric"] = self.flush_metric
        summary["flush_matrix"] = np.round(mat, 1).tolist()
        summary["flush_vector"] = np.round(vec, 1).tolist()
        summary["flush_is_override"] = is_override
        summary["swap_plan"] = plan.to_dict()
        return summary

    def to_state_dict(self) -> dict[str, Any]:
        st = self.bundle.stats
        src_bundle = self.source_bundle or self.bundle
        has_tex = bool(src_bundle.color_source.has_color)
        color_kind = src_bundle.color_source.kind
        swap_summary = self.swap_summary()
        return {
            "session_id": self.session_id,
            "mesh_name": self.mesh_name,
            "has_painted": self.has_painted,
            "has_texture": has_tex,
            "color_source_kind": color_kind,
            "paint_mode": self.paint_mode,
            "rack": self.rack.to_dict(),
            "mesh_stats": {
                "source_path": st.source_path,
                "file_format": st.file_format,
                "raw_faces": st.raw_faces,
                "cleaned_faces": st.cleaned_faces,
                "proxy_faces": st.proxy_faces,
                "is_decimated": st.is_decimated,
                "is_watertight": st.is_watertight,
                "has_texture": has_tex,
                "color_source_kind": color_kind,
                "extents_mm": list(st.extents_mm),
                "surface_area_mm2": round(st.surface_area_mm2, 2),
            },
            "optimize_params": {
                "layer_height_mm": self.layer_height_mm,
                "min_faces": self.min_faces,
                "min_area_mm2": self.min_area_mm2,
                "slider": self.slider,
                "flush_grams_per_swap": self.flush_grams_per_swap,
                "flush_multiplier": self.flush_multiplier,
                "flush_metric": self.flush_metric,
                "flush_is_override": bool(swap_summary["flush_is_override"]),
            },
            "swap_summary": swap_summary,
            "regions": self.regions,
            "object_name": self.object_name,
            "painter_backend": self.painter_backend,
            "symmetry_score": self.symmetry_score,
            "symmetric_pairs": [list(pair) for pair in self.symmetric_pairs],
            "can_recolorize": (
                self.cached_segmentation is not None and self.paint_mode == "ai"
            ),
        }


@dataclass(slots=True)
class PaintJob:
    """Background GPU Auto-Paint job with SSE event history."""

    job_id: str
    session_id: str
    status: str = "queued"  # queued | running | done | error
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    elapsed_s: float = 0.0
    error: str | None = None
    mode: str = ""
    geometry_changed: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: list[queue.Queue[dict[str, Any]]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _LRUStore:
    def __init__(self, max_items: int) -> None:
        self._items: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._max_items = max_items

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def get(self, key: str) -> Any:
        with self._lock:
            item = self._items.get(key)
            if item is not None:
                self._items.move_to_end(key)
            return item


def _publish_job_event(job: PaintJob, payload: dict[str, Any]) -> None:
    with job.lock:
        job.status = str(payload.get("status", job.status))
        job.stage = str(payload.get("stage", job.stage))
        job.progress = float(payload.get("progress", job.progress))
        job.message = str(payload.get("message", job.message))
        if "elapsed_s" in payload:
            job.elapsed_s = float(payload["elapsed_s"])
        if "error" in payload:
            job.error = payload["error"]
        if "mode" in payload:
            job.mode = str(payload["mode"])
        if "geometry_changed" in payload:
            job.geometry_changed = bool(payload["geometry_changed"])
        job.events.append(payload)
        for sub in list(job.subscribers):
            try:
                sub.put_nowait(payload)
            except queue.Full:
                pass


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------


class PaintRequest(BaseModel):
    rack: dict[str, Any] | None = None
    mode: Literal["auto", "ai", "texture"] = "auto"
    subdivide_edges: bool = True
    auto_spools: int | None = Field(None, ge=1, le=16)
    num_views: int = Field(16, ge=4, le=32)
    layer_height_mm: float = Field(0.20, gt=0.02, le=1.0)
    min_faces: int = Field(12, ge=0, le=5000)
    min_area_mm2: float = Field(4.0, ge=0.0, le=5000.0)
    slider: float = Field(0.15, ge=0.0, le=1.0)
    flush_grams_per_swap: float = Field(0.45, ge=0.0, le=10.0)
    flush_multiplier: float = Field(1.0, ge=0.0, le=5.0)
    flush_metric: FlushMetric = "ciede2000"
    matcher_backend: Literal["auto", "qwen_vl", "siglip"] = "auto"
    lifter_backend: LifterChoice = "auto"
    style_prompt: str = Field("", max_length=500)
    auto_symmetry: bool = True
    recolorize_only: bool = False


class AutoSpoolsRequest(BaseModel):
    num_spools: int = Field(4, ge=1, le=16)
    filament_type: str | None = "PLA"


class OptimizeRequest(BaseModel):
    slider: float = Field(0.15, ge=0.0, le=1.0)
    min_faces: int = Field(12, ge=0, le=5000)
    min_area_mm2: float = Field(4.0, ge=0.0, le=5000.0)
    layer_height_mm: float = Field(0.20, gt=0.02, le=1.0)
    flush_grams_per_swap: float = Field(0.45, ge=0.0, le=10.0)
    flush_multiplier: float | None = Field(None, ge=0.0, le=5.0)
    flush_metric: FlushMetric | None = None
    reset_overrides: bool = False


class FlushMatrixRequest(BaseModel):
    multiplier: float | None = Field(None, ge=0.0, le=5.0)
    metric: FlushMetric | None = None
    matrix: Any | None = None
    reset_override: bool = False


class OverrideRequest(BaseModel):
    region_id: int | None = None
    face_indices: list[int] | None = None
    slot: int = Field(..., ge=0, le=15)
    mirror_symmetry: bool = False


class SmartFillRequest(BaseModel):
    face_index: int = Field(..., ge=0)
    slot: int = Field(..., ge=0, le=15)
    crease_angle_deg: float = Field(30.0, ge=1.0, le=180.0)
    same_color_only: bool = False


class HeightRangeRequest(BaseModel):
    z_min_mm: float
    z_max_mm: float
    slot: int = Field(..., ge=0, le=15)


class ReplaceSlotRequest(BaseModel):
    from_slot: int = Field(..., ge=0, le=15)
    to_slot: int = Field(..., ge=0, le=15)


SAMPLE_PRESETS: dict[str, dict[str, Any]] = {
    "3dbenchy.stl": {
        "order": 0,
        "label": "3DBenchy",
        "description": "Creative Tools 3D printer torture boat (60 x 31 x 48 mm)",
        "license": "CC0 1.0",
        "spools": [
            ("bambu_pla_basic_red", "lower boat hull, curved ship bow, keel"),
            ("bambu_pla_basic_jade_white", "cabin walls, wheelhouse, arch doorway"),
            ("bambu_pla_matte_charcoal", "cabin roof, round smokestack chimney"),
            ("bambu_pla_basic_yellow", "small stern crate, hawsehole ring"),
        ],
    },
    "spot_cow.stl": {
        "order": 1,
        "label": "Spot the Cow",
        "description": "Keenan Crane watertight smooth cow (75 mm)",
        "license": "CC0 1.0",
        "spools": [
            ("bambu_pla_basic_jade_white", "cow torso, wide body, round back"),
            ("bambu_pla_matte_charcoal", "four short legs, hooves, little tail"),
            ("bambu_pla_matte_sakura_pink", "cow head, rounded snout muzzle, nose"),
            ("bambu_pla_matte_desert_tan", "small horns, pointed ears"),
        ],
    },
    "bob_duck.stl": {
        "order": 2,
        "label": "Bob the Duck",
        "description": "Keenan Crane watertight swim-ring duck (70 mm)",
        "license": "CC0 1.0",
        "spools": [
            ("bambu_pla_basic_yellow", "torus swim ring, round float tube, main body"),
            ("bambu_pla_basic_orange", "duck head, flat wide beak bill"),
            ("bambu_pla_matte_charcoal", "pointed tail tip, rear hump"),
            ("bambu_pla_basic_jade_white", "chest contour, neck base"),
        ],
    },
    "blub_goldfish.stl": {
        "order": 3,
        "label": "Blub the Goldfish",
        "description": "Keenan Crane watertight cartoon goldfish (75 mm)",
        "license": "CC0 1.0",
        "spools": [
            ("bambu_pla_basic_orange", "plump fish body, round head"),
            ("bambu_pla_basic_jade_white", "forked tail fin, caudal fin"),
            ("bambu_pla_basic_yellow", "tall dorsal fin, pectoral side fins"),
            ("bambu_pla_matte_charcoal", "fish eye, mouth crease"),
        ],
    },
}


def _build_sample_rack(filename: str) -> SpoolRack:
    preset = SAMPLE_PRESETS.get(filename)
    if not preset:
        return default_rack(4)
    slots = [
        SpoolSlot.from_preset(idx, preset_id, prompt=prompt)
        for idx, (preset_id, prompt) in enumerate(preset["spools"])
    ]
    return SpoolRack(name=f"{preset['label']} AMS", slots=slots)


def _apply_manual_face_slots(
    session: StudioSession,
    face_indices: np.ndarray | list[int],
    slot: int,
    *,
    region_id: int | None = None,
) -> np.ndarray:
    """Shared manual painting path updating face_slots, overrides, and swap stats."""
    n_faces = len(session.face_slots)
    if not 0 <= slot < len(session.rack.slots):
        raise HTTPException(
            status_code=400,
            detail=f"Slot {slot} out of range for {len(session.rack.slots)}-spool rack.",
        )

    arr = np.asarray(face_indices, dtype=np.int64)
    arr = arr[(arr >= 0) & (arr < n_faces)]
    if arr.size == 0:
        return arr

    session.face_slots[arr] = slot
    for f_idx in arr.tolist():
        session.manual_face_overrides[f_idx] = slot

    if region_id is not None:
        session.region_slots[region_id] = slot
        for r in session.regions:
            if r["region_id"] == region_id:
                r["assigned_slot"] = slot
                r["reason"] = "manual override"

    session.has_painted = True
    session.after_stats = session.planner.analyze(session.face_slots)
    return arr


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def _find_examples_dir() -> Path:
    repo_examples = Path(__file__).resolve().parents[2] / "examples"
    if repo_examples.exists():
        return repo_examples
    cwd_examples = Path.cwd() / "examples"
    return cwd_examples


def _racks_store_path() -> Path:
    env_path = os.environ.get("AMSP_RACKS_PATH")
    if env_path:
        return Path(env_path)
    return Path.home() / ".amspaint" / "racks.json"


def _apply_flush_params(
    session: StudioSession,
    *,
    multiplier: float | None = None,
    metric: FlushMetric | None = None,
    matrix: Any | None = None,
    reset_override: bool = False,
) -> None:
    if reset_override:
        session.flush_matrix_override = None
    if multiplier is not None:
        new_mult = float(multiplier)
        if matrix is None and abs(new_mult - session.flush_multiplier) > 1e-9:
            session.flush_matrix_override = None
        session.flush_multiplier = new_mult
    if metric is not None:
        if matrix is None and metric != session.flush_metric:
            session.flush_matrix_override = None
        session.flush_metric = metric
    if matrix is not None:
        validated = validate_flush_matrix_for_slots(matrix, len(session.rack.slots))
        session.flush_matrix_override = validated
    session.planner.flush_matrix_mm3 = session.flush_matrix_override


def _build_flush_matrix_response(
    session: StudioSession,
    *,
    include_swap_summary: bool = False,
) -> dict[str, Any]:
    summary = session.swap_summary()
    payload: dict[str, Any] = {
        "flush_multiplier": summary["flush_multiplier"],
        "flush_metric": summary["flush_metric"],
        "is_override": summary["flush_is_override"],
        "colors_hex": [s.color_hex for s in session.rack.slots],
        "ams_labels": [s.ams_label for s in session.rack.slots],
        "matrix_mm3": summary["flush_matrix"],
        "vector_mm3": summary["flush_vector"],
        "asymmetric_purge_mm3": summary["asymmetric_purge_mm3"],
        "asymmetric_purge_grams": summary["asymmetric_purge_grams"],
        "swap_plan": summary["swap_plan"],
    }
    if include_swap_summary:
        payload["swap_summary"] = summary
    return payload


def _create_session_from_bundle(
    *,
    sessions: _LRUStore,
    bundle: MeshBundle,
    mesh_name: str,
    rack: SpoolRack,
    face_slots: np.ndarray | None = None,
    raw_face_slots: np.ndarray | None = None,
    has_painted: bool = False,
    flush_matrix_override: np.ndarray | None = None,
) -> StudioSession:
    n_faces = len(bundle.full_mesh.faces)
    init_slots = (
        np.asarray(face_slots, dtype=np.int32).copy()
        if face_slots is not None
        else np.zeros(n_faces, dtype=np.int32)
    )
    init_raw = (
        np.asarray(raw_face_slots, dtype=np.int32).copy()
        if raw_face_slots is not None
        else init_slots.copy()
    )
    planner = SwapPlanner(
        vertices=np.asarray(bundle.full_mesh.vertices, dtype=np.float64),
        faces=np.asarray(bundle.full_mesh.faces, dtype=np.int64),
        face_slots=init_slots,
        flush_matrix_mm3=flush_matrix_override,
    )
    before = planner.analyze(init_raw)
    after = planner.analyze(init_slots)

    session = StudioSession(
        session_id=uuid.uuid4().hex[:12],
        mesh_name=mesh_name,
        bundle=bundle,
        rack=rack,
        planner=planner,
        face_slots=init_slots,
        raw_face_slots=init_raw,
        face_regions=np.full(n_faces, -1, dtype=np.int32),
        source_bundle=bundle,
        paint_mode="texture" if bundle.color_source.has_color else "ai",
        has_painted=has_painted,
        flush_matrix_override=(
            flush_matrix_override.copy() if flush_matrix_override is not None else None
        ),
        before_stats=before,
        after_stats=after,
    )
    sessions.put(session.session_id, session)
    return session


def create_app(
    *,
    examples_dir: Path | None = None,
    racks_path: Path | None = None,
) -> FastAPI:
    """Create and configure the AMSPaint FastAPI studio application."""
    app = FastAPI(title="AMSPaint Studio", version=__version__)
    sessions = _LRUStore(MAX_SESSIONS)
    jobs = _LRUStore(MAX_JOBS)
    resolved_examples = examples_dir or _find_examples_dir()
    resolved_racks = racks_path or _racks_store_path()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Studio UI assets not found.")
        return FileResponse(index_file)

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return inspect_environment()

    @app.get("/api/presets")
    def api_presets(slots: int = Query(4, ge=1, le=16)) -> dict[str, Any]:
        by_series = {
            series: [p.to_dict() for p in items]
            for series, items in presets_by_series().items()
        }
        return {
            "presets": [p.to_dict() for p in FILAMENT_PRESETS],
            "by_series": by_series,
            "default_rack": default_rack(slots).to_dict(),
        }

    @app.get("/api/samples")
    def api_samples() -> dict[str, Any]:
        samples: list[dict[str, Any]] = []
        if resolved_examples.exists():
            paths = [
                p
                for p in resolved_examples.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".stl", ".obj", ".3mf", ".ply", ".glb", ".gltf"}
            ]
            paths.sort(
                key=lambda p: (
                    SAMPLE_PRESETS.get(p.name, {}).get("order", 99),
                    p.name.lower(),
                )
            )
            for p in paths:
                meta = SAMPLE_PRESETS.get(p.name)
                label = meta["label"] if meta else p.stem.replace("_", " ").title()
                samples.append(
                    {
                        "name": p.name,
                        "label": label,
                        "description": meta["description"] if meta else "",
                        "license": meta["license"] if meta else "Custom",
                        "size_bytes": p.stat().st_size,
                        "recommended_rack": _build_sample_rack(p.name).to_dict(),
                    }
                )
        return {"samples": samples}

    @app.post("/api/mesh/upload")
    async def api_mesh_upload(
        file: UploadFile = File(...),
        rack_json: str | None = Form(None),
    ) -> dict[str, Any]:
        filename = file.filename or "upload.stl"
        suffix = Path(filename).suffix.lower() or ".stl"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        rack = default_rack(4)
        if rack_json:
            try:
                rack = SpoolRack.from_dict(json.loads(rack_json))
            except Exception:
                pass

        with tempfile.TemporaryDirectory(prefix="amspaint_up_") as tmp:
            tmp_path = Path(tmp) / f"mesh{suffix}"
            tmp_path.write_bytes(data)

            if suffix == ".3mf":
                painted_data: Bambu3MFData | None = None
                try:
                    candidate = read_bambu_3mf(tmp_path, strict=False)
                    if _is_painted_bambu_3mf(candidate):
                        painted_data = candidate
                except Exception:
                    painted_data = None
                if painted_data is not None:
                    full_mesh = trimesh.Trimesh(
                        vertices=np.asarray(painted_data.vertices, dtype=np.float64),
                        faces=np.asarray(painted_data.faces, dtype=np.int64),
                        process=False,
                    )
                    bundle = _build_bundle_from_trimesh(
                        full_mesh,
                        source_path=filename,
                        file_format="3mf",
                    )
                    imported_matrix: np.ndarray | None = None
                    if painted_data.flush_volumes_matrix is not None:
                        try:
                            imported_matrix = validate_flush_matrix_for_slots(
                                painted_data.flush_volumes_matrix,
                                len(painted_data.rack.slots),
                            )
                        except ValueError:
                            imported_matrix = None
                    session = _create_session_from_bundle(
                        sessions=sessions,
                        bundle=bundle,
                        mesh_name=filename,
                        rack=painted_data.rack,
                        face_slots=painted_data.face_slots,
                        raw_face_slots=painted_data.face_slots.copy(),
                        has_painted=True,
                        flush_matrix_override=imported_matrix,
                    )
                    return session.to_state_dict()

            try:
                bundle = load_and_prepare_mesh(tmp_path)
            except MeshLoadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        session = _create_session_from_bundle(
            sessions=sessions,
            bundle=bundle,
            mesh_name=filename,
            rack=rack,
        )
        return session.to_state_dict()

    @app.post("/api/mesh/sample/{sample_name}")
    def api_load_sample(
        sample_name: str,
        rack_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_name = Path(sample_name).name
        sample_path = resolved_examples / safe_name
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample not found: {safe_name}")
        rack = _build_sample_rack(safe_name)
        if rack_body and rack_body.get("slots"):
            try:
                rack = SpoolRack.from_dict(rack_body)
            except Exception:
                pass
        try:
            bundle = load_and_prepare_mesh(sample_path)
        except MeshLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        session = _create_session_from_bundle(
            sessions=sessions,
            bundle=bundle,
            mesh_name=safe_name,
            rack=rack,
        )
        return session.to_state_dict()

    def _require_session(session_id: str) -> StudioSession:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        return session

    @app.get("/api/session/{session_id}/state")
    def api_session_state(session_id: str) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            return session.to_state_dict()

    @app.get("/api/session/{session_id}/geometry")
    def api_session_geometry(session_id: str) -> Response:
        session = _require_session(session_id)
        with session.lock:
            verts = np.ascontiguousarray(session.bundle.full_mesh.vertices, dtype=np.float32)
            faces = np.ascontiguousarray(session.bundle.full_mesh.faces, dtype=np.uint32)
            slots = np.ascontiguousarray(session.face_slots, dtype=np.int32)
            regions = np.ascontiguousarray(session.face_regions, dtype=np.int32)
            header = np.array([len(verts), len(faces), 0, 0], dtype=np.int32)
            payload = (
                header.tobytes()
                + verts.tobytes()
                + faces.tobytes()
                + slots.tobytes()
                + regions.tobytes()
            )
        return Response(content=payload, media_type="application/octet-stream")

    @app.get("/api/session/{session_id}/face_slots")
    def api_session_face_slots(session_id: str) -> Response:
        session = _require_session(session_id)
        with session.lock:
            slots = np.ascontiguousarray(session.face_slots, dtype=np.int32)
            regions = np.ascontiguousarray(session.face_regions, dtype=np.int32)
            header = np.array([len(slots), 0], dtype=np.int32)
            payload = header.tobytes() + slots.tobytes() + regions.tobytes()
        return Response(content=payload, media_type="application/octet-stream")

    @app.post("/api/session/{session_id}/rack")
    def api_update_rack(session_id: str, rack_body: dict[str, Any]) -> dict[str, Any]:
        session = _require_session(session_id)
        try:
            rack = SpoolRack.from_dict(rack_body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid rack: {exc}") from exc
        with session.lock:
            session.rack = rack
            session.flush_matrix_override = None
            session.planner.flush_matrix_mm3 = None
            return {"rack": rack.to_dict()}

    @app.post("/api/session/{session_id}/auto_spools")
    def api_auto_spools(session_id: str, req: AutoSpoolsRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            src_bundle = session.source_bundle or session.bundle
            if not src_bundle.color_source.has_color:
                raise HTTPException(
                    status_code=400,
                    detail="Active mesh has no UV texture, vertex colors, or face colors for Auto-Pick Spools.",
                )
            try:
                picked = auto_pick_spools_for_bundle(
                    src_bundle,
                    num_spools=req.num_spools,
                    filament_type=req.filament_type,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            session.rack = picked
            session.flush_matrix_override = None
            session.planner.flush_matrix_mm3 = None
            return {
                "rack": picked.to_dict(),
                "color_source_kind": src_bundle.color_source.kind,
            }

    @app.post("/api/session/{session_id}/paint")
    def api_start_paint(session_id: str, req: PaintRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            prev_rack_sig = [
                (s.color_hex, s.filament_type, s.flush_multiplier)
                for s in session.rack.slots
            ]
            if req.rack:
                try:
                    session.rack = SpoolRack.from_dict(req.rack)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid rack: {exc}") from exc
                new_rack_sig = [
                    (s.color_hex, s.filament_type, s.flush_multiplier)
                    for s in session.rack.slots
                ]
                if new_rack_sig != prev_rack_sig:
                    session.flush_matrix_override = None
                    session.planner.flush_matrix_mm3 = None
            rack_snapshot = session.rack
            src_bundle = session.source_bundle or session.bundle
            has_cached_seg = (
                session.cached_segmentation is not None
                and len(session.cached_segmentation.face_regions) == len(src_bundle.proxy_mesh.faces)
            )

        try:
            resolved_mode = resolve_paint_mode(
                req.mode,
                src_bundle,
                rack_snapshot,
                has_explicit_prompts=(
                    True if (req.recolorize_only and req.mode == "auto" and has_cached_seg) else None
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.auto_spools is not None and resolved_mode != "texture":
            raise HTTPException(
                status_code=400,
                detail="auto_spools requires texture mode on a textured or vertex-colored mesh.",
            )
        if req.recolorize_only and resolved_mode != "ai":
            raise HTTPException(
                status_code=400,
                detail="recolorize_only requires AI mode.",
            )

        job = PaintJob(job_id=uuid.uuid4().hex[:12], session_id=session_id, mode=resolved_mode)
        jobs.put(job.job_id, job)

        def _worker() -> None:
            init_stage = "texture" if resolved_mode == "texture" else "render"
            init_msg = (
                "Starting CPU texture quantizer..."
                if resolved_mode == "texture"
                else "Starting GPU auto-paint pipeline..."
            )
            _publish_job_event(
                job,
                {
                    "status": "running",
                    "stage": init_stage,
                    "progress": 0.02,
                    "message": init_msg,
                    "mode": resolved_mode,
                },
            )
            try:
                with session.lock:
                    prev_faces = len(session.bundle.full_mesh.faces)
                    existing_seg: SegmentationResult | None = None
                    if (
                        resolved_mode == "ai"
                        and req.recolorize_only
                        and session.cached_segmentation is not None
                        and session.cached_seg_symmetry == req.auto_symmetry
                        and len(session.cached_segmentation.face_regions)
                        == len(src_bundle.proxy_mesh.faces)
                    ):
                        existing_seg = session.cached_segmentation
                if resolved_mode == "texture":
                    res = execute_texture_paint_pipeline(
                        src_bundle,
                        rack_snapshot,
                        subdivide_edges=req.subdivide_edges,
                        auto_spools=req.auto_spools,
                        layer_height_mm=req.layer_height_mm,
                        min_faces=req.min_faces,
                        min_area_mm2=req.min_area_mm2,
                        slider=req.slider,
                        flush_grams_per_swap=req.flush_grams_per_swap,
                        progress_cb=lambda st, fr, msg: _publish_job_event(
                            job,
                            {
                                "status": "running",
                                "stage": st,
                                "progress": round(fr, 4),
                                "message": msg,
                                "mode": resolved_mode,
                            },
                        ),
                    )
                else:
                    res = execute_paint_pipeline(
                        src_bundle,
                        rack_snapshot,
                        num_views=req.num_views,
                        layer_height_mm=req.layer_height_mm,
                        min_faces=req.min_faces,
                        min_area_mm2=req.min_area_mm2,
                        slider=req.slider,
                        flush_grams_per_swap=req.flush_grams_per_swap,
                        matcher_backend=req.matcher_backend,
                        lifter_backend=req.lifter_backend,
                        style_prompt=req.style_prompt.strip(),
                        auto_symmetry=req.auto_symmetry,
                        existing_segmentation=existing_seg,
                        progress_cb=lambda st, fr, msg: _publish_job_event(
                            job,
                            {
                                "status": "running",
                                "stage": st,
                                "progress": round(fr, 4),
                                "message": msg,
                                "mode": resolved_mode,
                            },
                        ),
                    )
                with session.lock:
                    geometry_changed = len(res.bundle.full_mesh.faces) != prev_faces or (
                        res.bundle is not session.bundle
                    )
                    session.bundle = res.bundle
                    if geometry_changed:
                        session._face_adj = None
                        session._face_centroids_z = None
                    if res.rack is not None:
                        session.rack = res.rack
                        session.flush_matrix_override = None
                    session.paint_mode = resolved_mode
                    session.planner = res.planner
                    session.cached_segmentation = res.segmentation if resolved_mode == "ai" else None
                    session.cached_seg_symmetry = req.auto_symmetry
                    session.face_regions = res.full_face_regions
                    session.raw_face_slots = res.raw_face_slots
                    session.face_slots = res.optimization.updated_face_slots.copy()
                    session.has_painted = True
                    session.layer_height_mm = req.layer_height_mm
                    session.min_faces = req.min_faces
                    session.min_area_mm2 = req.min_area_mm2
                    session.slider = req.slider
                    session.flush_grams_per_swap = req.flush_grams_per_swap
                    _apply_flush_params(
                        session,
                        multiplier=req.flush_multiplier,
                        metric=req.flush_metric,
                    )
                    session.object_name = res.match_result.object_name
                    session.painter_backend = res.match_result.backend_used
                    session.symmetry_score = res.segmentation.symmetry_score
                    session.symmetric_pairs = list(res.segmentation.symmetric_pairs)
                    session.manual_face_overrides.clear()
                    session.before_stats = res.optimization.before_stats
                    session.after_stats = res.optimization.after_stats
                    session.merged_island_count = res.optimization.merged_island_count
                    session.last_opt_ms = res.optimization.elapsed_ms
                    session.region_scores = {
                        int(rid): {int(k): round(float(v), 4) for k, v in sc.items()}
                        for rid, sc in res.match_result.region_scores.items()
                    }
                    session.region_slots = {
                        int(rid): int(s) for rid, s in res.match_result.region_slots.items()
                    }
                    sym_partner: dict[int, int] = {}
                    for a, b in res.segmentation.symmetric_pairs:
                        sym_partner[a] = b
                        sym_partner[b] = a
                    total_reg_area = max(
                        sum(r.area_mm2 for r in res.segmentation.regions),
                        1e-8,
                    )
                    session.regions = [
                        {
                            "region_id": r.region_id,
                            "part_name": res.match_result.region_names.get(
                                r.region_id, f"Region #{r.region_id}"
                            ),
                            "face_count": r.face_count,
                            "area_mm2": round(r.area_mm2, 2),
                            "area_pct": round(100.0 * r.area_mm2 / total_reg_area, 1),
                            "assigned_slot": session.region_slots.get(r.region_id, 0),
                            "reason": res.match_result.region_reasons.get(r.region_id, ""),
                            "symmetric_pair": sym_partner.get(r.region_id),
                        }
                        for r in res.segmentation.regions[:256]
                    ]

                done_msg = (
                    f"Texture quantized in {res.elapsed_s:.2f}s"
                    if resolved_mode == "texture"
                    else f"Auto-paint complete in {res.elapsed_s:.2f}s"
                )
                _publish_job_event(
                    job,
                    {
                        "status": "done",
                        "stage": "optimize",
                        "progress": 1.0,
                        "message": done_msg,
                        "elapsed_s": round(res.elapsed_s, 2),
                        "mode": resolved_mode,
                        "geometry_changed": geometry_changed,
                    },
                )
            except Exception as exc:
                _publish_job_event(
                    job,
                    {
                        "status": "error",
                        "stage": "error",
                        "progress": 1.0,
                        "message": str(exc),
                        "error": str(exc),
                    },
                )

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job.job_id, "status": "queued", "mode": resolved_mode}

    @app.get("/api/job/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        with job.lock:
            return {
                "job_id": job.job_id,
                "session_id": job.session_id,
                "status": job.status,
                "stage": job.stage,
                "progress": job.progress,
                "message": job.message,
                "elapsed_s": job.elapsed_s,
                "error": job.error,
                "mode": job.mode,
                "geometry_changed": job.geometry_changed,
            }

    @app.get("/api/job/{job_id}/events")
    def api_job_events(job_id: str) -> StreamingResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        def _gen():
            q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
            with job.lock:
                backlog = list(job.events)
                if job.status not in ("done", "error"):
                    job.subscribers.append(q)
            try:
                for evt in backlog:
                    yield f"data: {json.dumps(evt)}\n\n"
                    if evt.get("status") in ("done", "error"):
                        return
                while True:
                    try:
                        evt = q.get(timeout=15.0)
                        yield f"data: {json.dumps(evt)}\n\n"
                        if evt.get("status") in ("done", "error"):
                            return
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                with job.lock:
                    if q in job.subscribers:
                        job.subscribers.remove(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/api/session/{session_id}/optimize")
    def api_optimize_session(session_id: str, req: OptimizeRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            if req.reset_overrides:
                session.manual_face_overrides.clear()
            session.layer_height_mm = req.layer_height_mm
            session.min_faces = req.min_faces
            session.min_area_mm2 = req.min_area_mm2
            session.slider = req.slider
            session.flush_grams_per_swap = req.flush_grams_per_swap
            session.planner.flush_grams_per_swap = req.flush_grams_per_swap
            _apply_flush_params(
                session,
                multiplier=req.flush_multiplier,
                metric=req.flush_metric,
            )
            session.planner.set_layer_height(req.layer_height_mm)

            opt = session.planner.merge_small_islands(
                min_faces=req.min_faces,
                min_area_mm2=req.min_area_mm2,
                target_swaps_slider=req.slider,
                face_slots=session.raw_face_slots,
            )
            updated = opt.updated_face_slots.copy()
            if session.manual_face_overrides:
                for f_idx, slot_idx in session.manual_face_overrides.items():
                    if 0 <= f_idx < len(updated):
                        updated[f_idx] = slot_idx
                session.after_stats = session.planner.analyze(updated)
            else:
                session.after_stats = opt.after_stats

            session.face_slots = updated
            session.before_stats = opt.before_stats
            session.merged_island_count = opt.merged_island_count
            session.last_opt_ms = opt.elapsed_ms
            return {"swap_summary": session.swap_summary()}

    @app.post("/api/session/{session_id}/override")
    def api_override_session(session_id: str, req: OverrideRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            if req.region_id is not None:
                target_rids = [req.region_id]
                if req.mirror_symmetry:
                    for a, b in session.symmetric_pairs:
                        if a == req.region_id and b not in target_rids:
                            target_rids.append(b)
                        elif b == req.region_id and a not in target_rids:
                            target_rids.append(a)
                for rid in target_rids:
                    indices = np.flatnonzero(session.face_regions == rid)
                    _apply_manual_face_slots(session, indices, req.slot, region_id=rid)
            elif req.face_indices:
                _apply_manual_face_slots(session, req.face_indices, req.slot)
            else:
                raise HTTPException(status_code=400, detail="Provide region_id or face_indices.")

            return {
                "swap_summary": session.swap_summary(),
                "regions": session.regions,
            }

    @app.post("/api/session/{session_id}/smart_fill")
    def api_smart_fill(session_id: str, req: SmartFillRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            n_faces = len(session.face_slots)
            if not 0 <= req.face_index < n_faces:
                raise HTTPException(status_code=404, detail=f"Face {req.face_index} out of range.")
            if not 0 <= req.slot < len(session.rack.slots):
                raise HTTPException(
                    status_code=400,
                    detail=f"Slot {req.slot} out of range for {len(session.rack.slots)}-spool rack.",
                )

            adj, _ = session.get_face_adjacency()
            max_angle = math.radians(req.crease_angle_deg)
            start_slot = int(session.face_slots[req.face_index])

            visited = bytearray(n_faces)
            visited[req.face_index] = 1
            q: deque[int] = deque([req.face_index])
            filled: list[int] = [req.face_index]
            slots_arr = session.face_slots

            while q:
                cur = q.popleft()
                for nb, ang in adj[cur]:
                    if visited[nb] or ang > max_angle:
                        continue
                    if req.same_color_only and int(slots_arr[nb]) != start_slot:
                        continue
                    visited[nb] = 1
                    q.append(nb)
                    filled.append(nb)

            applied = _apply_manual_face_slots(session, filled, req.slot)
            return {
                "painted_count": int(applied.size),
                "face_indices": applied.tolist(),
                "swap_summary": session.swap_summary(),
            }

    @app.post("/api/session/{session_id}/height_range")
    def api_height_range(session_id: str, req: HeightRangeRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            if not 0 <= req.slot < len(session.rack.slots):
                raise HTTPException(
                    status_code=400,
                    detail=f"Slot {req.slot} out of range for {len(session.rack.slots)}-spool rack.",
                )
            _, cz = session.get_face_adjacency()
            z_floor = session.planner.z0
            lo = min(req.z_min_mm, req.z_max_mm)
            hi = max(req.z_min_mm, req.z_max_mm)
            z_rel = cz - z_floor
            indices = np.flatnonzero((z_rel >= lo) & (z_rel <= hi))
            applied = _apply_manual_face_slots(session, indices, req.slot)
            return {
                "painted_count": int(applied.size),
                "face_indices": applied.tolist(),
                "swap_summary": session.swap_summary(),
            }

    @app.post("/api/session/{session_id}/replace_slot")
    def api_replace_slot(session_id: str, req: ReplaceSlotRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            n_slots = len(session.rack.slots)
            if not (0 <= req.from_slot < n_slots and 0 <= req.to_slot < n_slots):
                raise HTTPException(
                    status_code=400,
                    detail=f"Slots must be in 0..{n_slots - 1}.",
                )
            if req.from_slot == req.to_slot:
                return {
                    "replaced_count": 0,
                    "swap_summary": session.swap_summary(),
                    "regions": session.regions,
                }
            indices = np.flatnonzero(session.face_slots == req.from_slot)
            applied = _apply_manual_face_slots(session, indices, req.to_slot)
            for reg in session.regions:
                if reg.get("assigned_slot") == req.from_slot:
                    reg["assigned_slot"] = req.to_slot
                    reg["reason"] = "manual merge"
            return {
                "replaced_count": int(applied.size),
                "swap_summary": session.swap_summary(),
                "regions": session.regions,
            }

    @app.post("/api/session/{session_id}/slots")
    async def api_set_slots(session_id: str, request: Request) -> dict[str, Any]:
        session = _require_session(session_id)
        content_type = request.headers.get("content-type", "").lower()
        body = await request.body()

        with session.lock:
            n_faces = len(session.face_slots)
            n_slots = len(session.rack.slots)
            if "application/json" in content_type:
                try:
                    data = json.loads(body.decode("utf-8"))
                    arr = np.asarray(data["slots"], dtype=np.int32)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid JSON slots: {exc}") from exc
            else:
                expected_bytes = n_faces * 4
                if len(body) != expected_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Expected {expected_bytes} int32 bytes, got {len(body)}.",
                    )
                arr = np.frombuffer(body, dtype=np.int32).copy()

            if arr.shape != (n_faces,):
                raise HTTPException(
                    status_code=400,
                    detail=f"Expected {n_faces} slots, got {arr.shape}.",
                )
            arr = np.clip(arr, 0, max(0, n_slots - 1))
            session.face_slots = arr
            session.manual_face_overrides.clear()
            diff_idx = np.flatnonzero(arr != session.raw_face_slots)
            for idx in diff_idx.tolist():
                session.manual_face_overrides[idx] = int(arr[idx])
            session.has_painted = bool(diff_idx.size > 0 or session.has_painted)
            session.after_stats = session.planner.analyze(arr)
            return {"swap_summary": session.swap_summary()}

    @app.get("/api/session/{session_id}/inspect_face/{face_index}")
    def api_inspect_face(session_id: str, face_index: int) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            n_faces = len(session.face_slots)
            if not 0 <= face_index < n_faces:
                raise HTTPException(status_code=404, detail=f"Face {face_index} out of range.")
            region_id = int(session.face_regions[face_index])
            assigned_slot = int(session.face_slots[face_index])
            if region_id >= 0:
                mask = session.face_regions == region_id
                face_count = int(np.count_nonzero(mask))
                area_mm2 = float(session.planner.tri_area[mask].sum())
                scores = {
                    str(k): v for k, v in session.region_scores.get(region_id, {}).items()
                }
            else:
                face_count = 1
                area_mm2 = float(session.planner.tri_area[face_index])
                scores = {}
            region_meta = next((r for r in session.regions if r.get("region_id") == region_id), None)
            return {
                "face_index": face_index,
                "region_id": region_id,
                "part_name": region_meta.get("part_name") if region_meta else None,
                "reason": region_meta.get("reason") if region_meta else None,
                "symmetric_pair": region_meta.get("symmetric_pair") if region_meta else None,
                "assigned_slot": assigned_slot,
                "face_count": face_count,
                "area_mm2": round(area_mm2, 3),
                "scores": scores or None,
            }

    @app.get("/api/session/{session_id}/flush_matrix")
    def api_get_flush_matrix(session_id: str) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            return _build_flush_matrix_response(session)

    @app.post("/api/session/{session_id}/flush_matrix")
    def api_update_flush_matrix(session_id: str, req: FlushMatrixRequest) -> dict[str, Any]:
        session = _require_session(session_id)
        with session.lock:
            try:
                _apply_flush_params(
                    session,
                    multiplier=req.multiplier,
                    metric=req.metric,
                    matrix=req.matrix,
                    reset_override=req.reset_override,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return _build_flush_matrix_response(session, include_swap_summary=True)

    @app.get("/api/session/{session_id}/export.3mf")
    def api_export_3mf(session_id: str) -> Response:
        session = _require_session(session_id)
        with session.lock:
            stem = Path(session.mesh_name).stem or "model"
            flush_mat, flush_vec, flush_cfg, _ = session.resolve_flush_matrix()
            with tempfile.TemporaryDirectory(prefix="amspaint_exp_") as tmp:
                out_path = Path(tmp) / f"{stem}_painted.3mf"
                export_bambu_3mf(
                    out_path,
                    vertices=np.asarray(session.bundle.full_mesh.vertices, dtype=np.float64),
                    faces=np.asarray(session.bundle.full_mesh.faces, dtype=np.int64),
                    face_slots=session.face_slots,
                    rack=session.rack,
                    model_name=stem,
                    flush_matrix_mm3=flush_mat,
                    flush_vector_mm3=flush_vec,
                    flush_config=flush_cfg,
                )
                content = out_path.read_bytes()

        return Response(
            content=content,
            media_type="application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}_painted.3mf"'
            },
        )

    @app.get("/api/session/{session_id}/project.amspaint")
    def api_export_project(session_id: str) -> Response:
        session = _require_session(session_id)
        with session.lock:
            stem = Path(session.mesh_name).stem or "model"
            proj = AmspaintProject(
                mesh_name=session.mesh_name,
                rack=session.rack,
                face_slots=session.face_slots,
                raw_face_slots=session.raw_face_slots,
                vertices=np.asarray(session.bundle.full_mesh.vertices, dtype=np.float32),
                faces=np.asarray(session.bundle.full_mesh.faces, dtype=np.int32),
                layer_height_mm=session.layer_height_mm,
                min_faces=session.min_faces,
                min_area_mm2=session.min_area_mm2,
                target_swaps_slider=session.slider,
                flush_grams_per_swap=session.flush_grams_per_swap,
                region_metadata=session.regions,
            )
            payload = json.dumps(proj.to_dict(include_geometry=True), indent=2)
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}.amspaint"'},
        )

    @app.post("/api/project/load")
    async def api_load_project(file: UploadFile = File(...)) -> dict[str, Any]:
        raw_bytes = await file.read()
        try:
            proj = AmspaintProject.from_dict(json.loads(raw_bytes.decode("utf-8")))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid .amspaint project: {exc}") from exc

        if proj.vertices is None or proj.faces is None:
            raise HTTPException(
                status_code=400,
                detail="Project file has no embedded mesh geometry.",
            )

        full_mesh = trimesh.Trimesh(
            vertices=np.asarray(proj.vertices, dtype=np.float64),
            faces=np.asarray(proj.faces, dtype=np.int64),
            process=False,
        )
        bundle = _build_bundle_from_trimesh(
            full_mesh,
            source_path=proj.mesh_name,
            file_format="amspaint",
        )

        # Ensure face count matches loaded mesh cleanly
        n_faces = len(bundle.full_mesh.faces)
        slots = (
            proj.face_slots[:n_faces]
            if len(proj.face_slots) >= n_faces
            else np.zeros(n_faces, dtype=np.int32)
        )
        raw_slots = (
            proj.raw_face_slots[:n_faces]
            if proj.raw_face_slots is not None and len(proj.raw_face_slots) >= n_faces
            else slots.copy()
        )
        session = _create_session_from_bundle(
            sessions=sessions,
            bundle=bundle,
            mesh_name=proj.mesh_name,
            rack=proj.rack,
            face_slots=slots,
            raw_face_slots=raw_slots,
            has_painted=True,
        )
        session.layer_height_mm = proj.layer_height_mm
        session.min_faces = proj.min_faces
        session.min_area_mm2 = proj.min_area_mm2
        session.slider = proj.target_swaps_slider
        session.flush_grams_per_swap = proj.flush_grams_per_swap
        session.planner.flush_grams_per_swap = proj.flush_grams_per_swap
        session.regions = proj.region_metadata
        return session.to_state_dict()

    @app.get("/api/racks")
    def api_list_racks() -> dict[str, Any]:
        if not resolved_racks.exists():
            return {"racks": []}
        try:
            data = json.loads(resolved_racks.read_text(encoding="utf-8"))
            return {"racks": data.get("racks", [])}
        except Exception:
            return {"racks": []}

    @app.post("/api/racks")
    def api_save_rack(rack_body: dict[str, Any]) -> dict[str, Any]:
        try:
            rack = SpoolRack.from_dict(rack_body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid rack: {exc}") from exc

        existing: list[dict[str, Any]] = []
        if resolved_racks.exists():
            try:
                existing = json.loads(resolved_racks.read_text(encoding="utf-8")).get("racks", [])
            except Exception:
                existing = []

        updated = [r for r in existing if r.get("name") != rack.name]
        updated.append(rack.to_dict())
        resolved_racks.parent.mkdir(parents=True, exist_ok=True)
        resolved_racks.write_text(json.dumps({"racks": updated}, indent=2), encoding="utf-8")
        return {"saved": rack.name, "count": len(updated)}

    @app.delete("/api/racks/{rack_name}")
    def api_delete_rack(rack_name: str) -> dict[str, Any]:
        if not resolved_racks.exists():
            return {"deleted": rack_name, "count": 0}
        try:
            existing = json.loads(resolved_racks.read_text(encoding="utf-8")).get("racks", [])
        except Exception:
            existing = []
        remaining = [r for r in existing if r.get("name") != rack_name]
        resolved_racks.write_text(json.dumps({"racks": remaining}, indent=2), encoding="utf-8")
        return {"deleted": rack_name, "count": len(remaining)}

    return app
