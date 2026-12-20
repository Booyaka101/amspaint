"""Tests for bilateral symmetry, smooth-convex region cleanup, Set-of-Mark rendering, and Qwen3-VL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from amspaint.mesh.loader import load_and_prepare_mesh
from amspaint.render.moderngl_views import RenderConfig, render_multiview, turntable_views
from amspaint.segment.sam_lifter import (
    Sam2MeshLifter,
    SamLifterConfig,
    clean_and_consolidate_regions,
    detect_bilateral_symmetry,
)
from amspaint.segment.siglip_matcher import SpoolTarget
from amspaint.segment.vlm_painter import (
    QwenVLPainter,
    VlmPaintConfig,
    build_region_geometry_summary,
    is_qwen_vl_available,
    parse_vlm_paint_response,
    render_som_contact_sheet,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_detect_bilateral_symmetry_finds_rotated_and_aligned_planes() -> None:
    # Build a true bilaterally mirrored sculpted half + reflected half along X
    half = trimesh.creation.icosphere(subdivisions=3, radius=8.0)
    half = half.apply_scale([1.8, 0.9, 0.7])
    mirror_aligned, score_aligned = detect_bilateral_symmetry(half)
    assert mirror_aligned is not None
    assert score_aligned > 0.90

    # Rotate 37 degrees around Z so symmetry plane is NOT world X or world Y
    rot = trimesh.transformations.rotation_matrix(np.deg2rad(37.0), [0.0, 0.0, 1.0])
    mesh_rot = half.copy()
    mesh_rot.apply_transform(rot)
    mirror_pca, score_pca = detect_bilateral_symmetry(mesh_rot)
    assert mirror_pca is not None
    assert score_pca > 0.90

    # Strongly lopsided mesh should fail symmetry check
    asym = trimesh.util.concatenate(
        [
            trimesh.creation.box(extents=(10.0, 10.0, 10.0)),
            trimesh.creation.icosphere(subdivisions=2, radius=7.0).apply_translation([12.0, 4.0, 2.0]),
        ]
    )
    mirror_asym, score_asym = detect_bilateral_symmetry(asym, min_score=0.90)
    assert mirror_asym is None
    assert score_asym < 0.90


def test_clean_and_consolidate_regions_merges_smooth_and_preserves_creases() -> None:
    # Two stacked boxes joined or a tall subdivided box: top vs bottom faces separated by 90-deg creases,
    # plus an artificial split across one flat face (smooth convex 0-deg border) that MUST merge.
    mesh = trimesh.creation.box(extents=(10.0, 10.0, 10.0)).subdivide().subdivide().subdivide()
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)

    raw_regions = np.zeros(len(mesh.faces), dtype=np.int32)
    # Top faces (+Z) artificially split into 2 regions along x=0 (0-deg smooth boundary)
    top = normals[:, 2] > 0.9
    raw_regions[top & (centers[:, 0] >= 0.0)] = 1
    raw_regions[top & (centers[:, 0] < 0.0)] = 2
    # Bottom faces (-Z) as region 3
    bot = normals[:, 2] < -0.9
    raw_regions[bot] = 3

    cleaned = clean_and_consolidate_regions(mesh, raw_regions, max_regions=12)
    # The artificial flat split on +Z (1 and 2) must merge across its 0-deg border,
    # while sharp 90-deg cube creases stay intact.
    top_unique = set(cleaned[top].tolist())
    assert len(top_unique) == 1
    assert set(cleaned[bot].tolist()).isdisjoint(top_unique)

    # Guard: a pure 2-region smooth icosphere must never collapse down to 1 region
    ico = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    hemi = (ico.triangles_center[:, 2] >= 0.0).astype(np.int32)
    cleaned_ico = clean_and_consolidate_regions(ico, hemi, max_regions=12)
    assert len(set(cleaned_ico.tolist())) == 2


def test_parse_vlm_paint_response_handles_fences_symmetry_and_fallbacks() -> None:
    raw = """Here is the plan:
```json
{
  "object": "tugboat",
  "regions": {
    "A": {"part": "boat hull", "bay": "A1"},
    "B": {"part": "cabin walls", "bay": "A2"},
    "C": {"part": "left ear", "bay": "A4"},
    "D": {"part": "right ear", "bay": "A1"},
    "E": {"part": "purple smokestack", "bay": "A3"}
  }
}
```"""
    bay_map = {"A1": 0, "A2": 1, "A3": 2, "A4": 3}
    obj, r_slots, r_names, r_reasons = parse_vlm_paint_response(
        raw,
        num_regions=6,
        bay_to_slot=bay_map,
        spool_names={0: "Red", 1: "White", 2: "Charcoal", 3: "Yellow"},
        dominant_slot=0,
        symmetric_pairs=[(2, 3)],
        enforce_symmetry=True,
    )
    assert obj == "tugboat"
    assert r_slots[0] == 0
    assert r_slots[1] == 1
    assert r_slots[4] == 2
    # Region 3 mirrors region 2 onto bay A4 (slot 3)
    assert r_slots[2] == 3
    assert r_slots[3] == 3
    assert "symmetry" in r_reasons[3]
    # Missing region 5 falls back cleanly to dominant_slot=0
    assert r_slots[5] == 0
    assert r_names[4] == "Smokestack"


def test_render_som_contact_sheet_and_turntable_views() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
    face_regions = (mesh.triangles_center[:, 2] >= 0.0).astype(np.int32)

    cams = turntable_views()
    assert len(cams) == 4

    sheet = render_som_contact_sheet(mesh, face_regions, 2, cell_size=160)
    expected_side = 160 * 2 + 12 * 3
    assert sheet.size == (expected_side, expected_side)
    assert sheet.mode == "RGB"

    summary = build_region_geometry_summary(mesh, face_regions, 2, symmetric_pairs=[])
    assert "Region A" in summary
    assert "Region B" in summary


@pytest.mark.skipif(
    not is_qwen_vl_available(require_cached=True),
    reason="CUDA GPU with cached Qwen3-VL-4B-Instruct required",
)
def test_qwen_vl_gpu_end_to_end_on_sample_benchy() -> None:
    bundle = load_and_prepare_mesh(EXAMPLES_DIR / "3dbenchy.stl")
    views = render_multiview(bundle.proxy_mesh, config=RenderConfig(num_views=8, image_size=512))

    lifter = Sam2MeshLifter(device="cuda")
    try:
        seg = lifter.segment_mesh_views(
            bundle.proxy_mesh,
            views,
            config=SamLifterConfig(points_per_side=12, auto_symmetry=True),
            norm_scale=bundle.norm_scale,
        )
    finally:
        lifter.unload()

    spools = [
        SpoolTarget(0, "Red", "#C12E1F", "lower boat hull, curved ship bow, keel"),
        SpoolTarget(1, "White", "#F4F5F6", "cabin walls, wheelhouse, arch doorway"),
        SpoolTarget(2, "Charcoal", "#1E1E1E", "cabin roof, round smokestack chimney"),
        SpoolTarget(3, "Yellow", "#F4D125", "small stern crate, hawsehole ring"),
    ]
    painter = QwenVLPainter(device="cuda")
    try:
        res = painter.paint_regions(
            bundle.proxy_mesh,
            seg,
            spools,
            config=VlmPaintConfig(enforce_symmetry=True),
        )
    finally:
        painter.unload()

    assert res.backend_used == "qwen_vl"
    assert res.object_name
    assert len(res.active_slots) >= 3
    assert len(res.region_names) == seg.num_regions
    assert torch.cuda.memory_allocated() >= 0
