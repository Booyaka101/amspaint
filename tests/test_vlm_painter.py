"""Tests for bilateral symmetry, smooth-convex region cleanup, Set-of-Mark rendering, and Qwen3-VL."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from amspaint.mesh.loader import load_and_prepare_mesh
from amspaint.render.moderngl_views import (
    RenderConfig,
    fibonacci_sphere_views,
    render_multiview,
    turntable_views,
)
from amspaint.segment.sam_lifter import (
    Sam2MeshLifter,
    SamLifterConfig,
    SegmentationResult,
    clean_and_consolidate_regions,
    detect_bilateral_symmetry,
)
from amspaint.segment.siglip_matcher import SpoolTarget
from amspaint.segment.vlm_painter import (
    QwenVLPainter,
    VlmPaintConfig,
    _resolve_bay_slot,
    _strip_json_wrappers,
    bay_label_for_slot,
    build_region_geometry_summary,
    is_qwen_vl_available,
    is_qwen_vl_cached,
    parse_vlm_paint_response,
    region_letter_label,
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

    # Chiral 3D cluster of unequal non-coplanar boxes (distinct PCA eigenvalues, no mirror plane)
    asym = trimesh.util.concatenate(
        [
            trimesh.creation.box(extents=(14.0, 6.0, 4.0)).subdivide().subdivide(),
            trimesh.creation.box(extents=(4.0, 12.0, 5.0)).subdivide().subdivide().apply_translation([9.0, 5.0, 0.0]),
            trimesh.creation.box(extents=(5.0, 4.0, 16.0)).subdivide().subdivide().apply_translation([9.0, 11.0, 8.0]),
            trimesh.creation.box(extents=(7.0, 9.0, 5.0)).subdivide().subdivide().apply_translation([-5.0, -7.0, 6.0]),
        ]
    )
    mirror_asym, score_asym = detect_bilateral_symmetry(asym, min_score=0.90)
    assert mirror_asym is None
    assert score_asym < 0.50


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


def test_strip_json_wrappers_and_bay_resolution_edge_cases() -> None:
    raw = (
        '<THINK>reasoning with {ignored}</THINK>\n'
        'Result: {"object": "robot", "regions": {"Region A": "a2", "B": {"part": "arm", "bay": "Dark Red"}}} '
        'trailing note {not json}'
    )
    extracted = _strip_json_wrappers(raw)
    assert extracted.startswith('{"object": "robot"')
    assert extracted.endswith("}")

    bay_map = {"A1": 0, "A2": 1, "A3": 2, "A4": 3}
    names = {0: "Red", 1: "Dark Red", 2: "White", 3: "Black"}
    obj, slots, rnames, _ = parse_vlm_paint_response(
        raw,
        num_regions=2,
        bay_to_slot=bay_map,
        spool_names=names,
        dominant_slot=2,
    )
    assert obj == "robot"
    assert slots == {0: 1, 1: 1}
    assert rnames[1] == "Arm"

    # Longest spool name matches before shorter substring
    lookup = {"red": 0, "dark red": 1}
    assert _resolve_bay_slot("Dark Red", bay_map, lookup, 2) == (1, True)
    assert _resolve_bay_slot("3", bay_map, lookup, 2) == (2, True)
    assert _resolve_bay_slot("bay A4", bay_map, lookup, 2) == (3, True)
    assert _resolve_bay_slot("unknown", bay_map, lookup, 2) == (2, False)

    # Symmetry donor transfer when only b matched, and disabled symmetry
    sym_raw = '{"object": "cat", "regions": {"A": {"part": "bad", "bay": "ZZ"}, "B": {"part": "ear", "bay": "A3"}}}'
    _, s_on, n_on, r_on = parse_vlm_paint_response(
        sym_raw,
        num_regions=2,
        bay_to_slot=bay_map,
        dominant_slot=0,
        symmetric_pairs=[(0, 1)],
        enforce_symmetry=True,
    )
    assert s_on == {0: 2, 1: 2}
    assert n_on[0] == "Ear"
    assert "symmetry" in r_on[0]

    _, s_off, _, _ = parse_vlm_paint_response(
        sym_raw,
        num_regions=2,
        bay_to_slot=bay_map,
        dominant_slot=0,
        symmetric_pairs=[(0, 1)],
        enforce_symmetry=False,
    )
    assert s_off == {0: 0, 1: 2}

    assert region_letter_label(-1) == "?"
    assert region_letter_label(0) == "A"
    assert region_letter_label(25) == "Z"
    assert region_letter_label(26) == "AA"
    assert bay_label_for_slot(0) == "A1"
    assert bay_label_for_slot(15) == "D4"


def test_qwen_vl_painter_mocked_cpu_flow_and_guards() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
    face_regions = (mesh.triangles_center[:, 2] >= 0.0).astype(np.int32)
    # Include an out-of-range label to ensure face_slots never leaves uninitialized memory
    face_regions[0] = -1
    seg = SegmentationResult(
        face_regions=face_regions,
        num_regions=2,
        regions=[],
        view_label_maps=[],
        symmetric_pairs=[],
    )
    ref_img = Image.new("RGB", (32, 32), (200, 30, 30))
    spools = [
        SpoolTarget(0, "Red", "#C12E1F", "top half", reference_image=ref_img),
        SpoolTarget(1, "White", "#F4F5F6", "bottom half"),
    ]

    painter = QwenVLPainter(device="cpu")
    with pytest.raises(ValueError, match="SpoolTarget"):
        painter.paint_regions(mesh, seg, [])

    empty_seg = SegmentationResult(
        face_regions=np.zeros(0, dtype=np.int32),
        num_regions=0,
        regions=[],
        view_label_maps=[],
    )
    empty_res = painter.paint_regions(mesh, empty_seg, spools)
    assert empty_res.backend_used == "qwen_vl"
    assert len(empty_res.face_slots) == 0

    class _FakeInputs(dict):
        def __init__(self) -> None:
            super().__init__(input_ids=torch.tensor([[1, 2, 3]]))
            self.input_ids = self["input_ids"]

        def to(self, _device: str) -> _FakeInputs:
            return self

    fake_model = MagicMock()
    fake_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
    fake_processor = MagicMock()
    fake_processor.apply_chat_template.return_value = "prompt"
    fake_processor.return_value = _FakeInputs()
    fake_processor.batch_decode.return_value = [
        '{"object": "sphere", "regions": {"A": {"part": "red bottom", "bay": "A2"}, "B": {"part": "blue top", "bay": "A1"}}}'
    ]
    painter._ensure_loaded = lambda: (fake_model, fake_processor)  # type: ignore[method-assign]

    stages: list[str] = []
    res = painter.paint_regions(
        mesh,
        seg,
        spools,
        config=VlmPaintConfig(cell_size=128, style_prompt="bold contrast"),
        progress_cb=lambda s, _f, _m: stages.append(s),
    )
    assert res.backend_used == "qwen_vl"
    assert res.object_name == "sphere"
    assert res.region_slots == {0: 1, 1: 0}
    assert res.region_names == {0: "Bottom", 1: "Top"}
    assert set(res.face_slots.tolist()).issubset({0, 1})
    assert "vlm_render" in stages and "vlm_done" in stages
    assert len(fake_processor.call_args.kwargs["images"]) == 2


def test_is_qwen_vl_cached_and_camera_and_symmetry_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    model_id = "test/fake-vlm"
    assert not is_qwen_vl_cached(model_id)
    assert not is_qwen_vl_available(require_cached=True, model_id=model_id) or not torch.cuda.is_available()

    snap = tmp_path / "hub" / "models--test--fake-vlm" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    assert is_qwen_vl_cached(model_id)

    with pytest.raises(ValueError, match="azimuths_deg"):
        turntable_views(())
    with pytest.raises(ValueError, match="num_views"):
        fibonacci_sphere_views(0)
    cams_y = turntable_views((0.0, 90.0), projection="orthographic", up_axis="y")
    assert len(cams_y) == 2

    tiny = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
    mirror, score = detect_bilateral_symmetry(tiny)
    assert mirror is None and score == 0.0

    # max_regions < 4 should be respected by clean_and_consolidate_regions
    ico = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    raw = (np.arange(len(ico.faces), dtype=np.int32) % 6)
    reduced = clean_and_consolidate_regions(ico, raw, max_regions=2)
    assert len(np.unique(reduced)) <= 2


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
