"""Tests for amspaint.segment.siglip_matcher (prompt fallback & real GPU SigLIP scoring)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from amspaint.mesh.loader import load_and_prepare_mesh
from amspaint.render.moderngl_views import RenderConfig, render_multiview
from amspaint.segment.sam_lifter import RegionInfo, SegmentationResult, compute_region_metadata
from amspaint.segment.siglip_matcher import (
    MatchConfig,
    SiglipRegionMatcher,
    SpoolTarget,
    _assign_regions_with_fallback,
    _geometric_partition_assignment,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_geometric_partition_fallback_without_prompts() -> None:
    regions = [
        RegionInfo(0, 500, 0.70, 700.0, (0.0, 0.0, 0.0), 0, 5000),
        RegionInfo(1, 200, 0.25, 250.0, (0.0, 0.0, 0.5), 1, 2000),
        RegionInfo(2, 50, 0.05, 50.0, (0.3, 0.2, 0.8), 2, 400),
    ]
    face_regions = np.zeros(750, dtype=np.int32)
    face_regions[500:700] = 1
    face_regions[700:] = 2

    res = _geometric_partition_assignment(
        regions=regions,
        face_regions=face_regions,
        slot_ids=[0, 1, 2],
        dominant_slot=0,
    )
    assert res.region_slots == {0: 0, 1: 1, 2: 2}
    assert res.active_slots == [0, 1, 2]
    assert all(reason == "geometric_partition" for reason in res.region_reasons.values())


def test_single_prompt_and_multi_prompt_fallback_assignment() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    n = len(mesh.faces)
    face_regions = np.zeros(n, dtype=np.int32)
    face_regions[n // 2 :] = 1
    regions = [
        RegionInfo(0, n // 2, 0.5, 5.0, (0.0, 0.0, -0.5), 0, 1000),
        RegionInfo(1, n - n // 2, 0.5, 5.0, (0.0, 0.0, 0.5), 1, 1000),
    ]

    # Single-prompt mode: only slot 1 has a prompt -> high-scoring region gets slot 1, low gets dominant slot 0
    scores_single = {0: {1: 0.01}, 1: {1: 0.65}}
    r_slots, r_reasons = _assign_regions_with_fallback(
        mesh=mesh,
        regions=regions,
        face_regions=face_regions,
        region_scores=scores_single,
        active_prompted_slots=[1],
        all_slot_ids=[0, 1],
        dominant_slot=0,
        config=MatchConfig(),
    )
    assert r_slots[1] == 1
    assert r_slots[0] == 0
    assert r_reasons[1] == "siglip"
    assert r_reasons[0] == "fallback_dominant"

    # Multi-prompt mode with weak ambiguous region falling back to adjacent/dominant
    scores_multi = {0: {0: 0.80, 1: 0.02}, 1: {0: 1e-7, 1: 1e-7}}
    r_slots_m, r_reasons_m = _assign_regions_with_fallback(
        mesh=mesh,
        regions=regions,
        face_regions=face_regions,
        region_scores=scores_multi,
        active_prompted_slots=[0, 1],
        all_slot_ids=[0, 1],
        dominant_slot=0,
        config=MatchConfig(min_confidence=1e-4),
    )
    assert r_slots_m[0] == 0
    assert r_reasons_m[1] in {"fallback_adjacent", "fallback_dominant"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for SigLIP test")
def test_siglip_gpu_matching_on_cube_sphere() -> None:
    bundle = load_and_prepare_mesh(EXAMPLES_DIR / "cube_sphere.stl")
    mesh = bundle.proxy_mesh
    views = render_multiview(mesh, config=RenderConfig(num_views=6, image_size=384))

    # Deterministic 4-part region split matching cube_sphere geometry:
    # cube Z < 30 -> 0, lower sphere 30..40 -> 1, torus/mid 40..52 -> 2, top cone Z >= 52 -> 3
    cz = bundle.denormalize_points(mesh.triangles_center)[:, 2]
    face_regions = np.where(
        cz < 30.0, 0, np.where(cz < 40.0, 1, np.where(cz < 52.0, 2, 3))
    ).astype(np.int32)
    regions = compute_region_metadata(mesh, views, face_regions, 4, norm_scale=bundle.norm_scale)
    seg = SegmentationResult(
        face_regions=face_regions,
        num_regions=4,
        regions=regions,
        view_label_maps=[],
    )

    spools = [
        SpoolTarget(slot=0, name="Charcoal", color_hex="#1E1E1E", prompt="cube, rectangular pedestal block"),
        SpoolTarget(slot=1, name="Red", color_hex="#C12E1F", prompt="sphere, round ball"),
        SpoolTarget(slot=2, name="Gold", color_hex="#F4A925", prompt="ring, torus, cone spire tip"),
    ]
    matcher = SiglipRegionMatcher(device="cuda")
    try:
        res = matcher.match_regions(mesh, views, seg, spools)
    finally:
        matcher.unload()

    assert res.face_slots.shape == (len(mesh.faces),)
    assert len(res.region_slots) == 4
    assert all(0 <= s <= 2 for s in res.region_slots.values())
    assert len(res.active_slots) >= 2
