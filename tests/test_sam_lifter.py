"""Tests for amspaint.segment.sam_lifter (2D-to-3D lifting, Leiden clustering, and SAM 2.1 GPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from amspaint.mesh.loader import load_and_prepare_mesh
from amspaint.render.moderngl_views import RenderConfig, render_multiview
from amspaint.segment.sam_lifter import (
    Sam2MeshLifter,
    SamLifterConfig,
    _combine_bmasks,
    _lift_labels_from_views,
    _refine_and_smooth_regions,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_combine_bmasks_overwrites_smaller_on_larger_and_masks_background() -> None:
    fg = np.zeros((32, 32), dtype=bool)
    fg[2:30, 2:30] = True

    big = np.zeros((32, 32), dtype=bool)
    big[2:30, 2:30] = True

    small = np.zeros((32, 32), dtype=bool)
    small[10:20, 10:20] = True

    # Pass small first, big second: largest-first sort must ensure small overwrites big
    canvas = _combine_bmasks([small, big], fg, min_mask_pixels=20)
    assert int(canvas[4, 4]) == 1
    assert int(canvas[14, 14]) == 2
    assert np.all(canvas[~fg] == 0)


def test_cross_view_leiden_lifting_and_refinement() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.7)
    cfg = RenderConfig(num_views=8, image_size=128, projection="orthographic", ortho_half_extent=1.0)
    views = render_multiview(mesh, config=cfg)

    # Synthesize crisp 2D masks per view matching top (z >= 0) vs bottom (z < 0) hemisphere
    centroids_z = mesh.triangles_center[:, 2]
    face_is_top = centroids_z >= 0.0
    view_label_maps: list[np.ndarray] = []
    for view in views:
        cmask = np.zeros((128, 128), dtype=np.int32)
        fg = view.face_id_map >= 0
        top_px = np.zeros_like(fg)
        bot_px = np.zeros_like(fg)
        top_px[fg] = face_is_top[view.face_id_map[fg]]
        bot_px[fg] = ~face_is_top[view.face_id_map[fg]]
        cmask[bot_px] = 1
        cmask[top_px] = 2
        view_label_maps.append(cmask)

    lift_cfg = SamLifterConfig(face_vote_min_pixels=4, cross_view_overlap_threshold=0)
    raw_labels = _lift_labels_from_views(views, view_label_maps, len(mesh.faces), lift_cfg)
    assert np.any(raw_labels > 0)

    # Inject a tiny 1-face hole (label=0) and confirm refinement fills & produces >=2 contiguous regions
    hole_idx = int(np.argmax(raw_labels > 0))
    raw_labels[hole_idx] = 0
    refined = _refine_and_smooth_regions(mesh, raw_labels, lift_cfg)
    assert refined.shape == (len(mesh.faces),)
    assert int(refined.min()) == 0
    num_regions = int(refined.max()) + 1
    assert num_regions >= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for SAM 2.1 test")
def test_sam2_gpu_segmentation_on_cube_sphere() -> None:
    bundle = load_and_prepare_mesh(EXAMPLES_DIR / "cube_sphere.stl")
    views = render_multiview(
        bundle.proxy_mesh,
        config=RenderConfig(num_views=8, image_size=512),
    )
    lifter = Sam2MeshLifter(device="cuda")
    try:
        res = lifter.segment_mesh_views(
            bundle.proxy_mesh,
            views,
            config=SamLifterConfig(points_per_side=12, modalities=("shaded", "normal")),
            norm_scale=bundle.norm_scale,
        )
    finally:
        lifter.unload()

    assert res.face_regions.shape == (len(bundle.proxy_mesh.faces),)
    assert res.num_regions >= 2
    assert len(res.regions) == res.num_regions
    assert int(res.face_regions.min()) == 0
    assert int(res.face_regions.max()) == res.num_regions - 1
