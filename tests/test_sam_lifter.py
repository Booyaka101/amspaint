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
    MeshSegmentationLifter,
    P3SamLifter,
    PartFieldConfig,
    PartFieldLifter,
    PartMaskProposals,
    Sam2MeshLifter,
    SamLifterConfig,
    SegmentationResult,
    _combine_bmasks,
    _lift_labels_from_views,
    _refine_and_smooth_regions,
    compute_region_metadata,
    create_mesh_lifter,
    segment_mesh_multiview,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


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
    bundle = load_and_prepare_mesh(FIXTURES_DIR / "cube_sphere.stl")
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


def _build_three_part_synthetic_mesh() -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a deterministic 3-part synthetic mesh with ground-truth part IDs (0, 1, 2)."""
    base = trimesh.creation.box(extents=(12.0, 12.0, 6.0)).subdivide().subdivide()
    base.apply_translation((0.0, 0.0, 3.0))
    torso = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
    torso.apply_translation((0.0, 0.0, 11.0))
    cap = trimesh.creation.box(extents=(6.0, 6.0, 4.0)).subdivide().subdivide()
    cap.apply_translation((0.0, 0.0, 18.5))
    mesh = trimesh.util.concatenate([base, torso, cap])
    gt_parts = np.concatenate(
        [
            np.zeros(len(base.faces), dtype=np.int32),
            np.ones(len(torso.faces), dtype=np.int32),
            np.full(len(cap.faces), 2, dtype=np.int32),
        ]
    )
    return mesh, gt_parts


def test_partfield_lifter_native_3d_clustering_agglomerative_and_kmeans() -> None:
    mesh, gt_parts = _build_three_part_synthetic_mesh()
    rng = np.random.default_rng(7)
    prototypes = np.array(
        [
            [1.0, 0.0, 0.0, 0.2],
            [0.0, 1.0, 0.0, -0.2],
            [0.0, 0.0, 1.0, 0.1],
        ],
        dtype=np.float64,
    )

    def _synthetic_extractor(m: trimesh.Trimesh) -> np.ndarray:
        assert len(m.faces) == len(gt_parts)
        return prototypes[gt_parts] + rng.normal(0.0, 0.04, size=(len(gt_parts), 4))

    for mode, n_clusters in (("agglomerative", None), ("kmeans", 3)):
        lifter = PartFieldLifter(
            partfield_config=PartFieldConfig(clustering=mode, num_clusters=n_clusters),
            feature_extractor=_synthetic_extractor,
        )
        assert isinstance(lifter, MeshSegmentationLifter)
        assert lifter.is_available() is True

        stages: list[str] = []
        res = lifter.segment_mesh(
            mesh,
            views=None,
            config=SamLifterConfig(auto_symmetry=False),
            norm_scale=10.0,
            progress_cb=lambda s, _f, _m, buf=stages: buf.append(s),
        )
        assert res.backend_used == "partfield"
        assert res.num_regions == 3
        assert len(res.regions) == 3
        assert "partfield_extract" in stages and "partfield_done" in stages

        # Every ground-truth part maps cleanly onto a single distinct predicted region
        mapped_regions = set()
        for gt_id in (0, 1, 2):
            pred_slice = res.face_regions[gt_parts == gt_id]
            top_rid = int(np.bincount(pred_slice).argmax())
            purity = float(np.mean(pred_slice == top_rid))
            assert purity > 0.98
            mapped_regions.add(top_rid)
        assert len(mapped_regions) == 3
        lifter.unload()

    # Connected single-shell mesh partitioned purely by continuous 3D part features
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=6.0)
    z = sphere.triangles_center[:, 2]
    conn_gt = np.where(z > 2.2, 2, np.where(z < -2.2, 0, 1)).astype(np.int32)
    conn_lifter = PartFieldLifter(
        partfield_config=PartFieldConfig(clustering="agglomerative", num_clusters=3),
        feature_extractor=lambda m: prototypes[conn_gt] + rng.normal(0.0, 0.03, size=(len(m.faces), 4)),
    )
    conn_res = conn_lifter.segment_mesh(
        sphere,
        config=SamLifterConfig(auto_symmetry=False, consolidate_regions=False),
    )
    assert conn_res.backend_used == "partfield"
    assert conn_res.num_regions == 3
    for gt_id in (0, 1, 2):
        pred_slice = conn_res.face_regions[conn_gt == gt_id]
        top_rid = int(np.bincount(pred_slice).argmax())
        assert float(np.mean(pred_slice == top_rid)) > 0.95


def test_p3sam_lifter_3d_mask_proposals_nms_and_direct_labels() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=8.0)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    n_faces = len(mesh.faces)

    base_mask = np.ones(n_faces, dtype=bool)
    top_cap = centers[:, 2] >= 4.5
    bot_cap = centers[:, 2] <= -4.5
    dup_top = top_cap.copy()
    low_score_noise = centers[:, 0] > 0.0

    proposals = PartMaskProposals(
        masks=np.stack([base_mask, top_cap, dup_top, bot_cap, low_score_noise], axis=0),
        scores=np.array([0.85, 0.96, 0.80, 0.92, 0.10], dtype=np.float64),
    )

    p3_lifter = P3SamLifter(
        partfield_config=PartFieldConfig(proposal_score_thresh=0.35, proposal_nms_iou_thresh=0.70),
        proposal_extractor=lambda _m: proposals,
    )
    assert isinstance(p3_lifter, MeshSegmentationLifter)
    assert p3_lifter.is_available() is True

    res = p3_lifter.segment_mesh(
        mesh,
        config=SamLifterConfig(auto_symmetry=False, consolidate_regions=False),
    )
    assert res.backend_used == "p3sam"
    assert res.num_regions == 3
    # Top cap and bottom cap must be distinct from the equatorial band
    top_rid = int(np.bincount(res.face_regions[top_cap]).argmax())
    bot_rid = int(np.bincount(res.face_regions[bot_cap]).argmax())
    mid_rid = int(np.bincount(res.face_regions[~top_cap & ~bot_cap]).argmax())
    assert len({top_rid, bot_rid, mid_rid}) == 3

    # Direct 1D 0-based label output is also supported seamlessly
    direct_labels = (centers[:, 2] >= 0.0).astype(np.int32)
    direct_lifter = P3SamLifter(proposal_extractor=lambda _m: direct_labels)
    res_direct = direct_lifter.segment_mesh(
        mesh,
        config=SamLifterConfig(auto_symmetry=False, consolidate_regions=False),
    )
    assert res_direct.backend_used == "p3sam"
    assert res_direct.num_regions == 2


def test_partfield_and_p3sam_automatic_fallback_to_sam2_when_unavailable() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    calls: list[str] = []

    class _FakeSam2Fallback:
        backend_name = "sam2"

        def is_available(self) -> bool:
            return True

        def segment_mesh(
            self,
            m: trimesh.Trimesh,
            views=None,
            *,
            config=None,
            norm_scale: float = 1.0,
            progress_cb=None,
        ) -> SegmentationResult:
            calls.append("sam2_fallback")
            fr = (m.triangles_center[:, 2] >= 0.0).astype(np.int32)
            regs = compute_region_metadata(m, views or [], fr, 2, norm_scale=norm_scale)
            return SegmentationResult(
                face_regions=fr,
                num_regions=2,
                regions=regs,
                view_label_maps=[],
                backend_used="sam2",
            )

        def unload(self) -> None:
            calls.append("unload")

    for cls in (PartFieldLifter, P3SamLifter):
        calls.clear()
        stages: list[str] = []
        lifter = cls(fallback_lifter=_FakeSam2Fallback())
        assert lifter.is_available() is False
        res = lifter.segment_mesh(
            mesh,
            views=[],
            progress_cb=lambda s, _f, _m, buf=stages: buf.append(s),
        )
        assert res.backend_used == "sam2"
        assert res.num_regions == 2
        assert calls == ["sam2_fallback"]
        assert any(st.endswith("_fallback") for st in stages)
        lifter.unload()
        assert "unload" in calls

        # With fallback disabled, missing optional package/weights raises a clear RuntimeError
        strict_lifter = cls(partfield_config=PartFieldConfig(fallback_to_sam2=False))
        with pytest.raises(RuntimeError, match="fallback_to_sam2 is disabled"):
            strict_lifter.segment_mesh(mesh, views=[])

    # Factory routing checks
    auto_default = create_mesh_lifter("auto")
    assert isinstance(auto_default, Sam2MeshLifter)

    auto_pf = create_mesh_lifter(
        "auto",
        feature_extractor=lambda m: np.ones((len(m.faces), 2), dtype=np.float32),
    )
    assert isinstance(auto_pf, PartFieldLifter)

    auto_p3 = create_mesh_lifter(
        "auto",
        proposal_extractor=lambda m: np.zeros(len(m.faces), dtype=np.int32),
    )
    assert isinstance(auto_p3, P3SamLifter)

    # segment_mesh_multiview delegates cleanly through pluggable lifter
    res_via_wrapper = segment_mesh_multiview(
        mesh,
        views=None,
        lifter=auto_p3,
        config=SamLifterConfig(auto_symmetry=False),
    )
    assert res_via_wrapper.backend_used == "p3sam"

    with pytest.raises(ValueError, match="Invalid lifter backend"):
        create_mesh_lifter("nonexistent")  # type: ignore[arg-type]


def test_partfield_lifter_detects_bilateral_symmetry_on_symmetric_parts() -> None:
    body = trimesh.creation.box(extents=(6.0, 8.0, 10.0)).subdivide().subdivide()
    left_wing = trimesh.creation.box(extents=(4.0, 3.0, 5.0)).subdivide().subdivide()
    left_wing.apply_translation((-6.5, 0.0, 1.0))
    right_wing = trimesh.creation.box(extents=(4.0, 3.0, 5.0)).subdivide().subdivide()
    right_wing.apply_translation((6.5, 0.0, 1.0))
    mesh = trimesh.util.concatenate([body, left_wing, right_wing])

    n_b, n_l, n_r = len(body.faces), len(left_wing.faces), len(right_wing.faces)
    feats = np.vstack(
        [
            np.tile([1.0, 0.0, 0.0], (n_b, 1)),
            np.tile([0.0, 1.0, 0.0], (n_l, 1)),
            np.tile([0.0, 0.0, 1.0], (n_r, 1)),
        ]
    )
    lifter = PartFieldLifter(feature_extractor=lambda _m: feats)
    res = lifter.segment_mesh(mesh, config=SamLifterConfig(auto_symmetry=True))
    assert res.backend_used == "partfield"
    assert res.symmetry_score > 0.85
    assert len(res.symmetric_pairs) == 1
    assert res.num_regions == 3
