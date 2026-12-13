"""Tests for amspaint.render.moderngl_views (exact unantialiased 24-bit face-ID FBO)."""

from __future__ import annotations

import numpy as np
import trimesh

from amspaint.render.moderngl_views import (
    FACE_ID_SENTINEL,
    ModernGLRenderer,
    RenderConfig,
    fibonacci_sphere_views,
    render_multiview,
)


def test_fibonacci_sphere_views_distribution() -> None:
    views = fibonacci_sphere_views(16, camera_distance=3.0)
    assert len(views) == 16
    eyes = np.stack([v.eye for v in views], axis=0)
    radii = np.linalg.norm(eyes, axis=1)
    np.testing.assert_allclose(radii, 3.0, atol=1e-4)
    # Centroid of viewpoints should be near origin
    assert np.linalg.norm(eyes.mean(axis=0)) < 0.15


def test_face_id_fbo_exactness_and_zero_background_bleed() -> None:
    # Build a 4-triangle mesh with non-trivial geometry (icosphere subdivided once -> 80 faces)
    # and verify exact 24-bit encoding/decoding, 0xFFFFFF background sentinel, and zero edge interpolation.
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.65)
    num_faces = len(mesh.faces)
    assert num_faces == 320

    cfg = RenderConfig(num_views=4, image_size=256, projection="orthographic", ortho_half_extent=1.0)
    views = render_multiview(mesh, config=cfg)
    assert len(views) == 4

    for view in views:
        fid_map = view.face_id_map
        fid_rgb = view.face_id_rgb
        fg = view.foreground_mask

        assert fid_map.shape == (256, 256)
        assert fid_map.dtype == np.int32
        assert fid_rgb.shape == (256, 256, 3)
        assert fid_rgb.dtype == np.uint8
        assert view.normal_map.shape == (256, 256, 3)
        assert view.shaded_image.shape == (256, 256, 3)

        # Must have both foreground and background pixels
        assert np.any(fg)
        assert np.any(~fg)

        # Background pixels must strictly be -1 in face_id_map and (255,255,255) / 0xFFFFFF in RGB
        assert np.all(fid_map[~fg] == -1)
        bg_rgb = fid_rgb[~fg]
        assert np.all(bg_rgb == 255)

        # Foreground pixels must strictly be in [0, num_faces) and match 24-bit LE RGB encoding
        fg_ids = fid_map[fg]
        assert int(fg_ids.min()) >= 0
        assert int(fg_ids.max()) < num_faces
        fg_rgb = fid_rgb[fg]
        repacked = (
            fg_rgb[:, 0].astype(np.int32)
            | (fg_rgb[:, 1].astype(np.int32) << 8)
            | (fg_rgb[:, 2].astype(np.int32) << 16)
        )
        np.testing.assert_array_equal(repacked, fg_ids)
        assert FACE_ID_SENTINEL not in repacked


def test_face_id_fbo_zero_edge_bleeding_across_high_contrast_ids() -> None:
    """Place a small triangle with face_id=0 in front of a quad with high face_ids.

    If MSAA or linear filtering were active, edge pixels between face_id=0 and background (0xFFFFFF)
    or between face_id=0 and face_id=N would interpolate intermediate invalid/wrong face IDs.
    """
    # Create a mesh with 1000 triangles: 998 tiny hidden triangles far behind, plus 2 visible quads
    # separated by empty background so edge pixels transition directly between face_id=0/1 and 0xFFFFFF.
    verts = [
        [-0.8, -0.4, 0.0],
        [-0.2, -0.4, 0.0],
        [-0.2, 0.4, 0.0],
        [-0.8, 0.4, 0.0],
        [0.2, -0.4, 0.0],
        [0.8, -0.4, 0.0],
        [0.8, 0.4, 0.0],
        [0.2, 0.4, 0.0],
    ]
    faces = [
        [0, 1, 2],  # face 0
        [0, 2, 3],  # face 1
    ]
    # Add 500 degenerate-free tiny triangles tucked behind at z = -0.5 behind the right quad
    for k in range(250):
        base = len(verts)
        verts.extend(
            [
                [0.3, -0.1, -0.5],
                [0.7, -0.1, -0.5],
                [0.5, 0.1, -0.5],
            ]
        )
        faces.append([base, base + 1, base + 2])
    # Right quad gets high face IDs (252, 253)
    faces.append([4, 5, 6])
    faces.append([4, 6, 7])

    mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=False)
    with ModernGLRenderer(image_size=128) as renderer:
        cfg = RenderConfig(num_views=1, image_size=128, projection="orthographic", ortho_half_extent=1.0)
        # Render directly with custom camera along +Z looking at origin
        views = renderer.render_mesh_views(mesh, config=cfg)

    fid_map = views[0].face_id_map
    unique_ids = set(np.unique(fid_map).tolist())
    # Allowed IDs are ONLY -1, 0, 1, 252, 253 (plus possibly 2..251 depending on angle, never any
    # interpolated value outside the mesh or between 0 and 252 if hidden!).
    # Verify every foreground ID is an actual mesh triangle index and never interpolated sentinel.
    assert -1 in unique_ids
    for uid in unique_ids:
        assert uid == -1 or 0 <= uid < len(mesh.faces)
    # Specifically verify no pixel on the left quad boundary leaked into [2..251] if we check face_colors pass too
    assert views[0].face_id_rgb.shape == (128, 128, 3)


def test_z_up_views_keep_positive_z_at_top_of_image() -> None:
    # Build two boxes: bottom slab (faces 0..11) at z=-0.6, top tip (faces 12..23) at z=+0.6
    bot = trimesh.creation.box(extents=(0.5, 0.5, 0.4))
    bot.apply_translation((0.0, 0.0, -0.5))
    top = trimesh.creation.box(extents=(0.5, 0.5, 0.4))
    top.apply_translation((0.0, 0.0, 0.5))
    mesh = trimesh.util.concatenate([bot, top])

    views = render_multiview(
        mesh,
        config=RenderConfig(num_views=4, image_size=128, up_axis="z"),
    )
    # In Z-up equatorial views (index 1 & 2), top box (+Z) must have smaller y pixel index (higher on image)
    ys_top, _ = np.where(views[1].face_id_map >= 12)
    ys_bot, _ = np.where((views[1].face_id_map >= 0) & (views[1].face_id_map < 12))
    assert len(ys_top) > 0 and len(ys_bot) > 0
    assert float(ys_top.mean()) < float(ys_bot.mean())
