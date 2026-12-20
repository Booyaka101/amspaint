"""Tests for v1.2.0 UV-texture, vertex-color, and multi-material AMS quantizer."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

import amspaint.server as server_mod
from amspaint.cli import app as cli_app
from amspaint.export.bambu_3mf import read_bambu_3mf
from amspaint.mesh.loader import load_and_prepare_mesh
from amspaint.optimize.swap_planner import SwapPlanner
from amspaint.presets.spools import parse_spools_spec
from amspaint.segment.texture_painter import (
    TexturePaintConfig,
    auto_pick_spools_for_bundle,
    ciede2000,
    paint_textured_mesh,
    srgb_to_lab,
)

runner = CliRunner()


# ---------------------------------------------------------------------------
# Synthetic Fixture Builders
# ---------------------------------------------------------------------------


def _make_subdivided_box_glb(
    out_glb: Path,
    texture_arr: np.ndarray,
    *,
    subdivisions: int = 2,
    size: float = 30.0,
) -> Path:
    """Create a watertight subdivided box GLB with continuous planar UVs on top/bottom/sides."""
    mesh = trimesh.creation.box(extents=(size, size, size))
    for _ in range(subdivisions):
        mesh = mesh.subdivide()

    # Map (x, y) normalized to [0, 1]^2 (clean continuous UVs, watertight 8+ verts)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    u = np.clip((verts[:, 0] + size * 0.5) / size, 0.0, 1.0)
    v = np.clip((verts[:, 1] + size * 0.5) / size, 0.0, 1.0)
    uv = np.column_stack((u, v))

    img = Image.fromarray(texture_arr.astype(np.uint8), mode="RGBA")
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img,
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    mesh.export(out_glb)
    return out_glb


def _make_checker_diagonal_texture(size: int = 128) -> np.ndarray:
    """Build a crisp RGBA texture with 2-color checkerboard halves plus a diagonal yellow stripe."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    ys, xs = np.mgrid[0:size, 0:size]
    # Note: image row 0 is v=1 (top), row size-1 is v=0 (bottom)
    u = (xs + 0.5) / size
    v = 1.0 - (ys + 0.5) / size

    # 2x2 red (#C12E1F) vs cobalt blue (#0056B8) checkerboard
    checker = ((u >= 0.5) ^ (v >= 0.5))
    arr[checker] = [193, 46, 31, 255]  # Bambu Red
    arr[~checker] = [0, 86, 184, 255]  # Bambu Cobalt Blue

    # Crisp diagonal yellow (#F4EE2A) stripe across u == v
    diag = np.abs(u - v) < 0.09
    arr[diag] = [244, 238, 42, 255]  # Bambu Yellow
    return arr


def _make_multimaterial_obj_mtl(base_dir: Path) -> Path:
    """Create a multi-material OBJ + MTL file with distinct red, blue, and green materials."""
    mtl_path = base_dir / "blocks.mtl"
    mtl_path.write_text(
        "newmtl mat_red\n"
        "Kd 0.757 0.180 0.122\n"
        "newmtl mat_blue\n"
        "Kd 0.000 0.337 0.722\n"
        "newmtl mat_green\n"
        "Kd 0.000 0.682 0.259\n",
        encoding="utf-8",
    )

    b1 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    b2 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    b2.apply_translation([14.0, 0.0, 0.0])
    b3 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    b3.apply_translation([28.0, 0.0, 0.0])

    lines = ["mtllib blocks.mtl"]
    v_offset = 1
    for mat_name, box in (("mat_red", b1), ("mat_blue", b2), ("mat_green", b3)):
        for vx, vy, vz in box.vertices:
            lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}")
        lines.append(f"usemtl {mat_name}")
        for f0, f1, f2 in box.faces:
            lines.append(f"f {f0 + v_offset} {f1 + v_offset} {f2 + v_offset}")
        v_offset += len(box.vertices)

    obj_path = base_dir / "blocks.obj"
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path


def _make_vertex_colored_ply(out_ply: Path) -> Path:
    """Create a watertight icosphere PLY colored red on z>=0 and cobalt blue on z<0."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=18.0)
    vc = np.zeros((len(sphere.vertices), 4), dtype=np.uint8)
    top = sphere.vertices[:, 2] >= 0.0
    vc[top] = [193, 46, 31, 255]  # Bambu Red
    vc[~top] = [0, 86, 184, 255]  # Bambu Cobalt Blue
    sphere.visual = trimesh.visual.ColorVisuals(mesh=sphere, vertex_colors=vc)
    sphere.export(out_ply)
    return out_ply


# ---------------------------------------------------------------------------
# Color Science & CPU Isolation Tests
# ---------------------------------------------------------------------------


def test_ciede2000_matches_sharma_reference_pairs() -> None:
    """Verify exact CIEDE2000 against Sharma, Wu, Dalal (2005) benchmark test pairs."""
    lab1 = np.array(
        [
            [50.0, 2.6772, -79.7751],
            [50.0, 3.1571, -77.2803],
            [50.0, 2.8361, -74.0200],
            [50.0, -1.3802, -84.2814],
            [50.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    lab2 = np.array(
        [
            [50.0, 0.0, -82.7485],
            [50.0, 0.0, -82.7485],
            [50.0, 0.0, -82.7485],
            [50.0, 0.0, -82.7485],
            [50.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    expected = np.array([2.0425, 2.8615, 3.4412, 1.0000, 0.0], dtype=np.float64)
    got = ciede2000(lab1, lab2)
    np.testing.assert_allclose(got, expected, atol=5e-4)

    # Symmetry check
    got_rev = ciede2000(lab2, lab1)
    np.testing.assert_allclose(got, got_rev, atol=1e-12)

    # sRGB pure white/black Lab sanity
    bw_lab = srgb_to_lab(np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8))
    assert bw_lab[0, 0] == pytest.approx(0.0, abs=1e-4)
    assert bw_lab[1, 0] == pytest.approx(100.0, abs=1e-4)


def test_texture_painter_does_not_import_torch_or_transformers() -> None:
    """Verify Texture Mode imports cleanly with zero PyTorch/CUDA/HF dependencies."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import amspaint.segment.texture_painter as tp; "
                "assert 'torch' not in sys.modules, 'torch unexpectedly imported'; "
                "assert 'transformers' not in sys.modules, 'transformers unexpectedly imported'; "
                "print('OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# Textured GLB: Preservation, Conformal Subdivision & Stair-Stepping Reduction
# ---------------------------------------------------------------------------


def test_textured_glb_recovery_and_conformal_subdivision(tmp_path: Path) -> None:
    tex = _make_checker_diagonal_texture(128)
    glb_path = _make_subdivided_box_glb(tmp_path / "checker_diag.glb", tex, subdivisions=2)

    # Even with repair_manifold=True, colored meshes must keep UVs/textures intact
    bundle = load_and_prepare_mesh(glb_path, repair_manifold=True)
    assert bundle.color_source.kind == "uv_texture"
    assert bundle.color_source.has_color
    assert bundle.color_source.uv is not None
    assert len(bundle.color_source.uv) == len(bundle.full_mesh.vertices)
    assert len(bundle.color_source.materials) == 1
    assert bundle.color_source.materials[0].image_rgba is not None
    assert not bundle.stats.manifold_repaired

    rack = parse_spools_spec("#C12E1F;#0056B8;#F4EE2A;#FFFFFF")

    res_nosub = paint_textured_mesh(
        bundle,
        rack,
        config=TexturePaintConfig(subdivide_edges=False),
    )
    res_sub = paint_textured_mesh(
        bundle,
        rack,
        config=TexturePaintConfig(subdivide_edges=True, max_subdivide_depth=2),
    )

    # All 3 true colors (red=0, blue=1, yellow=2) recovered, unused white (3) absent
    assert {0, 1, 2}.issubset(set(res_sub.active_slots))
    assert 3 not in set(res_sub.active_slots)

    # Conformal subdivision must increase faces along high-contrast boundaries and stay manifold/watertight
    assert res_sub.subdivided
    assert res_sub.final_faces > res_nosub.final_faces
    assert res_sub.mesh.is_watertight, "Conformal edge subdivision must preserve watertight manifoldness"

    # Measure true stair-stepping error on a dense 64x64 UV grid over the top face (z = +15):
    # project every grid point onto the top-face triangles and compare its painted slot against
    # the ground-truth texture pixel. Conformal edge subdivision must markedly reduce stair-stepping.
    def _top_face_grid_accuracy(mesh: trimesh.Trimesh, slots: np.ndarray) -> float:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        top_faces = np.flatnonzero(mesh.triangles_center[:, 2] > 14.9)
        tris_xy = verts[faces[top_faces]][:, :, :2]  # (T, 3, 2)
        top_slots = slots[top_faces]

        lin = np.linspace(-14.6, 14.6, 48)
        gx, gy = np.meshgrid(lin, lin)
        pts = np.column_stack((gx.ravel(), gy.ravel()))  # (P, 2)

        # Barycentric point-in-triangle test for all grid points against top triangles
        a = tris_xy[:, 0, :]
        v0 = tris_xy[:, 2, :] - a
        v1 = tris_xy[:, 1, :] - a
        dot00 = np.sum(v0 * v0, axis=1)
        dot01 = np.sum(v0 * v1, axis=1)
        dot11 = np.sum(v1 * v1, axis=1)
        inv_denom = 1.0 / np.maximum(dot00 * dot11 - dot01 * dot01, 1e-18)

        v2 = pts[:, None, :] - a[None, :, :]  # (P, T, 2)
        dot02 = np.sum(v2 * v0[None, :, :], axis=2)
        dot12 = np.sum(v2 * v1[None, :, :], axis=2)
        bu = (dot11[None, :] * dot02 - dot01[None, :] * dot12) * inv_denom[None, :]
        bv = (dot00[None, :] * dot12 - dot01[None, :] * dot02) * inv_denom[None, :]
        inside = (bu >= -1e-6) & (bv >= -1e-6) & (bu + bv <= 1.0 + 1e-6)
        hit_tri = np.argmax(inside, axis=1)
        pred = top_slots[hit_tri]

        pu = np.clip((pts[:, 0] + 15.0) / 30.0, 0.0, 1.0)
        pv = np.clip((pts[:, 1] + 15.0) / 30.0, 0.0, 1.0)
        gt = np.where(np.abs(pu - pv) < 0.09, 2, np.where((pu >= 0.5) ^ (pv >= 0.5), 0, 1))
        return float(np.mean(pred == gt))

    acc_nosub = _top_face_grid_accuracy(res_nosub.mesh, res_nosub.face_slots)
    acc_sub = _top_face_grid_accuracy(res_sub.mesh, res_sub.face_slots)
    assert acc_sub > 0.94, f"Expected >94% dense-grid accuracy after subdivision, got {acc_sub:.3f}"
    assert acc_sub > acc_nosub + 0.02, (
        f"Conformal subdivision must measurably reduce stair-stepping ({acc_sub:.4f} vs {acc_nosub:.4f})"
    )


def test_uv_seam_and_degenerate_face_alignment_preserved(tmp_path: Path) -> None:
    """Verify UV seams stay unmerged and UVs/material IDs remain aligned after face cleanup."""
    # Two adjacent triangles sharing 3D edge (1,2) with DIFFERENT UVs across the seam,
    # plus 1 degenerate face and 1 exact duplicate face.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [10.0, 0.0, 0.0],  # seam twin of v1
            [10.0, 10.0, 0.0],  # seam twin of v2
            [20.0, 10.0, 0.0],
        ],
        dtype=np.float64,
    )
    uv = np.array(
        [
            [0.1, 0.1],
            [0.3, 0.1],
            [0.3, 0.3],
            [0.7, 0.7],  # different UV on right side of seam!
            [0.7, 0.9],
            [0.9, 0.9],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 1, 2],  # duplicate
            [0, 0, 1],  # degenerate
            [3, 5, 4],
        ],
        dtype=np.int64,
    )
    tex = np.zeros((16, 16, 4), dtype=np.uint8)
    tex[:, :8] = [193, 46, 31, 255]  # u < 0.5 -> Red
    tex[:, 8:] = [0, 86, 184, 255]  # u >= 0.5 -> Blue
    img = Image.fromarray(tex, mode="RGBA")
    mesh = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(
            uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=img)
        ),
    )
    glb = tmp_path / "seam_dirty.glb"
    mesh.export(glb)

    bundle = load_and_prepare_mesh(glb)
    assert bundle.color_source.kind == "uv_texture"
    assert bundle.stats.cleaned_faces == 2
    assert bundle.stats.degenerate_faces_removed == 1
    assert bundle.stats.duplicate_faces_removed == 1
    # Seam vertices must stay unmerged (6 vertices kept, not collapsed to 4)
    assert len(bundle.full_mesh.vertices) == 6
    assert bundle.color_source.uv is not None
    assert len(bundle.color_source.uv) == 6
    assert bundle.color_source.face_material_ids is not None
    assert len(bundle.color_source.face_material_ids) == 2

    rack = parse_spools_spec("#C12E1F;#0056B8")
    res = paint_textured_mesh(bundle, rack, config=TexturePaintConfig(subdivide_edges=False))
    assert set(res.face_slots.tolist()) == {0, 1}


# ---------------------------------------------------------------------------
# Multi-Material OBJ+MTL, Multi-Material GLB, and Vertex-Colored PLY
# ---------------------------------------------------------------------------


def test_multimaterial_obj_mtl_color_recovery(tmp_path: Path) -> None:
    obj_path = _make_multimaterial_obj_mtl(tmp_path)
    bundle = load_and_prepare_mesh(obj_path)
    assert bundle.color_source.has_color
    assert bundle.color_source.kind == "face_color"
    assert bundle.color_source.face_colors is not None
    assert len(bundle.color_source.face_colors) == len(bundle.full_mesh.faces)

    rack = parse_spools_spec("#C12E1F;#0056B8;#00AE42;#FFFFFF")
    res = paint_textured_mesh(bundle, rack, config=TexturePaintConfig(subdivide_edges=False))
    assert set(res.active_slots) == {0, 1, 2}

    # Each box has 12 triangles -> exact 12 triangles per color
    counts = np.bincount(res.face_slots, minlength=4)
    assert counts[0] == 12
    assert counts[1] == 12
    assert counts[2] == 12
    assert counts[3] == 0


def test_multimaterial_glb_scene_with_pbr_base_color_factor(tmp_path: Path) -> None:
    """Multi-material glTF scene mixing a textured submesh and a PBR baseColorFactor submesh."""
    sc = trimesh.Scene()
    b1 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    uv1 = np.column_stack(((b1.vertices[:, 0] + 5.0) / 10.0, (b1.vertices[:, 1] + 5.0) / 10.0))
    img = Image.fromarray(np.full((8, 8, 4), [0, 174, 66, 255], dtype=np.uint8), mode="RGBA")
    b1.visual = trimesh.visual.TextureVisuals(
        uv=uv1,
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=img, baseColorFactor=[1.0, 1.0, 1.0, 1.0]
        ),
    )

    b2 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    b2.apply_translation([18.0, 0.0, 0.0])
    b2.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(b2.vertices), 2), dtype=np.float64),
        material=trimesh.visual.material.PBRMaterial(baseColorFactor=[193, 46, 31, 255]),
    )
    sc.add_geometry(b1, node_name="green_tex")
    sc.add_geometry(b2, node_name="red_pbr")
    glb = tmp_path / "multi_pbr.glb"
    sc.export(glb)

    bundle = load_and_prepare_mesh(glb)
    assert bundle.color_source.kind == "uv_texture"
    assert len(bundle.color_source.materials) == 2
    assert bundle.color_source.face_material_ids is not None
    assert set(np.unique(bundle.color_source.face_material_ids).tolist()) == {0, 1}

    rack = parse_spools_spec("#00AE42;#C12E1F;#FFFFFF")
    res = paint_textured_mesh(bundle, rack, config=TexturePaintConfig(subdivide_edges=False))
    counts = np.bincount(res.face_slots, minlength=3)
    assert counts[0] == 12
    assert counts[1] == 12
    assert counts[2] == 0


def test_vertex_colored_ply_recovery(tmp_path: Path) -> None:
    ply_path = _make_vertex_colored_ply(tmp_path / "bicolor.ply")
    bundle = load_and_prepare_mesh(ply_path)
    assert bundle.color_source.kind == "vertex_color"
    assert bundle.color_source.vertex_colors is not None
    assert len(bundle.color_source.vertex_colors) == len(bundle.full_mesh.vertices)

    rack = parse_spools_spec("#C12E1F;#0056B8;#FFFFFF")
    res = paint_textured_mesh(bundle, rack, config=TexturePaintConfig(subdivide_edges=True))
    assert res.mesh.is_watertight
    assert set(res.active_slots) == {0, 1}

    # Faces clearly above z=2 must be red (0), clearly below z=-2 must be blue (1)
    cz = res.mesh.triangles_center[:, 2]
    assert np.all(res.face_slots[cz > 2.0] == 0)
    assert np.all(res.face_slots[cz < -2.0] == 1)


# ---------------------------------------------------------------------------
# Auto-Pick Spools (Lab k-means++ -> Distinct Bambu Presets)
# ---------------------------------------------------------------------------


def test_auto_spools_selects_distinct_bambu_presets(tmp_path: Path) -> None:
    # 4 quadrants matching Bambu Red, Cobalt Blue, Bambu Green, Yellow
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[:32, :32] = [193, 46, 31, 255]  # Red (#C12E1F)
    arr[:32, 32:] = [0, 86, 184, 255]  # Cobalt Blue (#0056B8)
    arr[32:, :32] = [0, 174, 66, 255]  # Bambu Green (#00AE42)
    arr[32:, 32:] = [244, 238, 42, 255]  # Yellow (#F4EE2A)
    glb = _make_subdivided_box_glb(tmp_path / "quad4.glb", arr, subdivisions=2)

    bundle = load_and_prepare_mesh(glb)
    rack1 = auto_pick_spools_for_bundle(bundle, num_spools=4)
    rack2 = auto_pick_spools_for_bundle(bundle, num_spools=4)

    # Deterministic and distinct preset IDs & hex colors
    assert len(rack1.slots) == 4
    assert [s.preset_id for s in rack1.slots] == [s.preset_id for s in rack2.slots]
    assert len({s.preset_id for s in rack1.slots}) == 4
    assert len({s.color_hex for s in rack1.slots}) == 4
    assert all(s.filament_type == "PLA" for s in rack1.slots)
    assert set(rack1.colors_hex) == {"#C12E1F", "#0056B8", "#00AE42", "#F4EE2A"}


# ---------------------------------------------------------------------------
# Swap Planner Micro-Island Reduction on Textured Mesh
# ---------------------------------------------------------------------------


def test_swap_planner_reduces_micro_islands_on_textured_mesh(tmp_path: Path) -> None:
    # Mostly red texture with scattered small yellow patches (micro-islands across Z layers)
    arr = np.full((128, 128, 4), [193, 46, 31, 255], dtype=np.uint8)
    # Add a large solid blue stripe at the top so blue is a real color, plus small isolated yellow patches
    arr[:24, :] = [0, 86, 184, 255]
    for y, x in ((36, 20), (54, 62), (72, 92), (90, 28), (106, 76)):
        arr[y : y + 12, x : x + 12] = [244, 238, 42, 255]

    # Build a vertical dense box with Z-varying UVs so yellow micro-patches span many Z layers
    box = trimesh.creation.box(extents=(20.0, 20.0, 40.0))
    for _ in range(3):
        box = box.subdivide()
    verts = np.asarray(box.vertices, dtype=np.float64)
    u = np.clip((verts[:, 0] + 10.0) / 20.0, 0.0, 1.0)
    v = np.clip((verts[:, 2] + 20.0) / 40.0, 0.0, 1.0)
    img = Image.fromarray(arr, mode="RGBA")
    box.visual = trimesh.visual.TextureVisuals(
        uv=np.column_stack((u, v)),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=img),
    )
    glb = tmp_path / "speckled.glb"
    box.export(glb)

    bundle = load_and_prepare_mesh(glb)
    rack = parse_spools_spec("#C12E1F;#0056B8;#F4EE2A")
    res = paint_textured_mesh(bundle, rack, config=TexturePaintConfig(subdivide_edges=True))

    planner = SwapPlanner(
        vertices=np.asarray(res.mesh.vertices, dtype=np.float64),
        faces=np.asarray(res.mesh.faces, dtype=np.int64),
        face_slots=res.face_slots,
        layer_height_mm=0.20,
    )
    opt = planner.merge_small_islands(min_faces=24, min_area_mm2=12.0, target_swaps_slider=0.5)
    assert opt.merged_island_count >= 1
    assert opt.after_swaps < opt.before_swaps
    assert opt.purge_grams_saved > 0.0


# ---------------------------------------------------------------------------
# FastAPI Upload + Auto-Pick Spools + Texture Paint Endpoint + 3MF Export
# ---------------------------------------------------------------------------


def test_server_texture_upload_auto_spools_paint_and_export(tmp_path: Path) -> None:
    app = server_mod.create_app(racks_path=tmp_path / "racks.json")
    client = TestClient(app)

    # Plain STL must report has_texture=False, color_source_kind='none'
    stl_bytes = trimesh.creation.box(extents=(10.0, 10.0, 10.0)).export(file_type="stl")
    stl_resp = client.post(
        "/api/mesh/upload",
        files={"file": ("plain.stl", stl_bytes, "application/octet-stream")},
    )
    assert stl_resp.status_code == 200
    stl_state = stl_resp.json()
    assert stl_state["has_texture"] is False
    assert stl_state["color_source_kind"] == "none"

    # Auto-spools on untextured mesh must return 400
    bad_auto = client.post(f"/api/session/{stl_state['session_id']}/auto_spools", json={"num_spools": 4})
    assert bad_auto.status_code == 400

    # Upload textured GLB
    tex = _make_checker_diagonal_texture(128)
    glb_path = _make_subdivided_box_glb(tmp_path / "figurine.glb", tex, subdivisions=2)
    up_resp = client.post(
        "/api/mesh/upload",
        files={"file": ("figurine.glb", glb_path.read_bytes(), "model/gltf-binary")},
    )
    assert up_resp.status_code == 200
    state = up_resp.json()
    sid = state["session_id"]
    assert state["has_texture"] is True
    assert state["color_source_kind"] == "uv_texture"
    assert state["paint_mode"] == "texture"
    initial_faces = state["mesh_stats"]["cleaned_faces"]

    # Auto-Pick Spools endpoint
    ap_resp = client.post(f"/api/session/{sid}/auto_spools", json={"num_spools": 4})
    assert ap_resp.status_code == 200
    picked_rack = ap_resp.json()["rack"]
    assert len(picked_rack["slots"]) == 4
    picked_hexes = {s["color_hex"] for s in picked_rack["slots"]}
    assert {"#C12E1F", "#0056B8", "#F4EE2A"}.issubset(picked_hexes)

    # Run real CPU Texture Quantize job via /paint (no monkeypatching needed!)
    paint_resp = client.post(
        f"/api/session/{sid}/paint",
        json={
            "mode": "texture",
            "subdivide_edges": True,
            "layer_height_mm": 0.20,
            "min_faces": 4,
            "min_area_mm2": 1.0,
            "slider": 0.2,
        },
    )
    assert paint_resp.status_code == 200
    assert paint_resp.json()["mode"] == "texture"
    job_id = paint_resp.json()["job_id"]

    job_data = {}
    for _ in range(80):
        job_data = client.get(f"/api/job/{job_id}").json()
        if job_data["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job_data["status"] == "done", job_data

    # SSE event stream replay includes done event
    sse_resp = client.get(f"/api/job/{job_id}/events")
    assert sse_resp.status_code == 200
    assert '"status": "done"' in sse_resp.text

    # State reflects subdivided face count and painted state
    after_state = client.get(f"/api/session/{sid}/state").json()
    assert after_state["has_painted"] is True
    final_faces = after_state["mesh_stats"]["cleaned_faces"]
    assert final_faces > initial_faces
    assert after_state["mesh_stats"]["is_watertight"] is True

    # Binary geometry matches updated subdivided face count
    geom_resp = client.get(f"/api/session/{sid}/geometry")
    assert geom_resp.status_code == 200
    hdr = np.frombuffer(geom_resp.content[:16], dtype=np.int32)
    assert int(hdr[1]) == final_faces

    # Export .3mf and verify strict round-trip
    dl = client.get(f"/api/session/{sid}/export.3mf")
    assert dl.status_code == 200
    out_3mf = tmp_path / "studio_tex.3mf"
    out_3mf.write_bytes(dl.content)
    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert len(parsed.faces) == final_faces
    assert len(set(parsed.face_slots.tolist())) >= 3


# ---------------------------------------------------------------------------
# CLI Worked Example & inspect-3mf Round-Trip
# ---------------------------------------------------------------------------


def test_cli_texture_mode_worked_example_and_inspect_3mf(tmp_path: Path) -> None:
    tex = _make_checker_diagonal_texture(128)
    glb_path = _make_subdivided_box_glb(tmp_path / "figurine.glb", tex, subdivisions=2)
    out_3mf = tmp_path / "figurine_ams.3mf"

    res = runner.invoke(
        cli_app,
        [
            "paint",
            str(glb_path),
            "--mode",
            "texture",
            "--auto-spools",
            "4",
            "--subdivide-edges",
            "--out",
            str(out_3mf),
        ],
    )
    assert res.exit_code == 0, res.stdout + "\n" + res.stderr
    assert "Summary: [texture]" in res.stdout
    assert out_3mf.exists()

    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert len(parsed.rack.slots) == 4
    assert len(set(parsed.face_slots.tolist())) >= 3

    # inspect-3mf validates the exported file cleanly
    insp = runner.invoke(cli_app, ["inspect-3mf", str(out_3mf)])
    assert insp.exit_code == 0, insp.stdout + "\n" + insp.stderr
    assert "Bambu schema: True" in insp.stdout
    assert "Swap Estimate" in insp.stdout

    # --mode auto on textured GLB without prompts must also choose CPU texture mode cleanly
    out_auto = tmp_path / "figurine_auto.3mf"
    res_auto = runner.invoke(
        cli_app,
        ["paint", str(glb_path), "--mode", "auto", "--no-subdivide-edges", "--out", str(out_auto)],
    )
    assert res_auto.exit_code == 0, res_auto.stdout + "\n" + res_auto.stderr
    assert "Summary: [texture]" in res_auto.stdout
    assert out_auto.exists()

    # --mode texture on untextured STL must fail cleanly with helpful message
    stl_path = tmp_path / "plain.stl"
    trimesh.creation.box(extents=(10.0, 10.0, 10.0)).export(stl_path)
    res_bad = runner.invoke(cli_app, ["paint", str(stl_path), "--mode", "texture"])
    assert res_bad.exit_code != 0
