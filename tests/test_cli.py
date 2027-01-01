"""Tests for amspaint.cli (doctor, inspect-3mf, and real RTX 4090 end-to-end paint)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from typer.testing import CliRunner

from amspaint import __version__
from amspaint.cli import app
from amspaint.export.bambu_3mf import export_bambu_3mf, read_bambu_3mf
from amspaint.presets.spools import default_rack

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
runner = CliRunner()


def test_cli_version_and_doctor() -> None:
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.stdout

    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    assert f"AMSPaint: {__version__}" in res_doc.stdout
    assert "ModernGL:" in res_doc.stdout
    assert "HF_HOME:" in res_doc.stdout
    assert "Lifters:" in res_doc.stdout


def test_cli_inspect_3mf(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=12.0)
    slots = np.arange(len(mesh.faces), dtype=np.int32) % 4
    out_3mf = tmp_path / "fixture.3mf"
    export_bambu_3mf(out_3mf, mesh.vertices, mesh.faces, slots, rack=default_rack(4), model_name="ico")

    res = runner.invoke(app, ["inspect-3mf", str(out_3mf)])
    assert res.exit_code == 0
    assert "Bambu schema: True" in res.stdout
    assert "Swap Estimate" in res.stdout
    assert "Flush Matrix (embedded, 4x4)" in res.stdout
    assert "Held-Karp Purge" in res.stdout
    assert "A1" in res.stdout

    res_override = runner.invoke(
        app,
        ["inspect-3mf", str(out_3mf), "--flush-multiplier", "0.7", "--flush-metric", "cie76"],
    )
    assert res_override.exit_code == 0
    assert "computed 0.70x CIE76" in res_override.stdout


def test_cli_paint_rejects_invalid_engine_and_mode(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=10.0)
    stl_path = tmp_path / "ico.stl"
    mesh.export(stl_path)

    bad_mode = runner.invoke(app, ["paint", str(stl_path), "--mode", "bogus"])
    assert bad_mode.exit_code == 1
    assert "Invalid --mode" in bad_mode.output

    bad_engine = runner.invoke(app, ["paint", str(stl_path), "--engine", "bogus"])
    assert bad_engine.exit_code == 1
    assert "Invalid --engine" in bad_engine.output

    bad_lifter = runner.invoke(app, ["paint", str(stl_path), "--lifter", "bogus"])
    assert bad_lifter.exit_code == 1
    assert "Invalid --lifter" in bad_lifter.output

    bad_metric = runner.invoke(app, ["paint", str(stl_path), "--flush-metric", "bogus"])
    assert bad_metric.exit_code == 1
    assert "Invalid --flush-metric" in bad_metric.output


def test_cli_optimize_3mf_roundtrip_and_texture_flush_flags(tmp_path: Path) -> None:
    from amspaint.optimize.swap_planner import FlushVolumeConfig, compute_rack_flush_volumes
    from amspaint.presets.spools import parse_spools_spec

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=18.0)
    cz = mesh.triangles_center[:, 2]
    slots = (cz >= float(np.median(cz))).astype(np.int32)
    # Inject small single-face micro-islands across slots 2 and 3
    slots[::25] = 2
    slots[7::35] = 3
    rack = parse_spools_spec("#000000:black:PLA;#FFFFFF:white:PLA;#C12E1F:red:PLA;#F4EE2A:yellow:PLA")

    src_3mf = tmp_path / "painted_ico.3mf"
    out_3mf = tmp_path / "ico_opt.3mf"
    export_bambu_3mf(src_3mf, mesh.vertices, mesh.faces, slots, rack=rack, model_name="painted_ico")

    res = runner.invoke(
        app,
        [
            "optimize-3mf",
            str(src_3mf),
            "--slider",
            "0.25",
            "--flush-multiplier",
            "0.70",
            "--out",
            str(out_3mf),
        ],
    )
    assert res.exit_code == 0, res.stdout + "\n" + res.stderr
    assert f"Loaded painted 3MF (4 spools, {len(mesh.faces):,} faces)" in res.stdout
    assert "Held-Karp Purge (0.70x CIEDE2000)" in res.stdout
    assert "mm^3" in res.stdout
    assert out_3mf.exists()

    expected = compute_rack_flush_volumes(
        rack, config=FlushVolumeConfig(metric="ciede2000", global_multiplier=0.70)
    )
    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert len(parsed.faces) == len(mesh.faces)
    assert parsed.flush_volumes_matrix is not None
    assert parsed.flush_volumes_vector is not None
    np.testing.assert_allclose(parsed.flush_volumes_matrix, expected.matrix_mm3, atol=1e-5)
    np.testing.assert_allclose(parsed.flush_volumes_vector, expected.vector_mm3, atol=1e-5)

    # Validation errors exit 1 cleanly
    bad_metric = runner.invoke(app, ["optimize-3mf", str(src_3mf), "--flush-metric", "delta_bad"])
    assert bad_metric.exit_code == 1
    assert "Invalid --flush-metric" in bad_metric.output
    missing = runner.invoke(app, ["optimize-3mf", str(tmp_path / "missing.3mf")])
    assert missing.exit_code == 1

    # CLI paint in CPU texture mode writes scaled flush matrix
    ply_mesh = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    vc = np.zeros((len(ply_mesh.vertices), 4), dtype=np.uint8)
    vc[:, 3] = 255
    vc[ply_mesh.vertices[:, 2] >= 0.0, :3] = [200, 30, 30]
    vc[ply_mesh.vertices[:, 2] < 0.0, :3] = [245, 245, 245]
    ply_mesh.visual.vertex_colors = vc
    ply_path = tmp_path / "two_tone.ply"
    ply_mesh.export(ply_path)

    tex_out = tmp_path / "two_tone_opt.3mf"
    tex_res = runner.invoke(
        app,
        [
            "paint",
            str(ply_path),
            "--mode",
            "texture",
            "--auto-spools",
            "4",
            "--flush-multiplier",
            "0.70",
            "--flush-metric",
            "cie76",
            "--out",
            str(tex_out),
        ],
    )
    assert tex_res.exit_code == 0, tex_res.stdout + "\n" + tex_res.stderr
    assert "Held-Karp" in tex_res.stdout
    assert "0.70x CIE76" in tex_res.stdout
    tex_parsed = read_bambu_3mf(tex_out, strict=True)
    tex_expected = compute_rack_flush_volumes(
        tex_parsed.rack, config=FlushVolumeConfig(metric="cie76", global_multiplier=0.70)
    )
    assert tex_parsed.flush_volumes_matrix is not None
    np.testing.assert_allclose(tex_parsed.flush_volumes_matrix, tex_expected.matrix_mm3, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RTX 4090 GPU required for E2E paint test")
def test_cli_real_gpu_paint_3dbenchy_end_to_end(tmp_path: Path) -> None:
    os.environ.setdefault("HF_HOME", r"D:\hf-cache")
    benchy_stl = EXAMPLES_DIR / "3dbenchy.stl"
    out_3mf = tmp_path / "3dbenchy_painted.3mf"

    t0 = time.perf_counter()
    res = runner.invoke(
        app,
        [
            "paint",
            str(benchy_stl),
            "--spools",
            "#C12E1F:hull and lower boat body;#FFFFFF:cabin walls deck and portholes;#1E1E1E:roof chimney wheelhouse and frame;#F4A925:bow trim box and accents",
            "--out",
            str(out_3mf),
            "--layer-height",
            "0.20",
            "--min-island-faces",
            "12",
            "--slider",
            "0.5",
            "--views",
            "12",
            "--preview",
        ],
    )
    elapsed = time.perf_counter() - t0
    assert res.exit_code == 0, res.stdout + "\n" + res.stderr
    assert out_3mf.exists()
    assert out_3mf.with_name("3dbenchy_painted_preview.png").exists()
    assert "Summary:" in res.stdout
    assert elapsed < 90.0

    # Verify exported .3mf round-trip and distinct spools assigned
    from amspaint.mesh.loader import load_and_prepare_mesh

    expected_faces = load_and_prepare_mesh(benchy_stl).stats.cleaned_faces
    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert len(parsed.faces) == expected_faces
    assert len(parsed.faces) >= 20000
    used_slots = set(parsed.face_slots.tolist())
    assert len(used_slots) >= 2, f"Expected >=2 distinct spools on 3dbenchy, got {used_slots}"

    # Verify inspect-3mf succeeds on the real GPU-painted output
    insp = runner.invoke(app, ["inspect-3mf", str(out_3mf)])
    assert insp.exit_code == 0
    assert "Bambu schema: True" in insp.stdout
