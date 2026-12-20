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


def test_cli_inspect_3mf(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=12.0)
    slots = np.arange(len(mesh.faces), dtype=np.int32) % 4
    out_3mf = tmp_path / "fixture.3mf"
    export_bambu_3mf(out_3mf, mesh.vertices, mesh.faces, slots, rack=default_rack(4), model_name="ico")

    res = runner.invoke(app, ["inspect-3mf", str(out_3mf)])
    assert res.exit_code == 0
    assert "Bambu schema: True" in res.stdout
    assert "Swap Estimate" in res.stdout
    assert "A1" in res.stdout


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
