"""Tests for amspaint.server FastAPI studio endpoints via TestClient."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import trimesh
from fastapi.testclient import TestClient

import amspaint.server as server_mod
from amspaint.export.bambu_3mf import read_bambu_3mf
from amspaint.optimize.swap_planner import SwapPlanner
from amspaint.presets.spools import default_rack
from amspaint.segment.sam_lifter import SegmentationResult, compute_region_metadata
from amspaint.segment.siglip_matcher import MatchResult

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _fake_execute_paint_pipeline(
    bundle,
    rack,
    *,
    num_views=16,
    image_size=1024,
    layer_height_mm=0.20,
    min_faces=12,
    min_area_mm2=4.0,
    slider=0.5,
    flush_grams_per_swap=0.45,
    progress_cb=None,
) -> server_mod.PaintPipelineResult:
    """Fast deterministic mock for CPU API tests without GPU inference."""
    if progress_cb:
        progress_cb("render", 0.1, "Mock render")
        progress_cb("sam", 0.5, "Mock SAM")
        progress_cb("siglip", 0.8, "Mock SigLIP")

    mesh = bundle.full_mesh
    cz = mesh.triangles_center[:, 2]
    z_mid = float(np.median(cz))
    face_regions = (cz >= z_mid).astype(np.int32)
    raw_slots = face_regions.copy()
    # Inject small noisy slot-2 islands so island cleanup produces measurable swap savings
    raw_slots[::90] = min(2, len(rack.slots) - 1)

    regions = compute_region_metadata(bundle.proxy_mesh, [], face_regions[: len(bundle.proxy_mesh.faces)], 2)
    seg = SegmentationResult(
        face_regions=face_regions[: len(bundle.proxy_mesh.faces)],
        num_regions=2,
        regions=regions,
        view_label_maps=[],
    )
    match_res = MatchResult(
        face_slots=raw_slots,
        region_slots={0: 0, 1: 1},
        region_scores={0: {0: 0.91, 1: 0.12}, 1: {0: 0.14, 1: 0.88}},
        region_reasons={0: "siglip", 1: "siglip"},
        active_slots=[0, 1],
    )
    planner = SwapPlanner(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        face_slots=raw_slots,
        layer_height_mm=layer_height_mm,
        flush_grams_per_swap=flush_grams_per_swap,
    )
    opt = planner.merge_small_islands(
        min_faces=min_faces,
        min_area_mm2=min_area_mm2,
        target_swaps_slider=slider,
        face_slots=raw_slots,
    )
    if progress_cb:
        progress_cb("optimize", 1.0, "Mock done")
    return server_mod.PaintPipelineResult(
        bundle=bundle,
        segmentation=seg,
        match_result=match_res,
        full_face_regions=face_regions,
        raw_face_slots=raw_slots,
        optimization=opt,
        planner=planner,
        elapsed_s=0.05,
    )


def test_server_full_workflow_and_endpoints(tmp_path: Path, monkeypatch) -> None:
    racks_file = tmp_path / "racks.json"
    app = server_mod.create_app(examples_dir=EXAMPLES_DIR, racks_path=racks_file)
    client = TestClient(app)

    # 1. Root UI, health, presets, and samples
    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert "python_version" in health
    assert "models" in health

    presets = client.get("/api/presets?slots=4").json()
    assert len(presets["presets"]) >= 40
    assert len(presets["default_rack"]["slots"]) == 4

    samples = client.get("/api/samples").json()["samples"]
    sample_names = {s["name"] for s in samples}
    assert {"cube_sphere.stl", "mech_bust.stl", "dragon_stylized.stl"}.issubset(sample_names)

    # 2. Upload a custom STL
    box = trimesh.creation.box(extents=(12.0, 12.0, 12.0))
    box_bytes = box.export(file_type="stl")
    up_res = client.post(
        "/api/mesh/upload",
        files={"file": ("unit_box.stl", box_bytes, "application/octet-stream")},
    )
    assert up_res.status_code == 200
    assert up_res.json()["mesh_name"] == "unit_box.stl"

    # 3. Load sample mesh
    sample_res = client.post("/api/mesh/sample/cube_sphere.stl")
    assert sample_res.status_code == 200
    state = sample_res.json()
    sid = state["session_id"]
    n_faces = state["mesh_stats"]["cleaned_faces"]
    assert n_faces > 5000

    # Binary geometry stream
    geom_resp = client.get(f"/api/session/{sid}/geometry")
    assert geom_resp.status_code == 200
    hdr = np.frombuffer(geom_resp.content[:16], dtype=np.int32)
    assert int(hdr[1]) == n_faces

    # 4. Run paint job (monkeypatched fast pipeline for CI)
    monkeypatch.setattr(server_mod, "execute_paint_pipeline", _fake_execute_paint_pipeline)
    paint_resp = client.post(
        f"/api/session/{sid}/paint",
        json={"num_views": 8, "layer_height_mm": 0.20, "min_faces": 12, "slider": 0.5},
    )
    assert paint_resp.status_code == 200
    job_id = paint_resp.json()["job_id"]

    job_data = {}
    for _ in range(40):
        job_data = client.get(f"/api/job/{job_id}").json()
        if job_data["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job_data["status"] == "done"

    # Binary face_slots + inspect_face
    fs_resp = client.get(f"/api/session/{sid}/face_slots")
    assert fs_resp.status_code == 200
    fs_hdr = np.frombuffer(fs_resp.content[:8], dtype=np.int32)
    assert int(fs_hdr[0]) == n_faces

    insp = client.get(f"/api/session/{sid}/inspect_face/0").json()
    assert insp["region_id"] in (0, 1)
    assert insp["scores"] is not None

    # 5. Live island-slider re-optimization
    opt_low = client.post(
        f"/api/session/{sid}/optimize",
        json={"min_faces": 0, "min_area_mm2": 0.0, "slider": 0.0, "layer_height_mm": 0.20},
    ).json()["swap_summary"]
    opt_high = client.post(
        f"/api/session/{sid}/optimize",
        json={"min_faces": 20, "min_area_mm2": 10.0, "slider": 0.8, "layer_height_mm": 0.20},
    ).json()["swap_summary"]
    assert opt_high["after_swaps"] < opt_low["after_swaps"]

    # 6. Manual region override
    ov_res = client.post(
        f"/api/session/{sid}/override",
        json={"region_id": 1, "slot": 3},
    )
    assert ov_res.status_code == 200
    regions = {r["region_id"]: r for r in ov_res.json()["regions"]}
    assert regions[1]["assigned_slot"] == 3
    assert regions[1]["reason"] == "manual override"

    # 7. Export .3mf and verify round-trip
    dl_3mf = client.get(f"/api/session/{sid}/export.3mf")
    assert dl_3mf.status_code == 200
    out_3mf = tmp_path / "downloaded.3mf"
    out_3mf.write_bytes(dl_3mf.content)
    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert len(parsed.faces) == n_faces
    assert 3 in set(parsed.face_slots.tolist())

    # 8. Export & re-load .amspaint project
    proj_resp = client.get(f"/api/session/{sid}/project.amspaint")
    assert proj_resp.status_code == 200
    reload_resp = client.post(
        "/api/project/load",
        files={"file": ("cube_sphere.amspaint", proj_resp.content, "application/json")},
    )
    assert reload_resp.status_code == 200
    assert reload_resp.json()["has_painted"] is True

    # 9. Rack presets save & list
    custom_rack = default_rack(4, name="Dragon AMS").to_dict()
    save_rack = client.post("/api/racks", json=custom_rack)
    assert save_rack.status_code == 200
    assert save_rack.json()["saved"] == "Dragon AMS"
    listed = client.get("/api/racks").json()["racks"]
    assert any(r["name"] == "Dragon AMS" for r in listed)
