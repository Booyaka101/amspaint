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
    matcher_backend="auto",
    lifter_backend="auto",
    style_prompt="",
    auto_symmetry=True,
    existing_segmentation=None,
    progress_cb=None,
) -> server_mod.PaintPipelineResult:
    """Fast deterministic mock for CPU API tests without GPU inference."""
    if progress_cb:
        progress_cb("render", 0.1, "Mock render")
        progress_cb("sam", 0.5, "Mock SAM")
        stage = "siglip" if matcher_backend == "siglip" else "vlm"
        progress_cb(stage, 0.8, "Mock VLM")

    mesh = bundle.full_mesh
    cz = mesh.triangles_center[:, 2]
    z_mid = float(np.median(cz))
    face_regions = (cz >= z_mid).astype(np.int32)
    raw_slots = face_regions.copy()
    # Inject small noisy slot-2 islands so island cleanup produces measurable swap savings
    raw_slots[::90] = min(2, len(rack.slots) - 1)

    if existing_segmentation is not None:
        seg = existing_segmentation
    else:
        regions = compute_region_metadata(bundle.proxy_mesh, [], face_regions[: len(bundle.proxy_mesh.faces)], 2)
        seg = SegmentationResult(
            face_regions=face_regions[: len(bundle.proxy_mesh.faces)],
            num_regions=2,
            regions=regions,
            view_label_maps=[],
            symmetric_pairs=[(0, 1)] if auto_symmetry else [],
            symmetry_score=0.92 if auto_symmetry else 0.0,
        )
    match_res = MatchResult(
        face_slots=raw_slots,
        region_slots={0: 0, 1: 1},
        region_scores={0: {0: 0.91, 1: 0.12}, 1: {0: 0.14, 1: 0.88}},
        region_reasons={0: "qwen3-vl: lower base", 1: "qwen3-vl: top cap"},
        active_slots=[0, 1],
        region_names={0: "lower base", 1: "top cap"},
        object_name="test widget",
        backend_used="siglip" if matcher_backend == "siglip" else "qwen_vl",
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
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert 'id="btn-mode-texture"' in root_resp.text
    assert 'id="btn-auto-spools"' in root_resp.text
    assert 'id="painter-engine-group"' in root_resp.text
    assert 'id="btn-recolorize"' in root_resp.text
    assert 'id="parts-list"' in root_resp.text
    assert 'id="lifter-backend-select"' in root_resp.text
    assert 'id="flush-matrix-section"' in root_resp.text
    assert 'id="slider-flush-multiplier"' in root_resp.text
    assert 'id="flush-metric-group"' in root_resp.text
    assert 'id="flush-matrix-grid"' in root_resp.text
    health = client.get("/api/health").json()
    assert "python_version" in health
    assert "vlm_ready" in health
    assert "available_lifters" in health
    assert set(health["available_lifters"].keys()) == {"sam2", "partfield", "p3sam"}
    assert all(isinstance(v, bool) for v in health["available_lifters"].values())
    assert "models" in health
    assert any("Qwen3-VL" in m["repo_id"] for m in health["models"])

    presets = client.get("/api/presets?slots=4").json()
    assert len(presets["presets"]) >= 40
    assert len(presets["default_rack"]["slots"]) == 4

    samples = client.get("/api/samples").json()["samples"]
    sample_names = {s["name"] for s in samples}
    assert {"3dbenchy.stl", "spot_cow.stl", "bob_duck.stl", "blub_goldfish.stl"}.issubset(sample_names)
    benchy_meta = next(s for s in samples if s["name"] == "3dbenchy.stl")
    assert benchy_meta["license"] == "CC0 1.0"
    assert len(benchy_meta["recommended_rack"]["slots"]) == 4

    # 2. Upload a custom STL
    box = trimesh.creation.box(extents=(12.0, 12.0, 12.0))
    box_bytes = box.export(file_type="stl")
    up_res = client.post(
        "/api/mesh/upload",
        files={"file": ("unit_box.stl", box_bytes, "application/octet-stream")},
    )
    assert up_res.status_code == 200
    assert up_res.json()["mesh_name"] == "unit_box.stl"

    # 3. Load sample mesh (uses recommended 4-spool rack by default)
    sample_res = client.post("/api/mesh/sample/3dbenchy.stl")
    assert sample_res.status_code == 200
    state = sample_res.json()
    sid = state["session_id"]
    n_faces = state["mesh_stats"]["cleaned_faces"]
    assert n_faces >= 20000
    assert state["rack"]["name"] == "3DBenchy AMS"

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

    # Binary face_slots + named region state + fast recolorize check + inspect_face
    fs_resp = client.get(f"/api/session/{sid}/face_slots")
    assert fs_resp.status_code == 200
    fs_hdr = np.frombuffer(fs_resp.content[:8], dtype=np.int32)
    assert int(fs_hdr[0]) == n_faces

    painted_state = client.get(f"/api/session/{sid}/state").json()
    assert painted_state["can_recolorize"] is True
    assert painted_state["object_name"] == "test widget"
    assert painted_state["painter_backend"] == "qwen_vl"
    assert any(r.get("part_name") == "lower base" for r in painted_state["regions"])
    assert all(0.0 <= r.get("area_pct", 0.0) <= 100.0 for r in painted_state["regions"])

    recolor_resp = client.post(
        f"/api/session/{sid}/paint",
        json={"num_views": 8, "recolorize_only": True, "style_prompt": "bright matte"},
    )
    assert recolor_resp.status_code == 200
    rc_job_id = recolor_resp.json()["job_id"]
    for _ in range(40):
        rc_job = client.get(f"/api/job/{rc_job_id}").json()
        if rc_job["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert rc_job["status"] == "done"

    insp = client.get(f"/api/session/{sid}/inspect_face/0").json()
    assert insp["region_id"] in (0, 1)
    assert insp["part_name"] in ("lower base", "top cap")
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

    # 6b. Smart Fill (crease angle flood fill) + Height Range + binary Undo/Redo (/slots)
    pre_snapshot = client.get(f"/api/session/{sid}/face_slots").content[8 : 8 + n_faces * 4]
    sf_res = client.post(
        f"/api/session/{sid}/smart_fill",
        json={"face_index": 0, "slot": 2, "crease_angle_deg": 35.0, "same_color_only": False},
    )
    assert sf_res.status_code == 200
    assert sf_res.json()["painted_count"] >= 1
    assert "layer_swap_profile" in sf_res.json()["swap_summary"]["after_stats"]

    hr_res = client.post(
        f"/api/session/{sid}/height_range",
        json={"z_min_mm": 0.0, "z_max_mm": 4.0, "slot": 1},
    )
    assert hr_res.status_code == 200
    assert hr_res.json()["painted_count"] >= 1

    restore_res = client.post(
        f"/api/session/{sid}/slots",
        content=pre_snapshot,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert restore_res.status_code == 200
    post_restore = client.get(f"/api/session/{sid}/face_slots").content[8 : 8 + n_faces * 4]
    assert post_restore == pre_snapshot

    # Re-apply slot 3 override so export check sees slot 3
    client.post(f"/api/session/{sid}/override", json={"region_id": 1, "slot": 3})

    # 6c. Spool usage breakdown, replace_slot merge, and custom flush grams
    opt_flush = client.post(
        f"/api/session/{sid}/optimize",
        json={"min_faces": 12, "min_area_mm2": 4.0, "slider": 0.5, "flush_grams_per_swap": 0.90},
    ).json()["swap_summary"]
    assert "spool_usage" in opt_flush
    assert len(opt_flush["spool_usage"]) == 4
    assert opt_flush["after_stats"]["flush_grams_per_swap"] == 0.90

    rep_res = client.post(
        f"/api/session/{sid}/replace_slot",
        json={"from_slot": 3, "to_slot": 2},
    )
    assert rep_res.status_code == 200
    assert rep_res.json()["replaced_count"] >= 1
    assert any(r["assigned_slot"] == 2 and r["reason"] == "manual merge" for r in rep_res.json()["regions"])
    usage_after = {u["slot_index"]: u["face_count"] for u in rep_res.json()["swap_summary"]["spool_usage"]}
    assert usage_after[3] == 0

    same_rep = client.post(
        f"/api/session/{sid}/replace_slot",
        json={"from_slot": 2, "to_slot": 2},
    )
    assert same_rep.status_code == 200
    assert same_rep.json()["replaced_count"] == 0
    assert "regions" in same_rep.json()

    # Restore slot 3 override for export roundtrip check below
    client.post(f"/api/session/{sid}/override", json={"region_id": 1, "slot": 3})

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
        files={"file": ("3dbenchy.amspaint", proj_resp.content, "application/json")},
    )
    assert reload_resp.status_code == 200
    assert reload_resp.json()["has_painted"] is True

    # 9. Rack presets save, list, and delete
    custom_rack = default_rack(4, name="Dragon AMS").to_dict()
    save_rack = client.post("/api/racks", json=custom_rack)
    assert save_rack.status_code == 200
    assert save_rack.json()["saved"] == "Dragon AMS"
    listed = client.get("/api/racks").json()["racks"]
    assert any(r["name"] == "Dragon AMS" for r in listed)
    del_rack = client.delete("/api/racks/Dragon%20AMS")
    assert del_rack.status_code == 200
    assert not any(r["name"] == "Dragon AMS" for r in client.get("/api/racks").json()["racks"])


def _wait_job(client: TestClient, job_id: str, max_polls: int = 80) -> dict:
    data = {}
    for _ in range(max_polls):
        data = client.get(f"/api/job/{job_id}").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.05)
    return data


def test_texture_mode_api_and_validation(tmp_path: Path, monkeypatch) -> None:
    app = server_mod.create_app(examples_dir=EXAMPLES_DIR, racks_path=tmp_path / "racks.json")
    client = TestClient(app)

    # 1. Untextured mesh rejects texture-only endpoints cleanly
    box = trimesh.creation.box(extents=(16.0, 16.0, 16.0))
    plain_resp = client.post(
        "/api/mesh/upload",
        files={"file": ("plain_box.stl", box.export(file_type="stl"), "application/octet-stream")},
    )
    assert plain_resp.status_code == 200
    plain_sid = plain_resp.json()["session_id"]
    assert plain_resp.json()["has_texture"] is False
    assert plain_resp.json()["paint_mode"] == "ai"

    assert client.post(f"/api/session/{plain_sid}/auto_spools", json={"num_spools": 4}).status_code == 400
    assert client.post(f"/api/session/{plain_sid}/paint", json={"mode": "texture"}).status_code == 400
    assert client.post(f"/api/session/{plain_sid}/paint", json={"mode": "ai", "auto_spools": 4}).status_code == 400
    assert client.post(
        f"/api/session/{plain_sid}/paint",
        json={"mode": "ai", "style_prompt": "x" * 501},
    ).status_code == 422

    # 2. Vertex-colored PLY enables Texture Mode and Auto-Pick Spools
    colored = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    vc = np.zeros((len(colored.vertices), 4), dtype=np.uint8)
    vc[:, 3] = 255
    top_mask = colored.vertices[:, 2] >= 0.0
    vc[top_mask, :3] = [220, 40, 40]
    vc[~top_mask, :3] = [20, 160, 80]
    colored.visual.vertex_colors = vc
    ply_bytes = colored.export(file_type="ply")

    tex_resp = client.post(
        "/api/mesh/upload",
        files={"file": ("two_tone.ply", ply_bytes, "application/octet-stream")},
    )
    assert tex_resp.status_code == 200
    tex_state = tex_resp.json()
    tex_sid = tex_state["session_id"]
    assert tex_state["has_texture"] is True
    assert tex_state["color_source_kind"] == "vertex_color"
    assert tex_state["paint_mode"] == "texture"

    pick_resp = client.post(f"/api/session/{tex_sid}/auto_spools", json={"num_spools": 4})
    assert pick_resp.status_code == 200
    assert pick_resp.json()["color_source_kind"] == "vertex_color"
    assert len(pick_resp.json()["rack"]["slots"]) == 4

    # recolorize_only is rejected in texture mode
    assert client.post(
        f"/api/session/{tex_sid}/paint",
        json={"mode": "texture", "recolorize_only": True},
    ).status_code == 400

    paint_resp = client.post(
        f"/api/session/{tex_sid}/paint",
        json={"mode": "texture", "subdivide_edges": True, "slider": 0.15},
    )
    assert paint_resp.status_code == 200
    assert paint_resp.json()["mode"] == "texture"
    done = _wait_job(client, paint_resp.json()["job_id"])
    assert done["status"] == "done"
    assert done["mode"] == "texture"

    st_after = client.get(f"/api/session/{tex_sid}/state").json()
    assert st_after["has_painted"] is True
    assert st_after["paint_mode"] == "texture"
    assert st_after["painter_backend"] == "texture"
    assert st_after["can_recolorize"] is False
    assert len(st_after["regions"]) >= 1

    # 3. Mirror symmetry override & recolorize_only reuse in AI mode
    captured: list[dict] = []

    def _capturing_fake(*args, **kwargs):
        captured.append(
            {
                "matcher_backend": kwargs.get("matcher_backend"),
                "lifter_backend": kwargs.get("lifter_backend"),
                "style_prompt": kwargs.get("style_prompt"),
                "auto_symmetry": kwargs.get("auto_symmetry"),
                "reused_seg": kwargs.get("existing_segmentation") is not None,
            }
        )
        return _fake_execute_paint_pipeline(*args, **kwargs)

    monkeypatch.setattr(server_mod, "execute_paint_pipeline", _capturing_fake)
    p1 = client.post(
        f"/api/session/{plain_sid}/paint",
        json={
            "mode": "ai",
            "matcher_backend": "auto",
            "lifter_backend": "partfield",
            "style_prompt": "  sleek matte  ",
            "auto_symmetry": True,
            "flush_multiplier": 0.75,
            "flush_metric": "cie76",
        },
    )
    assert p1.status_code == 200
    assert _wait_job(client, p1.json()["job_id"])["status"] == "done"
    assert captured[-1] == {
        "matcher_backend": "auto",
        "lifter_backend": "partfield",
        "style_prompt": "sleek matte",
        "auto_symmetry": True,
        "reused_seg": False,
    }
    p1_state = client.get(f"/api/session/{plain_sid}/state").json()
    assert p1_state["optimize_params"]["flush_multiplier"] == 0.75
    assert p1_state["optimize_params"]["flush_metric"] == "cie76"

    p2 = client.post(
        f"/api/session/{plain_sid}/paint",
        json={"mode": "auto", "recolorize_only": True, "auto_symmetry": True},
    )
    assert p2.status_code == 200
    assert _wait_job(client, p2.json()["job_id"])["status"] == "done"
    assert captured[-1]["reused_seg"] is True

    # Mirror symmetry overrides both region 0 and its paired region 1
    ov_sym = client.post(
        f"/api/session/{plain_sid}/override",
        json={"region_id": 0, "slot": 2, "mirror_symmetry": True},
    )
    assert ov_sym.status_code == 200
    reg_map = {r["region_id"]: r["assigned_slot"] for r in ov_sym.json()["regions"]}
    assert reg_map[0] == 2
    assert reg_map[1] == 2


def test_painted_3mf_upload_and_flush_matrix_api(tmp_path: Path) -> None:
    import json
    import zipfile

    from amspaint.export.bambu_3mf import export_bambu_3mf
    from amspaint.optimize.swap_planner import FlushVolumeConfig, compute_rack_flush_volumes
    from amspaint.presets.spools import parse_spools_spec

    app = server_mod.create_app(examples_dir=EXAMPLES_DIR, racks_path=tmp_path / "racks.json")
    client = TestClient(app)

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=15.0)
    face_slots = (np.arange(len(mesh.faces), dtype=np.int32) % 4)
    src_rack = parse_spools_spec("#000000:black:PLA;#FFFFFF:white:PLA;#C12E1F:red:PLA;#0056B8:blue:PLA")
    custom_mat = np.array(
        [
            [0.0, 640.0, 260.0, 210.0],
            [170.0, 0.0, 180.0, 190.0],
            [200.0, 510.0, 0.0, 240.0],
            [195.0, 480.0, 250.0, 0.0],
        ],
        dtype=np.float64,
    )
    painted_path = tmp_path / "painted_src.3mf"
    export_bambu_3mf(
        painted_path,
        mesh.vertices,
        mesh.faces,
        face_slots,
        rack=src_rack,
        model_name="painted_ico",
        flush_matrix_mm3=custom_mat,
    )

    # Upload painted .3mf alongside a conflicting ambient rack_json (mimicking Studio UI)
    conflicting_rack = default_rack(4, name="Wrong Rack").to_dict()
    up_res = client.post(
        "/api/mesh/upload",
        files={"file": ("painted_src.3mf", painted_path.read_bytes(), "application/octet-stream")},
        data={"rack_json": json.dumps(conflicting_rack)},
    )
    assert up_res.status_code == 200
    st = up_res.json()
    sid = st["session_id"]
    assert st["has_painted"] is True
    assert [s["color_hex"] for s in st["rack"]["slots"]] == [s.color_hex for s in src_rack.slots]
    summary = st["swap_summary"]
    for key in (
        "asymmetric_purge_mm3",
        "asymmetric_purge_grams",
        "flush_multiplier",
        "flush_metric",
        "flush_matrix",
        "flush_is_override",
        "swap_plan",
    ):
        assert key in summary
    assert summary["flush_is_override"] is True
    np.testing.assert_allclose(summary["flush_matrix"], custom_mat, atol=1e-5)

    # Binary face_slots match the imported painted .3mf 1:1
    fs_resp = client.get(f"/api/session/{sid}/face_slots")
    n = int(np.frombuffer(fs_resp.content[:8], dtype=np.int32)[0])
    loaded_slots = np.frombuffer(fs_resp.content[8 : 8 + n * 4], dtype=np.int32)
    np.testing.assert_array_equal(loaded_slots, face_slots)

    # GET flush_matrix returns imported matrix
    fm_get = client.get(f"/api/session/{sid}/flush_matrix")
    assert fm_get.status_code == 200
    assert fm_get.json()["is_override"] is True
    np.testing.assert_allclose(fm_get.json()["matrix_mm3"], custom_mat, atol=1e-5)

    # Invalid flush matrices must return HTTP 400
    bad_diag = custom_mat.copy()
    bad_diag[1, 1] = 15.0
    for bad_payload in (
        {"matrix": [[0.0, 100.0], [100.0, 0.0]]},
        {"matrix": [0.0, 100.0, 100.0, 0.0]},
        {"matrix": [[0.0, 100.0], [100.0]]},
        {"matrix": bad_diag.tolist()},
        {"matrix": [[0.0, -5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]},
        {"matrix": "not-a-matrix"},
    ):
        assert client.post(f"/api/session/{sid}/flush_matrix", json=bad_payload).status_code == 400

    # Multiplier scaling recomputes from rack and lowers purge volume
    fm_100 = client.post(
        f"/api/session/{sid}/flush_matrix",
        json={"reset_override": True, "multiplier": 1.0, "metric": "ciede2000"},
    )
    assert fm_100.status_code == 200
    assert fm_100.json()["is_override"] is False
    fm_070 = client.post(
        f"/api/session/{sid}/flush_matrix",
        json={"multiplier": 0.70},
    )
    assert fm_070.status_code == 200
    assert fm_070.json()["flush_multiplier"] == 0.70
    assert fm_070.json()["asymmetric_purge_mm3"] < fm_100.json()["asymmetric_purge_mm3"]

    # Optimize without flush params preserves 0.70x multiplier
    opt_res = client.post(
        f"/api/session/{sid}/optimize",
        json={"slider": 0.15, "min_faces": 0, "min_area_mm2": 0.0, "layer_height_mm": 0.20},
    )
    assert opt_res.status_code == 200
    assert opt_res.json()["swap_summary"]["flush_multiplier"] == 0.70

    # Metric toggle switches matrix values
    fm_cie76 = client.post(f"/api/session/{sid}/flush_matrix", json={"metric": "cie76"})
    assert fm_cie76.status_code == 200
    assert fm_cie76.json()["flush_metric"] == "cie76"

    # Export .3mf carries the exact active scaled matrix & vector
    expected_res = compute_rack_flush_volumes(
        src_rack, config=FlushVolumeConfig(metric="cie76", global_multiplier=0.70)
    )
    exp_resp = client.get(f"/api/session/{sid}/export.3mf")
    assert exp_resp.status_code == 200
    exp_path = tmp_path / "exported_070.3mf"
    exp_path.write_bytes(exp_resp.content)
    parsed_exp = read_bambu_3mf(exp_path, strict=True)
    assert parsed_exp.flush_volumes_matrix is not None
    np.testing.assert_allclose(parsed_exp.flush_volumes_matrix, expected_res.matrix_mm3, atol=1e-5)
    assert parsed_exp.flush_volumes_vector is not None
    np.testing.assert_allclose(parsed_exp.flush_volumes_vector, expected_res.vector_mm3, atol=1e-5)

    # Shrinking rack below max face_slot does not crash swap_summary or flush_matrix
    small_rack = {"name": "Two", "slots": src_rack.to_dict()["slots"][:2]}
    assert client.post(f"/api/session/{sid}/rack", json=small_rack).status_code == 200
    fm_small = client.get(f"/api/session/{sid}/flush_matrix")
    assert fm_small.status_code == 200
    assert len(fm_small.json()["matrix_mm3"]) == 2

    # Unpainted .3mf falls through cleanly with has_painted=False
    unpainted_path = tmp_path / "unpainted.3mf"
    mesh.export(unpainted_path)
    assert zipfile.is_zipfile(unpainted_path)
    unp_res = client.post(
        "/api/mesh/upload",
        files={"file": ("unpainted.3mf", unpainted_path.read_bytes(), "application/octet-stream")},
    )
    assert unp_res.status_code == 200
    assert unp_res.json()["has_painted"] is False
