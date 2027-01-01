"""Tests for amspaint.export.bambu_3mf and project_io (16-slot round-trip & OPC validation)."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from amspaint.export.bambu_3mf import (
    CONST_FILAMENTS,
    decode_paint_color_to_extruder,
    decode_paint_color_to_slot,
    encode_slot_paint_color,
    export_bambu_3mf,
    read_bambu_3mf,
)
from amspaint.export.project_io import AmspaintProject, load_amspaint_project, save_amspaint_project
from amspaint.optimize.swap_planner import compute_rack_flush_volumes
from amspaint.presets.spools import SpoolRack, SpoolSlot, default_rack, parse_spools_spec


def test_paint_color_slot_codes_all_16_slots_and_ordering() -> None:
    expected_codes = [
        "4", "8", "0C", "1C", "2C", "3C", "4C", "5C",
        "6C", "7C", "8C", "9C", "AC", "BC", "CC", "DC",
    ]
    for slot_idx, expected in enumerate(expected_codes):
        code = encode_slot_paint_color(slot_idx)
        assert code == expected
        assert code == CONST_FILAMENTS[slot_idx + 1]
        assert code == code.upper()
        assert decode_paint_color_to_slot(code) == slot_idx
        assert decode_paint_color_to_extruder(code) == slot_idx + 1

    # Highest-to-lowest slot parsing (slot 15 -> slot 0)
    for slot_idx in range(15, -1, -1):
        code = encode_slot_paint_color(slot_idx)
        assert decode_paint_color_to_slot(code, default_slot=0) == slot_idx

    # Extended slots 17..31 (extruder 18..32)
    assert encode_slot_paint_color(17) == "0FC"
    assert decode_paint_color_to_slot("0FC") == 17
    assert encode_slot_paint_color(31) == "EFC"
    assert decode_paint_color_to_slot("EFC") == 31

    # Empty/unpainted falls back to single-slot default
    assert decode_paint_color_to_slot("", default_slot=2) == 2
    assert decode_paint_color_to_slot(None, default_slot=0) == 0

    # Lowercase hex must be rejected in strict mode (BambuStudio silently drops lowercase)
    with pytest.raises(ValueError):
        decode_paint_color_to_slot("0c", strict=True)


def test_3mf_opc_archive_and_16_slot_roundtrip(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=15.0)
    n_faces = len(mesh.faces)
    assert n_faces >= 16

    # Assign all 16 slots across faces, with slot 5 as dominant default extruder
    face_slots = np.arange(n_faces, dtype=np.int32) % 16
    rack = default_rack(16, name="16-Slot Rack")

    out_3mf = tmp_path / "all_16_slots.3mf"
    export_bambu_3mf(
        output_path=out_3mf,
        vertices=mesh.vertices,
        faces=mesh.faces,
        face_slots=face_slots,
        rack=rack,
        model_name="test_icosphere_16",
        default_extruder=6,
    )

    with zipfile.ZipFile(out_3mf, "r") as zf:
        names = set(zf.namelist())
        assert "[Content_Types].xml" in names
        assert "_rels/.rels" in names
        assert "3D/3dmodel.model" in names
        assert "3D/_rels/3dmodel.model.rels" in names
        assert "3D/Objects/object_1.model" in names
        assert "Metadata/model_settings.config" in names
        assert "Metadata/project_settings.config" in names

        root_xml = zf.read("3D/3dmodel.model").decode("utf-8")
        assert '<metadata name="Application">BambuStudio-' in root_xml

        proj = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert len(proj["filament_colour"]) == 16
        assert len(proj["filament_type"]) == 16
        assert len(proj["filament_settings_id"]) == 16
        assert len(proj["filament_vendor"]) == 16
        assert proj["filament_colour"][0] == rack.slots[0].color_hex

    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert parsed.has_model_settings
    assert parsed.has_project_settings
    assert parsed.default_extruder == 6
    assert parsed.model_name == "test_icosphere_16"
    np.testing.assert_allclose(parsed.vertices, mesh.vertices, atol=1e-5)
    np.testing.assert_array_equal(parsed.faces, mesh.faces)
    np.testing.assert_array_equal(parsed.face_slots, face_slots)
    assert len(parsed.rack.slots) == 16


def test_single_slot_default_omits_paint_color_and_roundtrips(tmp_path: Path) -> None:
    mesh = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    face_slots = np.zeros(len(mesh.faces), dtype=np.int32)
    rack = parse_spools_spec("#1A1A1A:base;#C12E1F:accent")

    out_3mf = tmp_path / "single_slot.3mf"
    export_bambu_3mf(out_3mf, mesh.vertices, mesh.faces, face_slots, rack=rack)
    parsed = read_bambu_3mf(out_3mf)
    assert parsed.painted_face_count == 0
    assert parsed.default_extruder == 1
    np.testing.assert_array_equal(parsed.face_slots, face_slots)


def test_amspaint_project_save_and_load_roundtrip(tmp_path: Path) -> None:
    mesh = trimesh.creation.box(extents=(8.0, 8.0, 8.0))
    n = len(mesh.faces)
    rack = default_rack(4)
    proj = AmspaintProject(
        mesh_name="box_proj",
        rack=rack,
        face_slots=(np.arange(n, dtype=np.int32) % 4),
        raw_face_slots=(np.arange(n, dtype=np.int32) % 4),
        vertices=mesh.vertices,
        faces=mesh.faces,
        layer_height_mm=0.20,
        min_faces=12,
        min_area_mm2=4.0,
        target_swaps_slider=0.5,
    )
    proj_path = tmp_path / "demo.amspaint"
    save_amspaint_project(proj, proj_path, include_geometry=True)
    loaded = load_amspaint_project(proj_path)
    assert loaded.mesh_name == "box_proj"
    assert len(loaded.rack.slots) == 4
    np.testing.assert_array_equal(loaded.face_slots, proj.face_slots)
    np.testing.assert_array_equal(loaded.raw_face_slots, proj.raw_face_slots)
    np.testing.assert_allclose(loaded.vertices, mesh.vertices)
    np.testing.assert_array_equal(loaded.faces, mesh.faces)


_PRUSA_CONSOLE = Path(r"D:\tmp\slicers\PrusaSlicer-2.9.6\prusa-slicer-console.exe")


@pytest.mark.skipif(not _PRUSA_CONSOLE.exists(), reason="Local PrusaSlicer console binary not installed")
def test_exported_3mf_opens_in_local_prusaslicer(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=15.0)
    slots = np.arange(len(mesh.faces), dtype=np.int32) % 4
    out_3mf = tmp_path / "slicer_check.3mf"
    export_bambu_3mf(out_3mf, mesh.vertices, mesh.faces, slots, rack=default_rack(4), model_name="slicer_ico")

    proc = subprocess.run(
        [str(_PRUSA_CONSOLE), "--info", str(out_3mf)],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "number_of_facets = 80" in proc.stdout
    assert "manifold = yes" in proc.stdout


def test_3mf_serializes_and_roundtrips_asymmetric_flush_matrix_and_vector(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=10.0)
    face_slots = np.arange(len(mesh.faces), dtype=np.int32) % 4
    rack = parse_spools_spec("#000000:black:PLA;#FFFFFF:white:PLA;#C12E1F:red:PLA;#F4EE2A:yellow:PLA")
    expected = compute_rack_flush_volumes(rack)

    out_3mf = tmp_path / "asymmetric_flush.3mf"
    export_bambu_3mf(out_3mf, mesh.vertices, mesh.faces, face_slots, rack=rack, model_name="flush_test")

    with zipfile.ZipFile(out_3mf, "r") as zf:
        proj = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert "flush_volumes_matrix" in proj
        assert "flush_volumes_vector" in proj
        assert len(proj["flush_volumes_matrix"]) == 16
        assert len(proj["flush_volumes_vector"]) == 8
        assert proj["flush_volumes_matrix"][0] == "0"
        # Row 0 col 1 = Black->White; Row 1 col 0 = White->Black
        assert float(proj["flush_volumes_matrix"][1]) > 2.5 * float(proj["flush_volumes_matrix"][4])

    parsed = read_bambu_3mf(out_3mf, strict=True)
    assert parsed.flush_volumes_matrix is not None
    assert parsed.flush_volumes_vector is not None
    assert parsed.flush_volumes_matrix.shape == (4, 4)
    assert parsed.flush_volumes_vector.shape == (8,)
    np.testing.assert_allclose(parsed.flush_volumes_matrix, expected.matrix_mm3, atol=1e-6)
    np.testing.assert_allclose(parsed.flush_volumes_vector, expected.vector_mm3, atol=1e-6)

    # Custom explicit flush matrix override round-trips and validates shape
    custom_mat = np.array(
        [
            [0.0, 650.0, 300.0, 420.0],
            [180.0, 0.0, 190.0, 150.0],
            [210.0, 520.0, 0.0, 260.0],
            [195.0, 240.0, 220.0, 0.0],
        ],
        dtype=np.float64,
    )
    custom_3mf = tmp_path / "custom_flush.3mf"
    export_bambu_3mf(custom_3mf, mesh.vertices, mesh.faces, face_slots, rack=rack, flush_matrix_mm3=custom_mat)
    parsed_custom = read_bambu_3mf(custom_3mf, strict=True)
    assert parsed_custom.flush_volumes_matrix is not None
    np.testing.assert_allclose(parsed_custom.flush_volumes_matrix, custom_mat, atol=1e-6)

    with pytest.raises(ValueError, match="does not match rack slot count"):
        export_bambu_3mf(
            tmp_path / "bad_shape.3mf",
            mesh.vertices,
            mesh.faces,
            face_slots,
            rack=rack,
            flush_matrix_mm3=np.zeros((2, 2)),
        )

    bad_diag = custom_mat.copy()
    bad_diag[0, 0] = 50.0
    with pytest.raises(ValueError, match="diagonal entries must be 0"):
        export_bambu_3mf(
            tmp_path / "bad_diag.3mf",
            mesh.vertices,
            mesh.faces,
            face_slots,
            rack=rack,
            flush_matrix_mm3=bad_diag,
        )

    # Corrupt flush_volumes_matrix length triggers strict validation failure, lenient skips cleanly
    bad_3mf = tmp_path / "corrupt_flush_len.3mf"
    with zipfile.ZipFile(out_3mf, "r") as zin, zipfile.ZipFile(bad_3mf, "w") as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "Metadata/project_settings.config":
                cfg = json.loads(raw.decode("utf-8"))
                cfg["flush_volumes_matrix"] = ["0", "140", "140"]  # invalid length 3 != 16
                raw = json.dumps(cfg).encode("utf-8")
            zout.writestr(item, raw)

    with pytest.raises(ValueError, match="flush_volumes_matrix length mismatch"):
        read_bambu_3mf(bad_3mf, strict=True)

    lenient = read_bambu_3mf(bad_3mf, strict=False)
    assert lenient.flush_volumes_matrix is None

    # Non-zero diagonal in flush_volumes_matrix triggers strict validation failure, lenient skips
    bad_diag_3mf = tmp_path / "corrupt_flush_diag.3mf"
    with zipfile.ZipFile(out_3mf, "r") as zin, zipfile.ZipFile(bad_diag_3mf, "w") as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "Metadata/project_settings.config":
                cfg = json.loads(raw.decode("utf-8"))
                cfg["flush_volumes_matrix"][0] = "50"
                raw = json.dumps(cfg).encode("utf-8")
            zout.writestr(item, raw)

    with pytest.raises(ValueError, match="diagonal entries must be 0"):
        read_bambu_3mf(bad_diag_3mf, strict=True)
    assert read_bambu_3mf(bad_diag_3mf, strict=False).flush_volumes_matrix is None

    # 1-slot rack with custom polymer round-trips with (1, 1) matrix and (2,) vector
    single_rack = SpoolRack(name="Single", slots=[SpoolSlot(0, "White", "#FFFFFF", "PA6-CF")])
    single_3mf = tmp_path / "single_slot.3mf"
    export_bambu_3mf(
        single_3mf,
        mesh.vertices,
        mesh.faces,
        np.zeros(len(mesh.faces), dtype=np.int32),
        rack=single_rack,
    )
    parsed_single = read_bambu_3mf(single_3mf, strict=True)
    assert parsed_single.flush_volumes_matrix is not None
    assert parsed_single.flush_volumes_matrix.shape == (1, 1)
    assert parsed_single.flush_volumes_matrix[0, 0] == 0.0
    assert parsed_single.flush_volumes_vector is not None
    assert parsed_single.flush_volumes_vector.shape == (2,)


def test_3mf_orca_header_and_flush_config_roundtrip(tmp_path: Path) -> None:
    from amspaint.optimize.swap_planner import FlushVolumeConfig, validate_flush_matrix_for_slots

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=10.0)
    face_slots = np.arange(len(mesh.faces), dtype=np.int32) % 4
    rack = parse_spools_spec("#000000:black:PLA;#FFFFFF:white:PLA;#C12E1F:red:PLA;#F4EE2A:yellow:PLA")
    cfg = FlushVolumeConfig(metric="cie76", global_multiplier=0.70)
    expected = compute_rack_flush_volumes(rack, config=cfg)

    base_3mf = tmp_path / "bambu_scaled.3mf"
    export_bambu_3mf(base_3mf, mesh.vertices, mesh.faces, face_slots, rack=rack, flush_config=cfg)

    orca_3mf = tmp_path / "orca_scaled.3mf"
    with zipfile.ZipFile(base_3mf, "r") as zin, zipfile.ZipFile(orca_3mf, "w") as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "3D/3dmodel.model":
                raw = raw.replace(b"BambuStudio-01.10.01.50", b"OrcaSlicer-02.3.0")
            zout.writestr(item, raw)

    parsed = read_bambu_3mf(orca_3mf, strict=True)
    assert parsed.is_bambu_3mf
    assert parsed.application == "OrcaSlicer-02.3.0"
    assert parsed.painted_face_count > 0
    np.testing.assert_array_equal(parsed.face_slots, face_slots)
    assert parsed.flush_volumes_matrix is not None
    np.testing.assert_allclose(parsed.flush_volumes_matrix, expected.matrix_mm3, atol=1e-5)

    for bad in ([[0.0, 1.0], [1.0]], [[1.0, 0.0], [0.0, 0.0]], [[0.0, -1.0], [1.0, 0.0]]):
        with pytest.raises(ValueError):
            validate_flush_matrix_for_slots(bad, 2)
