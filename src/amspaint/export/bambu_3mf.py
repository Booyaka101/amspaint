"""Bambu Studio & OrcaSlicer native ``.3mf`` OPC writer and round-trip validator."""

from __future__ import annotations

import json
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from amspaint.optimize.swap_planner import (
    FlushVolumeConfig,
    _flush_vector_from_matrix,
    _format_flush_value,
    compute_rack_flush_volumes,
    validate_flush_matrix_for_slots,
)
from amspaint.presets.spools import SpoolRack, SpoolSlot, default_rack, match_closest_preset

# Exact CONST_FILAMENTS table from BambuStudio / OrcaSlicer src/libslic3r/Model.cpp
CONST_FILAMENTS: tuple[str, ...] = (
    "",
    "4",
    "8",
    "0C",
    "1C",
    "2C",
    "3C",
    "4C",
    "5C",
    "6C",
    "7C",
    "8C",
    "9C",
    "AC",
    "BC",
    "CC",
    "DC",
    "EC",
    "0FC",
    "1FC",
    "2FC",
    "3FC",
    "4FC",
    "5FC",
    "6FC",
    "7FC",
    "8FC",
    "9FC",
    "AFC",
    "BFC",
    "CFC",
    "DFC",
    "EFC",
)

_BAMBU_APP_VERSION = "BambuStudio-01.10.01.50"
_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="png" ContentType="image/png"/>
 <Default Extension="gcode" ContentType="text/x.gcode"/>
</Types>
"""

_ROOT_RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""

_MODEL_RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/Objects/object_1.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def encode_extruder_paint_color(extruder: int) -> str:
    """Encode a 1-based extruder index (``0`` = unpainted, ``1..32``) to uppercase Bambu ``paint_color`` hex."""
    if extruder < 0:
        raise ValueError(f"extruder must be >= 0, got {extruder}")
    if extruder < len(CONST_FILAMENTS):
        return CONST_FILAMENTS[extruder]
    # Generalized TriangleSelector::get_triangle_as_string for >=33 extruders:
    # nibble 0xC, then (n // 15) copies of 0xF, then (n % 15), prepended right-to-left.
    n = extruder - 3
    f_count, rem = divmod(n, 15)
    return f"{rem:X}{'F' * f_count}C"


def encode_slot_paint_color(slot_index: int) -> str:
    """Encode a 0-based AMS spool slot index (``0..31``) to uppercase ``paint_color`` hex."""
    if slot_index < 0:
        return ""
    return encode_extruder_paint_color(slot_index + 1)


def _decode_split_leaf_state(nibbles: list[int], idx: int) -> tuple[int, int]:
    """Decode a TriangleSelector serialized node starting at nibble index ``idx``.

    Returns ``(extruder_1based, next_idx)`` for the first leaf encountered.
    """
    if idx >= len(nibbles):
        raise ValueError("Truncated paint_color nibble stream")
    n0 = nibbles[idx]
    idx += 1
    split_sides = n0 & 0x3
    if split_sides == 0:
        state = (n0 >> 2) & 0x3
        if state < 3:
            return state, idx
        f_count = 0
        while idx < len(nibbles) and nibbles[idx] == 0xF:
            f_count += 1
            idx += 1
        if idx >= len(nibbles):
            raise ValueError("Truncated extended paint_color nibble stream")
        rem = nibbles[idx]
        idx += 1
        if rem >= 0xF:
            raise ValueError(f"Invalid extended paint_color nibble {rem:#x}")
        return 3 + f_count * 15 + rem, idx

    # Subdivided triangle: decode all children recursively so cursor stays exact;
    # return the first painted child extruder (or 0 if all unpainted).
    num_children = split_sides + 1
    chosen = 0
    for _ in range(num_children):
        child_ext, idx = _decode_split_leaf_state(nibbles, idx)
        if chosen == 0 and child_ext != 0:
            chosen = child_ext
    return chosen, idx


def decode_paint_color_to_extruder(
    code: str | None,
    default_extruder: int = 1,
    strict: bool = True,
) -> int:
    """Decode a Bambu Studio / OrcaSlicer ``paint_color`` string to 1-based extruder index.

    Returns ``default_extruder`` if ``code`` is empty/None or unpainted (``0``).
    """
    if not code:
        return default_extruder
    for ch in code:
        if not (("0" <= ch <= "9") or ("A" <= ch <= "F")):
            if strict:
                raise ValueError(
                    f"Invalid paint_color {code!r}: Bambu/Orca requires uppercase hex 0-9A-F"
                )
            return default_extruder

    # Nibble stream is prepended in reverse order, so read right-to-left.
    nibbles = [int(ch, 16) for ch in reversed(code)]
    extruder, _ = _decode_split_leaf_state(nibbles, 0)
    return default_extruder if extruder == 0 else extruder


def decode_paint_color_to_slot(
    code: str | None,
    default_slot: int = 0,
    strict: bool = True,
) -> int:
    """Decode ``paint_color`` directly to a 0-based AMS spool slot index."""
    extruder = decode_paint_color_to_extruder(
        code, default_extruder=default_slot + 1, strict=strict
    )
    return max(0, extruder - 1)


@dataclass(slots=True)
class Bambu3MFData:
    """Parsed contents of a Bambu Studio / OrcaSlicer ``.3mf`` archive."""

    vertices: np.ndarray
    faces: np.ndarray
    face_slots: np.ndarray
    paint_colors: list[str]
    rack: SpoolRack
    default_extruder: int
    application: str
    model_name: str
    is_bambu_3mf: bool
    has_model_settings: bool
    has_project_settings: bool
    project_settings: dict[str, Any] = field(default_factory=dict)
    flush_volumes_matrix: np.ndarray | None = None
    flush_volumes_vector: np.ndarray | None = None

    @property
    def painted_face_count(self) -> int:
        return sum(1 for code in self.paint_colors if code)


def _parse_flush_array(raw: Any, expected_len: int, field_name: str, strict: bool) -> np.ndarray | None:
    """Parse a Bambu/Orca flush array (strings or numbers) with optional strict size validation."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        if strict:
            raise ValueError(f"Invalid {field_name}: expected list, got {type(raw).__name__}")
        return None
    if len(raw) != expected_len:
        if strict:
            raise ValueError(
                f"{field_name} length mismatch: expected {expected_len}, got {len(raw)}"
            )
        return None
    try:
        arr = np.array([float(v) for v in raw], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        if strict:
            raise ValueError(f"Invalid numeric entry in {field_name}: {exc}") from exc
        return None
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        if strict:
            raise ValueError(f"{field_name} must contain finite non-negative volumes")
        return None
    return arr


def _build_project_settings(
    rack: SpoolRack,
    *,
    flush_matrix_mm3: np.ndarray | None = None,
    flush_vector_mm3: np.ndarray | None = None,
    flush_config: FlushVolumeConfig | None = None,
) -> dict[str, Any]:
    slots = rack.slots
    n_slots = len(slots)
    computed = compute_rack_flush_volumes(rack, config=flush_config)

    if flush_matrix_mm3 is not None:
        mat = validate_flush_matrix_for_slots(flush_matrix_mm3, n_slots)
    else:
        mat = computed.matrix_mm3

    if flush_vector_mm3 is not None:
        vec = np.asarray(flush_vector_mm3, dtype=np.float64)
        if vec.shape != (2 * n_slots,) or not np.all(np.isfinite(vec)) or np.any(vec < 0.0):
            raise ValueError(
                f"flush_vector_mm3 must be finite non-negative of shape ({2 * n_slots},), got {vec.shape}"
            )
    elif flush_matrix_mm3 is not None:
        vec = _flush_vector_from_matrix(
            mat,
            default_vector_mm3=(flush_config.default_vector_mm3 if flush_config else 140.0),
        )
    else:
        vec = computed.vector_mm3

    return {
        "from": "project",
        "name": "project_settings",
        "version": "01.10.01.50",
        "single_extruder_multi_material": "1",
        "filament_colour": [s.color_hex for s in slots],
        "filament_multi_colour": [s.color_hex for s in slots],
        "default_filament_colour": ["" for _ in slots],
        "filament_type": [s.filament_type for s in slots],
        "filament_settings_id": [s.filament_settings_id for s in slots],
        "filament_vendor": [s.vendor for s in slots],
        "filament_ids": [s.preset_id or f"AMSP{s.slot_index:02d}" for s in slots],
        "nozzle_temperature": [str(s.nozzle_temp_c) for s in slots],
        "hot_plate_temp": [str(s.bed_temp_c) for s in slots],
        "flush_multiplier": str(round(max(s.flush_multiplier for s in slots), 2)),
        "flush_volumes_matrix": [_format_flush_value(v) for v in mat.ravel().tolist()],
        "flush_volumes_vector": [_format_flush_value(v) for v in vec.tolist()],
    }


def _build_model_settings_xml(
    model_name: str,
    face_count: int,
    default_extruder: int,
    slot_count: int,
) -> str:
    safe_name = xml_escape(model_name, {'"': "&quot;"})
    filament_maps = " ".join(str(i) for i in range(1, slot_count + 1))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        '  <object id="2">\n'
        f'    <metadata key="name" value="{safe_name}"/>\n'
        f'    <metadata key="extruder" value="{default_extruder}"/>\n'
        f'    <metadata face_count="{face_count}"/>\n'
        '    <part id="1" subtype="normal_part">\n'
        f'      <metadata key="name" value="{safe_name}"/>\n'
        '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
        f'      <metadata key="extruder" value="{default_extruder}"/>\n'
        f'      <mesh_stat face_count="{face_count}" edges_fixed="0" degenerate_facets="0" '
        'facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
        "    </part>\n"
        "  </object>\n"
        "  <plate>\n"
        '    <metadata key="plater_id" value="1"/>\n'
        '    <metadata key="plater_name" value=""/>\n'
        '    <metadata key="locked" value="false"/>\n'
        '    <metadata key="filament_map_mode" value="Auto For Flush"/>\n'
        f'    <metadata key="filament_maps" value="{filament_maps}"/>\n'
        "    <model_instance>\n"
        '      <metadata key="object_id" value="2"/>\n'
        '      <metadata key="instance_id" value="0"/>\n'
        '      <metadata key="identify_id" value="1"/>\n'
        "    </model_instance>\n"
        "  </plate>\n"
        "</config>\n"
    )


def _build_root_model_xml(model_name: str) -> str:
    safe_title = xml_escape(model_name)
    obj_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"amspaint.obj2.{model_name}"))
    comp_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"amspaint.comp1.{model_name}"))
    build_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"amspaint.build.{model_name}"))
    item_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"amspaint.item2.{model_name}"))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
        'requiredextensions="p">\n'
        f' <metadata name="Application">{_BAMBU_APP_VERSION}</metadata>\n'
        ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
        f' <metadata name="Title">{safe_title}</metadata>\n'
        " <resources>\n"
        f'  <object id="2" p:UUID="{obj_uuid}" type="model">\n'
        "   <components>\n"
        f'    <component p:path="/3D/Objects/object_1.model" objectid="1" '
        f'p:UUID="{comp_uuid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n'
        "   </components>\n"
        "  </object>\n"
        " </resources>\n"
        f' <build p:UUID="{build_uuid}">\n'
        f'  <item objectid="2" p:UUID="{item_uuid}" '
        'transform="1 0 0 0 1 0 0 0 1 0 0 0" printable="1"/>\n'
        " </build>\n"
        "</model>\n"
    )


def _build_object_model_xml(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_slots: np.ndarray,
    default_extruder: int,
    model_name: str,
    omit_default_extruder_paint: bool = True,
) -> str:
    obj_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"amspaint.obj1.{model_name}"))

    # Precompute paint_color lookup once for all distinct slot values.
    max_slot = int(face_slots.max()) if face_slots.size > 0 else 0
    code_lut: list[str] = []
    for s in range(max_slot + 1):
        ext = s + 1
        if omit_default_extruder_paint and ext == default_extruder:
            code_lut.append("")
        else:
            code_lut.append(encode_slot_paint_color(s))

    v_lines = [
        f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>'
        for x, y, z in vertices.tolist()
    ]

    slots_list = face_slots.tolist()
    faces_list = faces.tolist()
    t_lines: list[str] = []
    for (v1, v2, v3), s in zip(faces_list, slots_list):
        code = code_lut[s] if s >= 0 else ""
        if code:
            t_lines.append(
                f'     <triangle v1="{v1}" v2="{v2}" v3="{v3}" paint_color="{code}"/>'
            )
        else:
            t_lines.append(f'     <triangle v1="{v1}" v2="{v2}" v3="{v3}"/>')

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            '<model unit="millimeter" xml:lang="en-US" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
            'requiredextensions="p">'
        ),
        ' <metadata name="BambuStudio:3mfVersion">1</metadata>',
        " <resources>",
        f'  <object id="1" p:UUID="{obj_uuid}" type="model">',
        "   <mesh>",
        "    <vertices>",
        *v_lines,
        "    </vertices>",
        "    <triangles>",
        *t_lines,
        "    </triangles>",
        "   </mesh>",
        "  </object>",
        " </resources>",
        "</model>",
        "",
    ]
    return "\n".join(parts)


def export_bambu_3mf(
    output_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_slots: np.ndarray,
    rack: SpoolRack | None = None,
    model_name: str = "amspaint_model",
    default_extruder: int | None = None,
    omit_default_extruder_paint: bool = True,
    flush_matrix_mm3: np.ndarray | None = None,
    flush_vector_mm3: np.ndarray | None = None,
    flush_config: FlushVolumeConfig | None = None,
) -> Path:
    """Write a native Bambu Studio & OrcaSlicer ``.3mf`` OPC archive.

    Parameters
    ----------
    output_path:
        Destination ``.3mf`` path.
    vertices:
        ``(N, 3)`` mesh vertex coordinates in millimeters.
    faces:
        ``(M, 3)`` triangle vertex indices.
    face_slots:
        ``(M,)`` 0-based spool slot indices (``0..K-1``).
    rack:
        ``SpoolRack`` describing filament colors, types, and settings.
        Defaults to an appropriately sized ``default_rack``.
    model_name:
        Object and part display name inside the 3MF project.
    default_extruder:
        Optional 1-based default extruder for the part. If omitted, selects
        the dominant slot ``+ 1`` (or ``1``).
    omit_default_extruder_paint:
        If True (matching Bambu Studio's native SaveStrategy), triangles
        matching ``default_extruder`` omit ``paint_color`` and inherit it from
        ``model_settings.config``.
    """
    v_arr = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    s_arr = np.asarray(face_slots, dtype=np.int32)

    if v_arr.ndim != 2 or v_arr.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {v_arr.shape}")
    if f_arr.ndim != 2 or f_arr.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {f_arr.shape}")
    if s_arr.shape != (f_arr.shape[0],):
        raise ValueError(
            f"face_slots must have shape ({f_arr.shape[0]},), got {s_arr.shape}"
        )

    max_used = int(s_arr.max()) if s_arr.size > 0 else 0
    if max_used >= 16:
        raise ValueError(f"Bambu AMS supports up to 16 slots (0..15), got slot {max_used}")

    if rack is None:
        rack = default_rack(max(4, min(16, max_used + 1)))
    elif max_used >= len(rack.slots):
        raise ValueError(
            f"face_slots references slot {max_used}, but rack only has {len(rack.slots)} slots"
        )

    if default_extruder is None:
        valid_slots = s_arr[s_arr >= 0]
        if valid_slots.size > 0:
            counts = np.bincount(valid_slots)
            default_extruder = int(np.argmax(counts)) + 1
        else:
            default_extruder = 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    root_model_xml = _build_root_model_xml(model_name)
    object_model_xml = _build_object_model_xml(
        vertices=v_arr,
        faces=f_arr,
        face_slots=s_arr,
        default_extruder=default_extruder,
        model_name=model_name,
        omit_default_extruder_paint=omit_default_extruder_paint,
    )
    model_settings_xml = _build_model_settings_xml(
        model_name=model_name,
        face_count=int(f_arr.shape[0]),
        default_extruder=default_extruder,
        slot_count=len(rack.slots),
    )
    project_settings_json = json.dumps(
        _build_project_settings(
            rack,
            flush_matrix_mm3=flush_matrix_mm3,
            flush_vector_mm3=flush_vector_mm3,
            flush_config=flush_config,
        ),
        indent=4,
    )

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _ROOT_RELS_XML)
        zf.writestr("3D/3dmodel.model", root_model_xml)
        zf.writestr("3D/_rels/3dmodel.model.rels", _MODEL_RELS_XML)
        zf.writestr("3D/Objects/object_1.model", object_model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings_xml)
        zf.writestr("Metadata/project_settings.config", project_settings_json)

    return out


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_mesh_element(
    mesh_elem: ET.Element,
    default_slot: int,
    strict: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    slots: list[int] = []
    paint_codes: list[str] = []

    for child in mesh_elem:
        name = _strip_ns(child.tag)
        if name == "vertices":
            for v in child:
                if _strip_ns(v.tag) == "vertex":
                    verts.append(
                        (
                            float(v.attrib["x"]),
                            float(v.attrib["y"]),
                            float(v.attrib["z"]),
                        )
                    )
        elif name == "triangles":
            for t in child:
                if _strip_ns(t.tag) == "triangle":
                    tris.append(
                        (
                            int(t.attrib["v1"]),
                            int(t.attrib["v2"]),
                            int(t.attrib["v3"]),
                        )
                    )
                    code = t.attrib.get("paint_color") or t.attrib.get("mmu_segmentation", "")
                    paint_codes.append(code)
                    slots.append(
                        decode_paint_color_to_slot(
                            code, default_slot=default_slot, strict=strict
                        )
                    )

    v_arr = np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)
    f_arr = np.asarray(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    s_arr = np.asarray(slots, dtype=np.int32) if slots else np.zeros(0, dtype=np.int32)
    if f_arr.size > 0 and (f_arr.min() < 0 or f_arr.max() >= v_arr.shape[0]):
        raise ValueError("3MF triangle vertex index out of bounds")
    return v_arr, f_arr, s_arr, paint_codes


def read_bambu_3mf(path: str | Path, strict: bool = True) -> Bambu3MFData:
    """Read and validate a Bambu Studio / OrcaSlicer ``.3mf`` archive."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"3MF file not found: {in_path}")

    with zipfile.ZipFile(in_path, "r") as zf:
        names = set(zf.namelist())
        if "3D/3dmodel.model" not in names:
            raise ValueError("Invalid 3MF archive: missing 3D/3dmodel.model")
        if strict:
            for req in ("[Content_Types].xml", "_rels/.rels"):
                if req not in names:
                    raise ValueError(f"Invalid OPC 3MF archive: missing {req}")

        root_xml = zf.read("3D/3dmodel.model").decode("utf-8")
        root_tree = ET.fromstring(root_xml)

        application = ""
        title = in_path.stem
        for child in root_tree:
            if _strip_ns(child.tag) == "metadata":
                mname = child.attrib.get("name", "")
                if mname == "Application":
                    application = (child.text or "").strip()
                elif mname == "Title" and child.text:
                    title = child.text.strip()

        is_bambu = application.startswith(("BambuStudio-", "OrcaSlicer-"))

        has_model_settings = "Metadata/model_settings.config" in names
        default_extruder = 1
        model_name = title
        if has_model_settings:
            ms_tree = ET.fromstring(
                zf.read("Metadata/model_settings.config").decode("utf-8")
            )
            for obj_el in ms_tree.findall("object"):
                for md in obj_el.findall("metadata"):
                    k = md.attrib.get("key")
                    v = md.attrib.get("value", "")
                    if k == "extruder" and v.isdigit():
                        default_extruder = max(1, int(v))
                    elif k == "name" and v:
                        model_name = v
                for part_el in obj_el.findall("part"):
                    for md in part_el.findall("metadata"):
                        if md.attrib.get("key") == "extruder":
                            v = md.attrib.get("value", "")
                            if v.isdigit():
                                default_extruder = max(1, int(v))

        has_project_settings = "Metadata/project_settings.config" in names
        project_settings: dict[str, Any] = {}
        if has_project_settings:
            project_settings = json.loads(
                zf.read("Metadata/project_settings.config").decode("utf-8")
            )

        # Locate mesh elements either inline in 3dmodel.model or in split component files.
        mesh_sources: list[ET.Element] = []
        for elem in root_tree.iter():
            if _strip_ns(elem.tag) == "mesh":
                mesh_sources.append(elem)

        if not mesh_sources:
            comp_paths: list[str] = []
            for elem in root_tree.iter():
                if _strip_ns(elem.tag) == "component":
                    for k, val in elem.attrib.items():
                        if k == "path" or k.endswith("}path"):
                            comp_paths.append(val.lstrip("/"))
            for rel_target in comp_paths:
                if rel_target in names:
                    sub_tree = ET.fromstring(zf.read(rel_target).decode("utf-8"))
                    for elem in sub_tree.iter():
                        if _strip_ns(elem.tag) == "mesh":
                            mesh_sources.append(elem)

        if not mesh_sources:
            raise ValueError("No <mesh> found inside 3MF archive")

        default_slot = max(0, default_extruder - 1)
        all_v: list[np.ndarray] = []
        all_f: list[np.ndarray] = []
        all_s: list[np.ndarray] = []
        all_codes: list[str] = []
        v_offset = 0
        for mesh_el in mesh_sources:
            v_arr, f_arr, s_arr, codes = _parse_mesh_element(
                mesh_el, default_slot=default_slot, strict=strict
            )
            if v_arr.shape[0] > 0:
                all_v.append(v_arr)
                all_f.append(f_arr + v_offset)
                all_s.append(s_arr)
                all_codes.extend(codes)
                v_offset += v_arr.shape[0]

        vertices = (
            np.vstack(all_v) if all_v else np.zeros((0, 3), dtype=np.float64)
        )
        faces = np.vstack(all_f) if all_f else np.zeros((0, 3), dtype=np.int32)
        face_slots = (
            np.concatenate(all_s) if all_s else np.zeros(0, dtype=np.int32)
        )

        # Reconstruct SpoolRack from project_settings.config or observed slots.
        colours = project_settings.get("filament_colour") or []
        types = project_settings.get("filament_type") or []
        settings_ids = project_settings.get("filament_settings_id") or []
        vendors = project_settings.get("filament_vendor") or []
        ids = project_settings.get("filament_ids") or []
        max_slot = int(face_slots.max()) if face_slots.size > 0 else 0
        n_slots = max(len(colours), max_slot + 1, 1)
        n_slots = min(16, n_slots)

        if colours:
            nozzle_temps = project_settings.get("nozzle_temperature") or []
            bed_temps = project_settings.get("hot_plate_temp") or []
            rack_slots: list[SpoolSlot] = []
            for idx in range(n_slots):
                color = colours[idx] if idx < len(colours) else "#FFFFFF"
                ftype = types[idx] if idx < len(types) else "PLA"
                matched = match_closest_preset(color, filament_type=ftype)
                raw_nozzle = nozzle_temps[idx] if idx < len(nozzle_temps) else None
                raw_bed = bed_temps[idx] if idx < len(bed_temps) else None
                nozzle_c = (
                    int(raw_nozzle)
                    if isinstance(raw_nozzle, (int, str)) and str(raw_nozzle).isdigit()
                    else matched.nozzle_temp_c
                )
                bed_c = (
                    int(raw_bed)
                    if isinstance(raw_bed, (int, str)) and str(raw_bed).isdigit()
                    else matched.bed_temp_c
                )
                rack_slots.append(
                    SpoolSlot(
                        slot_index=idx,
                        name=matched.name if matched.color_hex == color.upper() else f"Spool {idx + 1}",
                        color_hex=color,
                        filament_type=ftype,
                        vendor=vendors[idx] if idx < len(vendors) else matched.vendor,
                        filament_settings_id=(
                            settings_ids[idx]
                            if idx < len(settings_ids)
                            else matched.filament_settings_id
                        ),
                        preset_id=ids[idx] if idx < len(ids) else None,
                        nozzle_temp_c=nozzle_c,
                        bed_temp_c=bed_c,
                        flush_multiplier=matched.flush_multiplier,
                    )
                )
            rack = SpoolRack(name=model_name, slots=rack_slots)
        else:
            rack = default_rack(max(4, n_slots), name=model_name)

        parsed_flush_mat_flat = _parse_flush_array(
            project_settings.get("flush_volumes_matrix"),
            n_slots * n_slots,
            "flush_volumes_matrix",
            strict=strict,
        )
        parsed_flush_mat = (
            parsed_flush_mat_flat.reshape(n_slots, n_slots)
            if parsed_flush_mat_flat is not None
            else None
        )
        if parsed_flush_mat is not None and not np.allclose(np.diag(parsed_flush_mat), 0.0):
            if strict:
                raise ValueError("flush_volumes_matrix diagonal entries must be 0")
            parsed_flush_mat = None
        parsed_flush_vec = _parse_flush_array(
            project_settings.get("flush_volumes_vector"),
            2 * n_slots,
            "flush_volumes_vector",
            strict=strict,
        )

        return Bambu3MFData(
            vertices=vertices,
            faces=faces,
            face_slots=face_slots,
            paint_colors=all_codes,
            rack=rack,
            default_extruder=default_extruder,
            application=application,
            model_name=model_name,
            is_bambu_3mf=is_bambu,
            has_model_settings=has_model_settings,
            has_project_settings=has_project_settings,
            project_settings=project_settings,
            flush_volumes_matrix=parsed_flush_mat,
            flush_volumes_vector=parsed_flush_vec,
        )
