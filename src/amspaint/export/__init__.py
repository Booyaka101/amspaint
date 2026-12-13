"""Native Bambu Studio / OrcaSlicer .3mf export, round-trip reader, and .amspaint project I/O."""

from .bambu_3mf import (
    CONST_FILAMENTS,
    Bambu3MFData,
    decode_paint_color_to_extruder,
    decode_paint_color_to_slot,
    encode_extruder_paint_color,
    encode_slot_paint_color,
    export_bambu_3mf,
    read_bambu_3mf,
)
from .project_io import (
    AmspaintProject,
    load_amspaint_project,
    save_amspaint_project,
)

__all__ = [
    "CONST_FILAMENTS",
    "AmspaintProject",
    "Bambu3MFData",
    "decode_paint_color_to_extruder",
    "decode_paint_color_to_slot",
    "encode_extruder_paint_color",
    "encode_slot_paint_color",
    "export_bambu_3mf",
    "load_amspaint_project",
    "read_bambu_3mf",
    "save_amspaint_project",
]
