"""Filament presets and AMS spool rack definitions for AMSPaint."""

from .spools import (
    FILAMENT_PRESETS,
    FilamentPreset,
    SpoolRack,
    SpoolSlot,
    default_rack,
    get_preset,
    list_presets,
    match_closest_preset,
    normalize_hex_color,
    parse_spools_spec,
    presets_by_series,
)

__all__ = [
    "FILAMENT_PRESETS",
    "FilamentPreset",
    "SpoolRack",
    "SpoolSlot",
    "default_rack",
    "get_preset",
    "list_presets",
    "match_closest_preset",
    "normalize_hex_color",
    "parse_spools_spec",
    "presets_by_series",
]
