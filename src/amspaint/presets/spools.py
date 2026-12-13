"""Real Bambu Lab & Generic filament presets and 4/8/16-spool AMS rack helpers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_HEX_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")


def normalize_hex_color(color: str) -> str:
    """Normalize a hex color string to uppercase ``#RRGGBB`` format."""
    cleaned = color.strip()
    match = _HEX_RE.match(cleaned)
    if not match:
        raise ValueError(f"Invalid hex color {color!r}; expected #RRGGBB")
    return f"#{match.group(1).upper()}"


def hex_to_rgb_u8(color: str) -> tuple[int, int, int]:
    """Convert ``#RRGGBB`` to an ``(R, G, B)`` tuple in ``0..255``."""
    norm = normalize_hex_color(color)
    return (int(norm[1:3], 16), int(norm[3:5], 16), int(norm[5:7], 16))


def hex_to_rgb_f32(color: str) -> tuple[float, float, float]:
    """Convert ``#RRGGBB`` to an ``(R, G, B)`` tuple in ``0.0..1.0``."""
    r, g, b = hex_to_rgb_u8(color)
    return (r / 255.0, g / 255.0, b / 255.0)


@dataclass(frozen=True, slots=True)
class FilamentPreset:
    """Metadata for a Bambu Lab or Generic filament spool preset."""

    id: str
    name: str
    vendor: str
    series: str
    filament_type: str
    filament_settings_id: str
    color_hex: str
    nozzle_temp_c: int = 220
    bed_temp_c: int = 55
    flush_multiplier: float = 1.0
    default_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_presets() -> tuple[FilamentPreset, ...]:
    bambu_pla_basic = "Bambu PLA Basic @BBL X1C"
    bambu_pla_matte = "Bambu PLA Matte @BBL X1C"
    bambu_pla_silk = "Bambu PLA Silk @BBL X1C"
    bambu_petg_hf = "Bambu PETG HF @BBL X1C"
    bambu_petg_basic = "Bambu PETG Basic @BBL X1C"
    generic_pla = "Generic PLA @BBL X1C"
    generic_petg = "Generic PETG @BBL X1C"

    rows: list[tuple[str, str, str, str, str, str, str, int, int, float]] = [
        # Bambu Lab PLA Basic
        ("bambu_pla_basic_jade_white", "Jade White", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#FFFFFF", 220, 55, 0.9),
        ("bambu_pla_basic_black", "Black", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#000000", 220, 55, 1.3),
        ("bambu_pla_basic_red", "Red", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#C12E1F", 220, 55, 1.2),
        ("bambu_pla_basic_orange", "Orange", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#FF6A13", 220, 55, 1.1),
        ("bambu_pla_basic_yellow", "Yellow", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#F4EE2A", 220, 55, 1.0),
        ("bambu_pla_basic_bambu_green", "Bambu Green", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#00AE42", 220, 55, 1.1),
        ("bambu_pla_basic_mistletoe_green", "Mistletoe Green", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#3F8E43", 220, 55, 1.1),
        ("bambu_pla_basic_cyan", "Cyan", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#0086D6", 220, 55, 1.1),
        ("bambu_pla_basic_cobalt_blue", "Cobalt Blue", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#0056B8", 220, 55, 1.2),
        ("bambu_pla_basic_purple", "Purple", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#5E43B7", 220, 55, 1.2),
        ("bambu_pla_basic_magenta", "Magenta", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#EC008C", 220, 55, 1.1),
        ("bambu_pla_basic_pink", "Pink", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#F55A74", 220, 55, 1.0),
        ("bambu_pla_basic_silver", "Silver", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#A6A9AA", 220, 55, 1.0),
        ("bambu_pla_basic_gold", "Gold", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#E4BD68", 220, 55, 1.0),
        ("bambu_pla_basic_bronze", "Bronze", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#847D48", 220, 55, 1.1),
        ("bambu_pla_basic_brown", "Brown", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#9D432C", 220, 55, 1.1),
        ("bambu_pla_basic_blue_grey", "Blue Grey", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#5B6579", 220, 55, 1.1),
        ("bambu_pla_basic_light_gray", "Light Gray", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#D1D3D5", 220, 55, 0.9),
        ("bambu_pla_basic_dark_gray", "Dark Gray", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#545454", 220, 55, 1.2),
        ("bambu_pla_basic_beige", "Beige", "Bambu Lab", "PLA Basic", "PLA", bambu_pla_basic, "#F7E6DE", 220, 55, 0.9),

        # Bambu Lab PLA Matte
        ("bambu_pla_matte_ivory_white", "Matte Ivory White", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#FFFFFF", 220, 55, 0.9),
        ("bambu_pla_matte_charcoal", "Matte Charcoal", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#1E1E1E", 220, 55, 1.3),
        ("bambu_pla_matte_scarlet_red", "Matte Scarlet Red", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#DE4343", 220, 55, 1.2),
        ("bambu_pla_matte_mandarin_orange", "Matte Mandarin Orange", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#F99963", 220, 55, 1.0),
        ("bambu_pla_matte_lemon_yellow", "Matte Lemon Yellow", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#F7D959", 220, 55, 1.0),
        ("bambu_pla_matte_grass_green", "Matte Grass Green", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#61C680", 220, 55, 1.0),
        ("bambu_pla_matte_dark_green", "Matte Dark Green", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#68724D", 220, 55, 1.1),
        ("bambu_pla_matte_ice_blue", "Matte Ice Blue", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#A3D8E1", 220, 55, 1.0),
        ("bambu_pla_matte_marine_blue", "Matte Marine Blue", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#0078BF", 220, 55, 1.1),
        ("bambu_pla_matte_lilac_purple", "Matte Lilac Purple", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#AE96D4", 220, 55, 1.0),
        ("bambu_pla_matte_sakura_pink", "Matte Sakura Pink", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#E8AFCF", 220, 55, 1.0),
        ("bambu_pla_matte_ash_gray", "Matte Ash Gray", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#9B9EA0", 220, 55, 1.0),
        ("bambu_pla_matte_latte_brown", "Matte Latte Brown", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#D3B7A7", 220, 55, 1.0),
        ("bambu_pla_matte_dark_brown", "Matte Dark Brown", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#7D6556", 220, 55, 1.1),
        ("bambu_pla_matte_desert_tan", "Matte Desert Tan", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#E8DBB7", 220, 55, 0.9),
        ("bambu_pla_matte_terracotta", "Matte Terracotta", "Bambu Lab", "PLA Matte", "PLA", bambu_pla_matte, "#B15533", 220, 55, 1.1),

        # Bambu Lab PLA Silk
        ("bambu_pla_silk_gold", "Silk Gold", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#F4A925", 230, 55, 1.1),
        ("bambu_pla_silk_silver", "Silk Silver", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#C8C8C8", 230, 55, 1.0),
        ("bambu_pla_silk_copper", "Silk Copper", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#AA6443", 230, 55, 1.1),
        ("bambu_pla_silk_candy_red", "Silk Candy Red", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#D02727", 230, 55, 1.2),
        ("bambu_pla_silk_blue", "Silk Blue", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#008BDA", 230, 55, 1.1),
        ("bambu_pla_silk_purple", "Silk Purple", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#8671CB", 230, 55, 1.1),
        ("bambu_pla_silk_mint", "Silk Mint", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#96DCB9", 230, 55, 1.0),
        ("bambu_pla_silk_rose_gold", "Silk Rose Gold", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#BA9594", 230, 55, 1.0),
        ("bambu_pla_silk_white", "Silk White", "Bambu Lab", "PLA Silk", "PLA", bambu_pla_silk, "#F5F5F5", 230, 55, 1.0),

        # Bambu Lab PETG HF / Basic
        ("bambu_petg_hf_white", "PETG HF White", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#FFFFFF", 245, 70, 1.0),
        ("bambu_petg_hf_black", "PETG HF Black", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#141414", 245, 70, 1.3),
        ("bambu_petg_hf_red", "PETG HF Red", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#BC0900", 245, 70, 1.2),
        ("bambu_petg_hf_orange", "PETG HF Orange", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#FF6A13", 245, 70, 1.1),
        ("bambu_petg_hf_yellow", "PETG HF Yellow", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#F2D200", 245, 70, 1.0),
        ("bambu_petg_hf_green", "PETG HF Green", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#00AE42", 245, 70, 1.1),
        ("bambu_petg_hf_blue", "PETG HF Blue", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#0056B8", 245, 70, 1.2),
        ("bambu_petg_hf_gray", "PETG HF Gray", "Bambu Lab", "PETG HF", "PETG", bambu_petg_hf, "#8E9089", 245, 70, 1.0),
        ("bambu_petg_basic_lake_blue", "PETG Lake Blue", "Bambu Lab", "PETG Basic", "PETG", bambu_petg_basic, "#1F79E5", 250, 70, 1.1),

        # Generic filaments
        ("generic_pla_white", "Generic PLA White", "Generic", "Generic PLA", "PLA", generic_pla, "#FFFFFF", 220, 55, 1.0),
        ("generic_pla_black", "Generic PLA Black", "Generic", "Generic PLA", "PLA", generic_pla, "#1A1A1A", 220, 55, 1.3),
        ("generic_pla_red", "Generic PLA Red", "Generic", "Generic PLA", "PLA", generic_pla, "#D32F2F", 220, 55, 1.2),
        ("generic_pla_blue", "Generic PLA Blue", "Generic", "Generic PLA", "PLA", generic_pla, "#1976D2", 220, 55, 1.1),
        ("generic_pla_green", "Generic PLA Green", "Generic", "Generic PLA", "PLA", generic_pla, "#388E3C", 220, 55, 1.1),
        ("generic_pla_yellow", "Generic PLA Yellow", "Generic", "Generic PLA", "PLA", generic_pla, "#FBC02D", 220, 55, 1.0),
        ("generic_petg_white", "Generic PETG White", "Generic", "Generic PETG", "PETG", generic_petg, "#F5F5F5", 250, 70, 1.0),
        ("generic_petg_black", "Generic PETG Black", "Generic", "Generic PETG", "PETG", generic_petg, "#1A1A1A", 250, 70, 1.3),
    ]
    return tuple(
        FilamentPreset(
            id=row[0],
            name=row[1],
            vendor=row[2],
            series=row[3],
            filament_type=row[4],
            filament_settings_id=row[5],
            color_hex=normalize_hex_color(row[6]),
            nozzle_temp_c=row[7],
            bed_temp_c=row[8],
            flush_multiplier=row[9],
        )
        for row in rows
    )


FILAMENT_PRESETS: tuple[FilamentPreset, ...] = _make_presets()
_PRESET_BY_ID: dict[str, FilamentPreset] = {p.id: p for p in FILAMENT_PRESETS}


def list_presets(series: str | None = None) -> list[FilamentPreset]:
    """Return all filament presets, optionally filtered by series name."""
    if series is None:
        return list(FILAMENT_PRESETS)
    needle = series.strip().lower()
    return [p for p in FILAMENT_PRESETS if p.series.lower() == needle]


def presets_by_series() -> dict[str, list[FilamentPreset]]:
    """Group all filament presets by their filament series."""
    grouped: dict[str, list[FilamentPreset]] = {}
    for preset in FILAMENT_PRESETS:
        grouped.setdefault(preset.series, []).append(preset)
    return grouped


def get_preset(preset_id: str) -> FilamentPreset:
    """Lookup a filament preset by ID or case-insensitive display name."""
    key = preset_id.strip()
    if key in _PRESET_BY_ID:
        return _PRESET_BY_ID[key]
    low = key.lower()
    for preset in FILAMENT_PRESETS:
        if preset.id.lower() == low or preset.name.lower() == low:
            return preset
    raise KeyError(f"Unknown filament preset: {preset_id!r}")


def match_closest_preset(
    color_hex: str, filament_type: str | None = None
) -> FilamentPreset:
    """Return the closest filament preset by Euclidean RGB distance."""
    target_r, target_g, target_b = hex_to_rgb_u8(color_hex)
    candidates = [
        p
        for p in FILAMENT_PRESETS
        if filament_type is None or p.filament_type.upper() == filament_type.upper()
    ]
    if not candidates:
        candidates = list(FILAMENT_PRESETS)

    def _dist(preset: FilamentPreset) -> tuple[int, str]:
        pr, pg, pb = hex_to_rgb_u8(preset.color_hex)
        d2 = (pr - target_r) ** 2 + (pg - target_g) ** 2 + (pb - target_b) ** 2
        return (d2, preset.id)

    return min(candidates, key=_dist)


@dataclass(slots=True)
class SpoolSlot:
    """One loaded AMS spool slot (index 0..15, corresponding to extruder 1..16)."""

    slot_index: int
    name: str
    color_hex: str
    filament_type: str = "PLA"
    vendor: str = "Bambu Lab"
    filament_settings_id: str = "Bambu PLA Basic @BBL X1C"
    preset_id: str | None = None
    prompt: str = ""
    reference_image_b64: str | None = None
    nozzle_temp_c: int = 220
    bed_temp_c: int = 55
    flush_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.slot_index <= 15:
            raise ValueError(f"slot_index must be in 0..15, got {self.slot_index}")
        self.color_hex = normalize_hex_color(self.color_hex)
        self.filament_type = self.filament_type.strip().upper() or "PLA"

    @property
    def extruder_id(self) -> int:
        """1-based extruder index used in Bambu Studio model_settings.config."""
        return self.slot_index + 1

    @property
    def ams_unit(self) -> int:
        """1-based AMS hub unit (1..4)."""
        return (self.slot_index // 4) + 1

    @property
    def ams_bay(self) -> int:
        """1-based tray inside an AMS unit (1..4)."""
        return (self.slot_index % 4) + 1

    @property
    def ams_label(self) -> str:
        """Human-friendly AMS bay label such as ``A1`` .. ``D4``."""
        unit_letter = chr(ord("A") + (self.slot_index // 4))
        return f"{unit_letter}{self.ams_bay}"

    @property
    def rgb_u8(self) -> tuple[int, int, int]:
        return hex_to_rgb_u8(self.color_hex)

    @property
    def rgb_f32(self) -> tuple[float, float, float]:
        return hex_to_rgb_f32(self.color_hex)

    @classmethod
    def from_preset(
        cls,
        slot_index: int,
        preset: FilamentPreset | str,
        prompt: str = "",
        reference_image_b64: str | None = None,
    ) -> SpoolSlot:
        """Construct a ``SpoolSlot`` from a ``FilamentPreset`` or preset ID."""
        resolved = get_preset(preset) if isinstance(preset, str) else preset
        return cls(
            slot_index=slot_index,
            name=resolved.name,
            color_hex=resolved.color_hex,
            filament_type=resolved.filament_type,
            vendor=resolved.vendor,
            filament_settings_id=resolved.filament_settings_id,
            preset_id=resolved.id,
            prompt=prompt or resolved.default_prompt,
            reference_image_b64=reference_image_b64,
            nozzle_temp_c=resolved.nozzle_temp_c,
            bed_temp_c=resolved.bed_temp_c,
            flush_multiplier=resolved.flush_multiplier,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "extruder_id": self.extruder_id,
            "ams_label": self.ams_label,
            "name": self.name,
            "color_hex": self.color_hex,
            "filament_type": self.filament_type,
            "vendor": self.vendor,
            "filament_settings_id": self.filament_settings_id,
            "preset_id": self.preset_id,
            "prompt": self.prompt,
            "reference_image_b64": self.reference_image_b64,
            "nozzle_temp_c": self.nozzle_temp_c,
            "bed_temp_c": self.bed_temp_c,
            "flush_multiplier": self.flush_multiplier,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpoolSlot:
        return cls(
            slot_index=int(data["slot_index"]),
            name=str(data.get("name") or f"Spool {int(data['slot_index']) + 1}"),
            color_hex=str(data["color_hex"]),
            filament_type=str(data.get("filament_type", "PLA")),
            vendor=str(data.get("vendor", "Bambu Lab")),
            filament_settings_id=str(
                data.get("filament_settings_id", "Bambu PLA Basic @BBL X1C")
            ),
            preset_id=data.get("preset_id"),
            prompt=str(data.get("prompt", "")),
            reference_image_b64=data.get("reference_image_b64"),
            nozzle_temp_c=int(data.get("nozzle_temp_c", 220)),
            bed_temp_c=int(data.get("bed_temp_c", 55)),
            flush_multiplier=float(data.get("flush_multiplier", 1.0)),
        )


@dataclass(slots=True)
class SpoolRack:
    """Collection of 1 to 16 AMS spool slots."""

    name: str
    slots: list[SpoolSlot] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 1 <= len(self.slots) <= 16:
            raise ValueError(f"SpoolRack requires 1..16 slots, got {len(self.slots)}")
        self.slots = sorted(self.slots, key=lambda s: s.slot_index)
        seen: set[int] = set()
        for slot in self.slots:
            if slot.slot_index in seen:
                raise ValueError(f"Duplicate slot_index {slot.slot_index} in SpoolRack")
            seen.add(slot.slot_index)

    def reindex_contiguous(self) -> SpoolRack:
        """Return a copy with slot_index renumbered ``0..len(slots)-1``."""
        updated = [
            SpoolSlot(
                slot_index=idx,
                name=s.name,
                color_hex=s.color_hex,
                filament_type=s.filament_type,
                vendor=s.vendor,
                filament_settings_id=s.filament_settings_id,
                preset_id=s.preset_id,
                prompt=s.prompt,
                reference_image_b64=s.reference_image_b64,
                nozzle_temp_c=s.nozzle_temp_c,
                bed_temp_c=s.bed_temp_c,
                flush_multiplier=s.flush_multiplier,
            )
            for idx, s in enumerate(self.slots)
        ]
        return SpoolRack(name=self.name, slots=updated)

    @property
    def colors_hex(self) -> list[str]:
        return [s.color_hex for s in self.slots]

    @property
    def prompts(self) -> list[str]:
        return [s.prompt for s in self.slots]

    def get_slot(self, slot_index: int) -> SpoolSlot:
        for slot in self.slots:
            if slot.slot_index == slot_index:
                return slot
        raise KeyError(f"Slot {slot_index} not found in rack {self.name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "slot_count": len(self.slots),
            "slots": [s.to_dict() for s in self.slots],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpoolRack:
        slots = [SpoolSlot.from_dict(item) for item in data["slots"]]
        return cls(name=str(data.get("name", "Custom Rack")), slots=slots)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> SpoolRack:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


_DEFAULT_16_SEQUENCE: tuple[tuple[str, str], ...] = (
    ("bambu_pla_basic_red", "scales, armor, primary body"),
    ("bambu_pla_basic_jade_white", "horns, teeth, belly, trim"),
    ("bambu_pla_basic_black", "eyes, claws, belt, outline"),
    ("bambu_pla_silk_gold", "wings, emblem, crown, gold details"),
    ("bambu_pla_basic_cobalt_blue", "visor, crystal, cape"),
    ("bambu_pla_basic_bambu_green", "leaves, scales, moss"),
    ("bambu_pla_basic_orange", "flame, beak, accent"),
    ("bambu_pla_basic_silver", "metal, joints, blade"),
    ("bambu_pla_matte_charcoal", "shadow, base, boots"),
    ("bambu_pla_basic_yellow", "lightning, star, crest"),
    ("bambu_pla_basic_purple", "rune, cloak, mystic"),
    ("bambu_pla_matte_latte_brown", "fur, wood, leather"),
    ("bambu_pla_basic_cyan", "glow, energy, water"),
    ("bambu_pla_matte_sakura_pink", "cheek, blossom, tongue"),
    ("bambu_pla_basic_dark_gray", "stone, rock, chassis"),
    ("bambu_pla_matte_desert_tan", "sand, bone, horn"),
)


def default_rack(num_slots: int = 4, name: str | None = None) -> SpoolRack:
    """Create a default 4, 8, or 16-spool (or arbitrary 1..16) Bambu Lab AMS rack."""
    if not 1 <= num_slots <= 16:
        raise ValueError(f"num_slots must be in 1..16, got {num_slots}")
    slots = [
        SpoolSlot.from_preset(idx, preset_id, prompt=prompt)
        for idx, (preset_id, prompt) in enumerate(_DEFAULT_16_SEQUENCE[:num_slots])
    ]
    return SpoolRack(name=name or f"Bambu AMS {num_slots}-Spool", slots=slots)


def parse_spools_spec(spec: str, name: str = "CLI Rack") -> SpoolRack:
    """Parse CLI spool spec strings like ``\"#1A1A1A:eyes,belt;#C12E1F:scales\"``.

    Each semicolon-separated entry accepts:
      - ``#RRGGBB[:prompt[:filament_type]]``
      - ``preset_id[:prompt]``
    """
    entries = [chunk.strip() for chunk in spec.split(";") if chunk.strip()]
    if not entries:
        raise ValueError("Spool specification string cannot be empty")
    if len(entries) > 16:
        raise ValueError(f"Maximum 16 AMS spool slots supported, got {len(entries)}")

    slots: list[SpoolSlot] = []
    for idx, entry in enumerate(entries):
        parts = entry.split(":")
        head = parts[0].strip()
        prompt = parts[1].strip() if len(parts) >= 2 else ""
        explicit_type = parts[2].strip().upper() if len(parts) >= 3 and parts[2].strip() else None

        if _HEX_RE.match(head):
            color_hex = normalize_hex_color(head)
            matched = match_closest_preset(color_hex, filament_type=explicit_type)
            use_type = explicit_type or matched.filament_type
            settings_id = (
                matched.filament_settings_id
                if explicit_type is None or explicit_type == matched.filament_type
                else f"Generic {use_type} @BBL X1C"
            )
            slots.append(
                SpoolSlot(
                    slot_index=idx,
                    name=matched.name if matched.color_hex == color_hex else f"Custom {color_hex}",
                    color_hex=color_hex,
                    filament_type=use_type,
                    vendor=matched.vendor if matched.color_hex == color_hex else "Generic",
                    filament_settings_id=settings_id,
                    preset_id=matched.id if matched.color_hex == color_hex else None,
                    prompt=prompt,
                    nozzle_temp_c=matched.nozzle_temp_c,
                    bed_temp_c=matched.bed_temp_c,
                    flush_multiplier=matched.flush_multiplier,
                )
            )
        else:
            slots.append(SpoolSlot.from_preset(idx, head, prompt=prompt))

    return SpoolRack(name=name, slots=slots)
