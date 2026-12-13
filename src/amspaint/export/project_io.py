"""Save and load ``.amspaint`` project files (JSON with compact zlib+base64 arrays)."""

from __future__ import annotations

import base64
import json
import zlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from amspaint.presets.spools import SpoolRack

PROJECT_SCHEMA_VERSION = "1.0"


def _encode_array_b64(arr: np.ndarray, dtype: np.dtype[Any] | type[Any]) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(arr, dtype=dtype)
    compressed = zlib.compress(contiguous.tobytes(), level=6)
    return {
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "zlib_b64": base64.b64encode(compressed).decode("ascii"),
    }


def _decode_array_b64(payload: dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(payload["zlib_b64"]))
    arr = np.frombuffer(raw, dtype=np.dtype(payload["dtype"]))
    return arr.reshape(tuple(int(d) for d in payload["shape"])).copy()


@dataclass(slots=True)
class AmspaintProject:
    """Serializable AMSPaint project snapshot for resuming edits & slider tuning."""

    mesh_name: str
    rack: SpoolRack
    face_slots: np.ndarray
    raw_face_slots: np.ndarray | None = None
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    layer_height_mm: float = 0.20
    min_faces: int = 12
    min_area_mm2: float = 4.0
    target_swaps_slider: float = 0.5
    flush_grams_per_swap: float = 0.45
    source_mesh_path: str | None = None
    region_metadata: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    version: str = PROJECT_SCHEMA_VERSION

    def to_dict(self, include_geometry: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "created_at": self.created_at,
            "mesh_name": self.mesh_name,
            "source_mesh_path": self.source_mesh_path,
            "rack": self.rack.to_dict(),
            "optimize_params": {
                "layer_height_mm": self.layer_height_mm,
                "min_faces": self.min_faces,
                "min_area_mm2": self.min_area_mm2,
                "target_swaps_slider": self.target_swaps_slider,
                "flush_grams_per_swap": self.flush_grams_per_swap,
            },
            "face_slots": _encode_array_b64(self.face_slots, np.int32),
            "raw_face_slots": (
                _encode_array_b64(self.raw_face_slots, np.int32)
                if self.raw_face_slots is not None
                else None
            ),
            "region_metadata": self.region_metadata,
        }
        if include_geometry and self.vertices is not None and self.faces is not None:
            payload["geometry"] = {
                "vertices": _encode_array_b64(self.vertices, np.float32),
                "faces": _encode_array_b64(self.faces, np.int32),
            }
        else:
            payload["geometry"] = None
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AmspaintProject:
        rack = SpoolRack.from_dict(data["rack"])
        raw_slots_data = data.get("raw_face_slots")
        face_slots_data = data["face_slots"]
        face_slots = (
            _decode_array_b64(face_slots_data)
            if isinstance(face_slots_data, dict)
            else np.asarray(face_slots_data, dtype=np.int32)
        )
        raw_face_slots = (
            _decode_array_b64(raw_slots_data)
            if isinstance(raw_slots_data, dict)
            else (
                np.asarray(raw_slots_data, dtype=np.int32)
                if raw_slots_data is not None
                else None
            )
        )

        geom = data.get("geometry")
        vertices = _decode_array_b64(geom["vertices"]) if geom else None
        faces = _decode_array_b64(geom["faces"]) if geom else None
        opt = data.get("optimize_params", {})

        return cls(
            mesh_name=str(data.get("mesh_name", "model")),
            rack=rack,
            face_slots=face_slots,
            raw_face_slots=raw_face_slots,
            vertices=vertices,
            faces=faces,
            layer_height_mm=float(opt.get("layer_height_mm", 0.20)),
            min_faces=int(opt.get("min_faces", 12)),
            min_area_mm2=float(opt.get("min_area_mm2", 4.0)),
            target_swaps_slider=float(opt.get("target_swaps_slider", 0.5)),
            flush_grams_per_swap=float(opt.get("flush_grams_per_swap", 0.45)),
            source_mesh_path=data.get("source_mesh_path"),
            region_metadata=list(data.get("region_metadata", [])),
            created_at=str(
                data.get("created_at", datetime.now(UTC).isoformat())
            ),
            version=str(data.get("version", PROJECT_SCHEMA_VERSION)),
        )


def save_amspaint_project(
    project: AmspaintProject,
    path: str | Path,
    include_geometry: bool = True,
) -> Path:
    """Write an ``AmspaintProject`` to disk as ``.amspaint`` JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(project.to_dict(include_geometry=include_geometry), indent=2),
        encoding="utf-8",
    )
    return out_path


def load_amspaint_project(path: str | Path) -> AmspaintProject:
    """Load an ``AmspaintProject`` from a ``.amspaint`` JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return AmspaintProject.from_dict(raw)
