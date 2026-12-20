"""Mesh loading, cleanup, color preservation, normalization, decimation proxy, and label projection."""

from amspaint.mesh.loader import (
    ColorSourceKind,
    MaterialTexture,
    MeshBundle,
    MeshColorSource,
    MeshLoadError,
    MeshStats,
    ProgressCallback,
    load_and_prepare_mesh,
    project_face_labels,
)

__all__ = [
    "ColorSourceKind",
    "MaterialTexture",
    "MeshBundle",
    "MeshColorSource",
    "MeshLoadError",
    "MeshStats",
    "ProgressCallback",
    "load_and_prepare_mesh",
    "project_face_labels",
]
