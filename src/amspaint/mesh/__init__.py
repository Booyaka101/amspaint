"""Mesh loading, cleanup, normalization, decimation proxy, and label projection."""

from amspaint.mesh.loader import (
    MeshBundle,
    MeshLoadError,
    MeshStats,
    ProgressCallback,
    load_and_prepare_mesh,
    project_face_labels,
)

__all__ = [
    "MeshBundle",
    "MeshLoadError",
    "MeshStats",
    "ProgressCallback",
    "load_and_prepare_mesh",
    "project_face_labels",
]
