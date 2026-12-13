"""Robust STL/OBJ/3MF mesh loading, cleanup, normalization, and decimation proxy."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ProgressCallback = Callable[[str, float, str], None]

SUPPORTED_EXTENSIONS = {".stl", ".obj", ".3mf", ".ply", ".off", ".glb", ".gltf"}


class MeshLoadError(ValueError):
    """Raised when a mesh file cannot be loaded or contains no valid geometry."""


@dataclass(frozen=True, slots=True)
class MeshStats:
    """Summary statistics collected during mesh loading and preparation."""

    source_path: str
    file_format: str
    raw_vertices: int
    raw_faces: int
    cleaned_vertices: int
    cleaned_faces: int
    proxy_vertices: int
    proxy_faces: int
    degenerate_faces_removed: int
    duplicate_faces_removed: int
    is_decimated: bool
    is_watertight: bool
    manifold_repaired: bool
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    extents_mm: tuple[float, float, float]
    surface_area_mm2: float


@dataclass(slots=True)
class MeshBundle:
    """Prepared full-resolution and normalized proxy meshes with label projection."""

    full_mesh: trimesh.Trimesh
    proxy_mesh: trimesh.Trimesh
    norm_center: np.ndarray
    norm_scale: float
    is_decimated: bool
    stats: MeshStats

    def normalize_points(self, points: np.ndarray) -> np.ndarray:
        """Transform world-space points into normalized [-1, 1]^3 proxy space."""
        pts = np.asarray(points, dtype=np.float64)
        return (pts - self.norm_center[None, :]) / self.norm_scale

    def denormalize_points(self, points: np.ndarray) -> np.ndarray:
        """Transform normalized [-1, 1]^3 points back to world-space coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        return pts * self.norm_scale + self.norm_center[None, :]

    def project_labels_to_full(
        self,
        proxy_labels: np.ndarray,
        *,
        normal_weight: float = 0.25,
    ) -> np.ndarray:
        """Map per-face labels from proxy_mesh back onto full_mesh triangles."""
        labels = np.asarray(proxy_labels, dtype=np.int32)
        if labels.ndim != 1 or len(labels) != len(self.proxy_mesh.faces):
            raise ValueError(
                f"Expected proxy_labels of shape ({len(self.proxy_mesh.faces)},), got {labels.shape}"
            )
        if not self.is_decimated and len(labels) == len(self.full_mesh.faces):
            return labels.copy()

        full_centroids_norm = self.normalize_points(self.full_mesh.triangles_center)
        proxy_centroids_norm = np.asarray(self.proxy_mesh.triangles_center, dtype=np.float64)
        return project_face_labels(
            proxy_centroids=proxy_centroids_norm,
            proxy_normals=np.asarray(self.proxy_mesh.face_normals, dtype=np.float64),
            proxy_labels=labels,
            full_centroids=full_centroids_norm,
            full_normals=np.asarray(self.full_mesh.face_normals, dtype=np.float64),
            normal_weight=normal_weight,
        )


def _emit(
    progress_cb: ProgressCallback | None,
    stage: str,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))), message)


def _load_raw_trimesh(path: Path) -> trimesh.Trimesh:
    if not path.exists():
        raise MeshLoadError(f"Mesh file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise MeshLoadError(
            f"Unsupported mesh format '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        loaded = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:
        raise MeshLoadError(f"Failed to load mesh '{path.name}': {exc}") from exc

    if isinstance(loaded, trimesh.Scene):
        meshes = [
            geom
            for geom in loaded.dump(concatenate=False)
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0
        ]
        if not meshes:
            raise MeshLoadError(f"Mesh scene '{path.name}' contains no triangle geometry.")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise MeshLoadError(f"Loaded object from '{path.name}' is not a triangle mesh: {type(loaded)}")

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise MeshLoadError(f"Mesh '{path.name}' has 0 vertices or 0 faces.")
    return mesh


def _clean_mesh(
    mesh: trimesh.Trimesh,
    *,
    repair_manifold: bool,
) -> tuple[trimesh.Trimesh, int, int, bool]:
    cleaned = mesh.copy()

    # Drop non-finite vertices/faces first
    cleaned.remove_infinite_values()

    # Merge duplicate vertices (critical for STL triangle soups so face adjacency works)
    cleaned.merge_vertices(merge_tex=False, merge_norm=False)

    # Remove degenerate faces (zero area or repeated vertex indices)
    before_degen = len(cleaned.faces)
    nondegenerate_mask = cleaned.nondegenerate_faces(height=1e-10)
    degen_removed = int(before_degen - int(np.count_nonzero(nondegenerate_mask)))
    if degen_removed > 0:
        cleaned.update_faces(nondegenerate_mask)

    # Remove duplicate faces (order-invariant)
    before_dup = len(cleaned.faces)
    unique_mask = cleaned.unique_faces()
    dup_removed = int(before_dup - int(np.count_nonzero(unique_mask)))
    if dup_removed > 0:
        cleaned.update_faces(unique_mask)

    cleaned.remove_unreferenced_vertices()

    if len(cleaned.faces) == 0 or len(cleaned.vertices) == 0:
        raise MeshLoadError("All faces were degenerate or invalid after cleanup.")

    manifold_repaired = False
    if repair_manifold:
        cleaned, manifold_repaired = _repair_manifold(cleaned)

    # Ensure outward/consistent normals where possible without crashing on non-manifold parts
    try:
        if cleaned.is_watertight and cleaned.volume < 0:
            cleaned.invert()
        trimesh.repair.fix_normals(cleaned, multibody=True)
    except Exception:
        pass

    return cleaned, degen_removed, dup_removed, manifold_repaired


def _repair_manifold(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, bool]:
    """Attempt lightweight manifold & hole repair via PyMeshLab or trimesh."""
    try:
        import pymeshlab  # type: ignore[import-untyped]

        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                face_matrix=np.asarray(mesh.faces, dtype=np.int32),
            )
        )
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_null_faces()
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_close_holes(maxholesize=30)
        repaired_ml = ms.current_mesh()
        verts = np.asarray(repaired_ml.vertex_matrix(), dtype=np.float64)
        faces = np.asarray(repaired_ml.face_matrix(), dtype=np.int64)
        if len(verts) > 0 and len(faces) > 0:
            repaired = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            return repaired, True
    except Exception:
        pass

    repaired = mesh.copy()
    try:
        trimesh.repair.fill_holes(repaired)
        trimesh.repair.fix_winding(repaired)
        return repaired, True
    except Exception:
        return mesh, False


def _decimate_mesh(
    normalized_mesh: trimesh.Trimesh,
    target_faces: int,
) -> trimesh.Trimesh:
    """Decimate normalized mesh down to ~target_faces using PyMeshLab or trimesh fallback."""
    try:
        import pymeshlab  # type: ignore[import-untyped]

        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=np.asarray(normalized_mesh.vertices, dtype=np.float64),
                face_matrix=np.asarray(normalized_mesh.faces, dtype=np.int32),
            )
        )
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(target_faces),
            preservenormal=True,
            preservetopology=True,
            preserveboundary=True,
            optimalplacement=True,
            planarquadric=True,
        )
        dec_ml = ms.current_mesh()
        verts = np.asarray(dec_ml.vertex_matrix(), dtype=np.float64)
        faces = np.asarray(dec_ml.face_matrix(), dtype=np.int64)
        if len(verts) > 0 and len(faces) > 0:
            decimated = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            decimated.remove_unreferenced_vertices()
            return decimated
    except Exception as exc:
        warnings.warn(
            f"PyMeshLab decimation failed ({exc}); falling back to trimesh simplification.",
            RuntimeWarning,
            stacklevel=2,
        )

    try:
        decimated = normalized_mesh.simplify_quadric_decimation(face_count=int(target_faces))
        decimated.remove_unreferenced_vertices()
        if len(decimated.faces) > 0:
            return decimated
    except Exception as exc:
        warnings.warn(
            f"Trimesh quadric decimation unavailable ({exc}); using full-resolution proxy.",
            RuntimeWarning,
            stacklevel=2,
        )

    return normalized_mesh.copy()


def project_face_labels(
    *,
    proxy_centroids: np.ndarray,
    proxy_normals: np.ndarray,
    proxy_labels: np.ndarray,
    full_centroids: np.ndarray,
    full_normals: np.ndarray,
    normal_weight: float = 0.25,
    k_neighbors: int = 6,
) -> np.ndarray:
    """Project per-face labels from decimated proxy triangles onto full-res triangles.

    Uses a KD-tree over proxy face centroids and optionally prefers candidates whose
    face normals align with the target full-resolution triangle (preventing bleed across
    thin walls).
    """
    if len(proxy_centroids) == 0 or len(full_centroids) == 0:
        return np.empty(len(full_centroids), dtype=np.int32)

    k = max(1, min(int(k_neighbors), len(proxy_centroids)))
    tree = cKDTree(proxy_centroids)
    dists, indices = tree.query(full_centroids, k=k, workers=-1)

    if k == 1:
        return proxy_labels[np.asarray(indices, dtype=np.int64)].astype(np.int32, copy=False)

    dists = np.asarray(dists, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)

    if normal_weight <= 0.0:
        return proxy_labels[indices[:, 0]].astype(np.int32, copy=False)

    # Normalize distance scale locally by nearest neighbor distance + epsilon
    # Score = normalized_dist + normal_weight * (1 - cos_sim)
    scale = np.maximum(dists[:, :1], 1e-4)
    rel_dists = (dists - dists[:, :1]) / scale

    cand_normals = proxy_normals[indices]  # (F_full, k, 3)
    cos_sim = np.einsum("fi,fki->fk", full_normals, cand_normals)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    # Strongly penalize opposite-facing normals (>90 deg) when a close alternative exists
    normal_penalty = 1.0 - cos_sim
    scores = rel_dists + float(normal_weight) * normal_penalty

    best_k = np.argmin(scores, axis=1)
    best_proxy_idx = indices[np.arange(len(full_centroids)), best_k]
    return proxy_labels[best_proxy_idx].astype(np.int32, copy=False)


def load_and_prepare_mesh(
    path: str | Path,
    *,
    decimate_threshold: int = 100_000,
    proxy_target_faces: int = 70_000,
    repair_manifold: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> MeshBundle:
    """Load STL/OBJ/3MF mesh, clean geometry, normalize proxy, and decimate if >threshold."""
    mesh_path = Path(path)
    _emit(progress_cb, "mesh_load", 0.05, f"Loading {mesh_path.name}...")

    raw = _load_raw_trimesh(mesh_path)
    raw_verts = len(raw.vertices)
    raw_faces = len(raw.faces)

    _emit(progress_cb, "mesh_clean", 0.30, f"Cleaning {raw_faces:,} triangles...")
    full_mesh, degen_removed, dup_removed, manifold_repaired = _clean_mesh(
        raw, repair_manifold=repair_manifold
    )

    bounds = np.asarray(full_mesh.bounds, dtype=np.float64)
    bmin = bounds[0]
    bmax = bounds[1]
    extents = bmax - bmin
    norm_center = 0.5 * (bmin + bmax)
    norm_scale = float(max(np.max(extents) * 0.5, 1e-8))

    norm_vertices = (np.asarray(full_mesh.vertices, dtype=np.float64) - norm_center[None, :]) / norm_scale
    normalized_full = trimesh.Trimesh(
        vertices=norm_vertices,
        faces=np.asarray(full_mesh.faces, dtype=np.int64),
        process=False,
    )

    is_decimated = False
    if len(normalized_full.faces) > int(decimate_threshold):
        _emit(
            progress_cb,
            "mesh_decimate",
            0.65,
            f"Decimating {len(normalized_full.faces):,} faces to ~{proxy_target_faces:,} proxy faces...",
        )
        proxy_mesh = _decimate_mesh(normalized_full, target_faces=int(proxy_target_faces))
        is_decimated = len(proxy_mesh.faces) < len(normalized_full.faces)
    else:
        proxy_mesh = normalized_full

    # Warm up face_normals and face_adjacency on proxy_mesh
    _ = proxy_mesh.face_normals

    stats = MeshStats(
        source_path=str(mesh_path),
        file_format=mesh_path.suffix.lower().lstrip("."),
        raw_vertices=raw_verts,
        raw_faces=raw_faces,
        cleaned_vertices=len(full_mesh.vertices),
        cleaned_faces=len(full_mesh.faces),
        proxy_vertices=len(proxy_mesh.vertices),
        proxy_faces=len(proxy_mesh.faces),
        degenerate_faces_removed=degen_removed,
        duplicate_faces_removed=dup_removed,
        is_decimated=is_decimated,
        is_watertight=bool(full_mesh.is_watertight),
        manifold_repaired=manifold_repaired,
        bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        extents_mm=(float(extents[0]), float(extents[1]), float(extents[2])),
        surface_area_mm2=float(full_mesh.area),
    )

    _emit(
        progress_cb,
        "mesh_ready",
        1.0,
        f"Ready: {stats.cleaned_faces:,} full faces, {stats.proxy_faces:,} proxy faces.",
    )

    return MeshBundle(
        full_mesh=full_mesh,
        proxy_mesh=proxy_mesh,
        norm_center=norm_center,
        norm_scale=norm_scale,
        is_decimated=is_decimated,
        stats=stats,
    )
