"""Robust STL/OBJ/3MF/PLY/GLB mesh loading, color extraction, cleanup, and decimation proxy."""

from __future__ import annotations

import json
import struct
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

ProgressCallback = Callable[[str, float, str], None]

SUPPORTED_EXTENSIONS = {".stl", ".obj", ".3mf", ".ply", ".off", ".glb", ".gltf"}
ColorSourceKind = Literal["uv_texture", "vertex_color", "face_color", "none"]
WrapMode = Literal["repeat", "clamp", "mirrored_repeat"]
FACE_MAT_VERTEX_COLOR = -1
FACE_MAT_FACE_COLOR = -2


class MeshLoadError(ValueError):
    """Raised when a mesh file cannot be loaded or contains no valid geometry."""


@dataclass(slots=True)
class MaterialTexture:
    """Single material RGBA texture and PBR/diffuse base color factor."""

    name: str = ""
    image_rgba: Image.Image | None = None
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    wrap_s: WrapMode = "repeat"
    wrap_t: WrapMode = "repeat"


@dataclass(slots=True)
class MeshColorSource:
    """Surface color data preserved from trimesh visuals across mesh cleanup."""

    kind: ColorSourceKind = "none"
    uv: np.ndarray | None = None  # (V, 2) float64 aligned with full_mesh.vertices
    materials: list[MaterialTexture] = field(default_factory=list)
    face_material_ids: np.ndarray | None = None  # (F,) int32 into materials (-1 if none)
    vertex_colors: np.ndarray | None = None  # (V, 4) uint8 RGBA aligned with full_mesh.vertices
    face_colors: np.ndarray | None = None  # (F, 4) uint8 RGBA aligned with full_mesh.faces

    @property
    def has_color(self) -> bool:
        return self.kind != "none"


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
    color_source: MeshColorSource = field(default_factory=MeshColorSource)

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


def emit_progress(
    progress_cb: ProgressCallback | None,
    stage: str,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))), message)


def _normalize_rgba_factor(raw: object) -> tuple[float, float, float, float]:
    """Normalize a trimesh PBR/diffuse color factor to RGBA floats in ``[0.0, 1.0]``."""
    if raw is None:
        return (1.0, 1.0, 1.0, 1.0)
    arr = np.nan_to_num(np.asarray(raw, dtype=np.float64).ravel(), nan=1.0, posinf=1.0, neginf=0.0)
    if arr.size < 3:
        return (1.0, 1.0, 1.0, 1.0)
    raw_arr = np.asarray(raw)
    if np.issubdtype(raw_arr.dtype, np.integer) or float(np.max(arr)) > 1.0:
        arr = arr / 255.0
    r = float(np.clip(arr[0], 0.0, 1.0))
    g = float(np.clip(arr[1], 0.0, 1.0))
    b = float(np.clip(arr[2], 0.0, 1.0))
    a = float(np.clip(arr[3], 0.0, 1.0)) if arr.size >= 4 else 1.0
    return (r, g, b, a)


def _parse_wrap_value(val: object) -> WrapMode:
    if val in (33071, "clamp", "CLAMP", "CLAMP_TO_EDGE"):
        return "clamp"
    if val in (33648, "mirrored_repeat", "MIRRORED_REPEAT"):
        return "mirrored_repeat"
    return "repeat"


def _extract_wrap_mode(mat: object, key: str) -> WrapMode:
    """Extract glTF/OpenGL sampler wrap mode (clamp, mirrored_repeat, repeat) from material metadata."""
    val = getattr(mat, key, None)
    if val is None:
        kwargs = getattr(mat, "kwargs", None)
        if isinstance(kwargs, dict):
            val = kwargs.get(key)
            if val is None and isinstance(kwargs.get("sampler"), dict):
                val = kwargs["sampler"].get(key)
    return _parse_wrap_value(val)


def _read_gltf_material_wraps(
    path: Path,
) -> tuple[dict[str, tuple[WrapMode, WrapMode]], list[tuple[WrapMode, WrapMode]]]:
    """Read glTF 2.0 / GLB sampler wrapS/wrapT metadata that trimesh does not attach to PBRMaterial."""
    suffix = path.suffix.lower()
    if suffix not in (".glb", ".gltf"):
        return {}, []
    try:
        if suffix == ".glb":
            with path.open("rb") as fh:
                header = fh.read(20)
                if len(header) < 20:
                    return {}, []
                magic, _ver, _total, chunk_len, chunk_type = struct.unpack("<5I", header)
                if magic != 0x46546C67 or chunk_type != 0x4E4F534A:
                    return {}, []
                doc = json.loads(fh.read(chunk_len).decode("utf-8"))
        else:
            doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}, []

    samplers = doc.get("samplers") or []
    textures = doc.get("textures") or []
    materials = doc.get("materials") or []
    if not samplers or not textures or not materials:
        return {}, []

    by_name: dict[str, tuple[WrapMode, WrapMode]] = {}
    unnamed: list[tuple[WrapMode, WrapMode]] = []
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness") if isinstance(mat, dict) else None
        bct = pbr.get("baseColorTexture") if isinstance(pbr, dict) else None
        tex_idx = bct.get("index") if isinstance(bct, dict) else None
        if not isinstance(tex_idx, int) or not 0 <= tex_idx < len(textures):
            continue
        sampler_idx = textures[tex_idx].get("sampler") if isinstance(textures[tex_idx], dict) else None
        if isinstance(sampler_idx, int) and 0 <= sampler_idx < len(samplers) and isinstance(samplers[sampler_idx], dict):
            sampler = samplers[sampler_idx]
            wraps: tuple[WrapMode, WrapMode] = (
                _parse_wrap_value(sampler.get("wrapS")),
                _parse_wrap_value(sampler.get("wrapT")),
            )
        else:
            wraps = ("repeat", "repeat")
        mname = str(mat.get("name") or "")
        if mname:
            by_name[mname] = wraps
        else:
            unnamed.append(wraps)
    return by_name, unnamed


def _apply_gltf_wraps(path: Path, color_source: MeshColorSource) -> None:
    """Attach glTF/GLB sampler wrap modes onto loaded MaterialTexture instances."""
    if not color_source.materials:
        return
    by_name, unnamed = _read_gltf_material_wraps(path)
    if not by_name and not unnamed:
        return
    unnamed_iter = iter(unnamed)
    all_wraps = list(by_name.values()) + unnamed
    textured_mats = [m for m in color_source.materials if m.image_rgba is not None]
    for mat in textured_mats:
        wraps: tuple[WrapMode, WrapMode] | None = None
        if mat.name and mat.name in by_name:
            wraps = by_name[mat.name]
        elif not mat.name:
            wraps = next(unnamed_iter, None)
        if wraps is None and len(textured_mats) == 1 and len(all_wraps) == 1:
            wraps = all_wraps[0]
        if wraps is not None:
            mat.wrap_s, mat.wrap_t = wraps


def _to_rgba_u8(arr: np.ndarray) -> np.ndarray:
    """Convert an RGB/RGBA color array to contiguous ``(N, 4)`` uint8 RGBA."""
    c = np.asarray(arr)
    if c.size == 0:
        return np.empty((0, 4), dtype=np.uint8)
    if c.ndim == 1:
        c = c[None, :]
    if np.issubdtype(c.dtype, np.floating):
        cf = np.nan_to_num(c.astype(np.float64, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
        scale = 255.0 if float(np.max(cf)) <= 1.0 else 1.0
        c = np.clip(np.round(cf * scale), 0, 255).astype(np.uint8)
    else:
        c = np.clip(c, 0, 255).astype(np.uint8)
    if c.shape[1] == 3:
        alpha = np.full((c.shape[0], 1), 255, dtype=np.uint8)
        c = np.hstack((c, alpha))
    return np.ascontiguousarray(c[:, :4], dtype=np.uint8)


def _extract_submesh_visual(
    sub: trimesh.Trimesh,
) -> tuple[ColorSourceKind, np.ndarray | None, MaterialTexture | None, np.ndarray | None, np.ndarray | None]:
    """Inspect a single submesh's trimesh visual before any concatenation or cleanup."""
    vis = getattr(sub, "visual", None)
    if vis is None:
        return "none", None, None, None, None

    if isinstance(vis, trimesh.visual.TextureVisuals):
        mat = getattr(vis, "material", None)
        if isinstance(mat, trimesh.visual.material.MultiMaterial):
            sub_mats = getattr(mat, "materials", None)
            mat = sub_mats[0] if sub_mats else None

        img: Image.Image | None = None
        raw_img = None
        if mat is not None:
            raw_img = getattr(mat, "baseColorTexture", None)
            if raw_img is None:
                raw_img = getattr(mat, "image", None)
        if raw_img is None:
            raw_img = getattr(vis, "image", None)
        if isinstance(raw_img, Image.Image):
            img = raw_img.convert("RGBA").copy()

        raw_factor = None
        if mat is not None:
            raw_factor = getattr(mat, "baseColorFactor", None)
            if raw_factor is None:
                raw_factor = getattr(mat, "diffuse", None)
        factor = _normalize_rgba_factor(raw_factor)

        mat_tex = MaterialTexture(
            name=str(getattr(mat, "name", "") or ""),
            image_rgba=img,
            base_color_factor=factor,
            wrap_s=_extract_wrap_mode(mat, "wrapS") if mat is not None else "repeat",
            wrap_t=_extract_wrap_mode(mat, "wrapT") if mat is not None else "repeat",
        )

        raw_uv = getattr(vis, "uv", None)
        uv: np.ndarray | None = None
        if (
            raw_uv is not None
            and np.ndim(raw_uv) == 2
            and len(raw_uv) == len(sub.vertices)
            and raw_uv.shape[1] >= 2
        ):
            uv = np.asarray(raw_uv[:, :2], dtype=np.float64).copy()

        if img is not None and uv is not None:
            return "uv_texture", uv, mat_tex, None, None

        # Solid PBR / MTL material without texture image: represent as face color + material
        if mat is not None and (raw_factor is not None or img is not None or getattr(vis, "defined", False)):
            rgba_u8 = np.array(
                [round(c * 255.0) for c in factor],
                dtype=np.uint8,
            )
            fc = np.broadcast_to(rgba_u8, (len(sub.faces), 4)).copy()
            return "face_color", uv, mat_tex, None, fc
        return "none", None, None, None, None

    if isinstance(vis, trimesh.visual.ColorVisuals) and getattr(vis, "defined", False):
        vkind = getattr(vis, "kind", None)
        if vkind == "vertex":
            raw_vc = getattr(vis, "vertex_colors", None)
            if raw_vc is not None and len(raw_vc) == len(sub.vertices):
                return "vertex_color", None, None, _to_rgba_u8(raw_vc), None
        if vkind == "face":
            raw_fc = getattr(vis, "face_colors", None)
            if raw_fc is not None and len(raw_fc) == len(sub.faces):
                return "face_color", None, None, None, _to_rgba_u8(raw_fc)

    return "none", None, None, None, None


def _combine_submeshes_and_colors(
    submeshes: list[trimesh.Trimesh],
) -> tuple[trimesh.Trimesh, MeshColorSource]:
    """Concatenate scene submeshes while preserving all UVs, materials, and vertex/face colors."""
    extracted = [_extract_submesh_visual(sub) for sub in submeshes]
    kinds = {item[0] for item in extracted}

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_offset = 0
    for sub in submeshes:
        v = np.asarray(sub.vertices, dtype=np.float64)
        f = np.asarray(sub.faces, dtype=np.int64)
        all_v.append(v)
        all_f.append(f + v_offset)
        v_offset += len(v)

    merged_v = np.vstack(all_v)
    merged_f = np.vstack(all_f)
    raw_mesh = trimesh.Trimesh(vertices=merged_v, faces=merged_f, process=False)

    if kinds == {"none"}:
        return raw_mesh, MeshColorSource(kind="none")

    total_v = len(merged_v)
    total_f = len(merged_f)

    if "uv_texture" in kinds:
        uv_all = np.zeros((total_v, 2), dtype=np.float64)
        materials: list[MaterialTexture] = []
        face_mat_ids = np.full(total_f, -1, dtype=np.int32)
        vc_all: np.ndarray | None = None
        fc_all: np.ndarray | None = None
        v_pos = 0
        f_pos = 0
        for sub, (skind, suv, smat, svc, sfc) in zip(submeshes, extracted):
            nv = len(sub.vertices)
            nf = len(sub.faces)
            if suv is not None:
                uv_all[v_pos : v_pos + nv] = suv
            if smat is not None:
                mat_idx = len(materials)
                materials.append(smat)
                face_mat_ids[f_pos : f_pos + nf] = mat_idx
            elif skind == "vertex_color" and svc is not None:
                if vc_all is None:
                    vc_all = np.full((total_v, 4), 255, dtype=np.uint8)
                vc_all[v_pos : v_pos + nv] = svc
                face_mat_ids[f_pos : f_pos + nf] = FACE_MAT_VERTEX_COLOR
            elif skind == "face_color" and sfc is not None:
                if fc_all is None:
                    fc_all = np.full((total_f, 4), 255, dtype=np.uint8)
                fc_all[f_pos : f_pos + nf] = sfc
                face_mat_ids[f_pos : f_pos + nf] = FACE_MAT_FACE_COLOR
            else:
                mat_idx = len(materials)
                materials.append(MaterialTexture(name="default"))
                face_mat_ids[f_pos : f_pos + nf] = mat_idx
            v_pos += nv
            f_pos += nf
        return raw_mesh, MeshColorSource(
            kind="uv_texture",
            uv=uv_all,
            materials=materials,
            face_material_ids=face_mat_ids,
            vertex_colors=vc_all,
            face_colors=fc_all,
        )

    if "vertex_color" in kinds:
        vc_all = np.full((total_v, 4), 255, dtype=np.uint8)
        v_pos = 0
        for sub, (_skind, _suv, smat, svc, sfc) in zip(submeshes, extracted):
            nv = len(sub.vertices)
            if svc is not None:
                vc_all[v_pos : v_pos + nv] = svc
            elif smat is not None:
                rgba_u8 = np.array([round(c * 255.0) for c in smat.base_color_factor], dtype=np.uint8)
                vc_all[v_pos : v_pos + nv] = rgba_u8
            elif sfc is not None and len(sfc) > 0:
                vc_all[v_pos : v_pos + nv] = sfc[0]
            v_pos += nv
        return raw_mesh, MeshColorSource(kind="vertex_color", vertex_colors=vc_all)

    # Pure face_color / multi-material solid colors
    fc_all = np.full((total_f, 4), 255, dtype=np.uint8)
    materials = []
    face_mat_ids = np.full(total_f, -1, dtype=np.int32)
    f_pos = 0
    for sub, (_skind, _suv, smat, _svc, sfc) in zip(submeshes, extracted):
        nf = len(sub.faces)
        if sfc is not None:
            fc_all[f_pos : f_pos + nf] = sfc
        if smat is not None:
            mat_idx = len(materials)
            materials.append(smat)
            face_mat_ids[f_pos : f_pos + nf] = mat_idx
        f_pos += nf
    return raw_mesh, MeshColorSource(
        kind="face_color",
        materials=materials,
        face_material_ids=face_mat_ids if materials else None,
        face_colors=fc_all,
    )


def _load_raw_mesh_and_colors(path: Path) -> tuple[trimesh.Trimesh, MeshColorSource]:
    if not path.exists():
        raise MeshLoadError(f"Mesh file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise MeshLoadError(
            f"Unsupported mesh format '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        loaded = trimesh.load(str(path), process=False)
    except Exception as exc:
        raise MeshLoadError(f"Failed to load mesh '{path.name}': {exc}") from exc

    if isinstance(loaded, trimesh.Scene):
        submeshes = [
            geom
            for geom in loaded.dump(concatenate=False)
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0
        ]
        if not submeshes:
            raise MeshLoadError(f"Mesh scene '{path.name}' contains no triangle geometry.")
        mesh, color_source = _combine_submeshes_and_colors(submeshes)
    elif isinstance(loaded, trimesh.Trimesh):
        if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
            raise MeshLoadError(f"Mesh '{path.name}' has 0 vertices or 0 faces.")
        mesh, color_source = _combine_submeshes_and_colors([loaded])
    else:
        raise MeshLoadError(
            f"Loaded object from '{path.name}' is not a triangle mesh: {type(loaded)}"
        )

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise MeshLoadError(f"Mesh '{path.name}' has 0 vertices or 0 faces.")
    _apply_gltf_wraps(path, color_source)
    return mesh, color_source


def _load_raw_trimesh(path: Path) -> trimesh.Trimesh:
    mesh, _ = _load_raw_mesh_and_colors(path)
    return mesh


def _clean_colored_mesh(
    mesh: trimesh.Trimesh,
    color_source: MeshColorSource,
) -> tuple[trimesh.Trimesh, MeshColorSource, int, int, bool]:
    """Clean geometry while keeping UV seams unmerged and color arrays aligned."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    uv = color_source.uv.copy() if color_source.uv is not None else None
    vc = color_source.vertex_colors.copy() if color_source.vertex_colors is not None else None
    fc = color_source.face_colors.copy() if color_source.face_colors is not None else None
    fmat = color_source.face_material_ids.copy() if color_source.face_material_ids is not None else None

    # 1. Drop faces referencing non-finite vertices or out-of-range indices
    finite_v = np.isfinite(verts).all(axis=1)
    if uv is not None:
        finite_v &= np.isfinite(uv).all(axis=1)
    valid_f = (faces >= 0).all(axis=1) & (faces < len(verts)).all(axis=1)
    valid_f[valid_f] &= finite_v[faces[valid_f]].all(axis=1)
    if not np.all(valid_f):
        faces = faces[valid_f]
        if fc is not None:
            fc = fc[valid_f]
        if fmat is not None:
            fmat = fmat[valid_f]

    if len(faces) == 0:
        raise MeshLoadError("All faces were degenerate or invalid after cleanup.")

    # 2. Merge duplicate vertices while preserving UV seams (merge_tex=False) and color seams
    referenced = np.zeros(len(verts), dtype=bool)
    referenced[faces] = True
    digits_vertex = trimesh.util.decimal_to_digits(trimesh.tol.merge)
    stacked_parts = [verts * (10**digits_vertex)]
    if uv is not None:
        stacked_parts.append(uv * (10**4))
    if vc is not None:
        stacked_parts.append(vc.astype(np.float64))
    stacked = np.column_stack(stacked_parts).round().astype(np.int64)

    u_idx, inv = trimesh.grouping.unique_rows(stacked[referenced], keep_order=True)
    ref_indices = np.nonzero(referenced)[0]
    keep_v = ref_indices[u_idx]
    inv_full = np.zeros(len(verts), dtype=np.int64)
    inv_full[referenced] = inv

    verts = verts[keep_v]
    faces = inv_full[faces]
    if uv is not None:
        uv = uv[keep_v]
    if vc is not None:
        vc = vc[keep_v]

    cleaned = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # 3. Remove degenerate faces with aligned color/material masks
    before_degen = len(cleaned.faces)
    nondegenerate_mask = cleaned.nondegenerate_faces(height=1e-10)
    degen_removed = int(before_degen - int(np.count_nonzero(nondegenerate_mask)))
    if degen_removed > 0:
        cleaned.update_faces(nondegenerate_mask)
        if fc is not None:
            fc = fc[nondegenerate_mask]
        if fmat is not None:
            fmat = fmat[nondegenerate_mask]

    # 4. Remove duplicate faces with aligned color/material masks
    before_dup = len(cleaned.faces)
    unique_mask = cleaned.unique_faces()
    dup_removed = int(before_dup - int(np.count_nonzero(unique_mask)))
    if dup_removed > 0:
        cleaned.update_faces(unique_mask)
        if fc is not None:
            fc = fc[unique_mask]
        if fmat is not None:
            fmat = fmat[unique_mask]

    if len(cleaned.faces) == 0 or len(cleaned.vertices) == 0:
        raise MeshLoadError("All faces were degenerate or invalid after cleanup.")

    # 5. Drop unreferenced vertices while keeping uv / vertex_colors aligned
    ref2 = np.zeros(len(cleaned.vertices), dtype=bool)
    ref2[cleaned.faces] = True
    if not np.all(ref2):
        keep2 = np.flatnonzero(ref2)
        remap = np.full(len(cleaned.vertices), -1, dtype=np.int64)
        remap[keep2] = np.arange(len(keep2), dtype=np.int64)
        cleaned = trimesh.Trimesh(
            vertices=np.asarray(cleaned.vertices, dtype=np.float64)[keep2],
            faces=remap[np.asarray(cleaned.faces, dtype=np.int64)],
            process=False,
        )
        if uv is not None:
            uv = uv[keep2]
        if vc is not None:
            vc = vc[keep2]

    # Skip geometry-only PyMeshLab rebuild when surface colors exist so UVs/colors stay intact.
    try:
        if cleaned.is_watertight and cleaned.volume < 0:
            cleaned.invert()
        trimesh.repair.fix_normals(cleaned, multibody=True)
    except Exception:
        pass

    cleaned_source = MeshColorSource(
        kind=color_source.kind,
        uv=uv,
        materials=list(color_source.materials),
        face_material_ids=fmat,
        vertex_colors=vc,
        face_colors=fc,
    )
    return cleaned, cleaned_source, degen_removed, dup_removed, False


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
    emit_progress(progress_cb, "mesh_load", 0.05, f"Loading {mesh_path.name}...")

    raw, raw_color_source = _load_raw_mesh_and_colors(mesh_path)
    raw_verts = len(raw.vertices)
    raw_faces = len(raw.faces)

    emit_progress(progress_cb, "mesh_clean", 0.30, f"Cleaning {raw_faces:,} triangles...")
    if raw_color_source.has_color:
        full_mesh, color_source, degen_removed, dup_removed, manifold_repaired = _clean_colored_mesh(
            raw, raw_color_source
        )
    else:
        full_mesh, degen_removed, dup_removed, manifold_repaired = _clean_mesh(
            raw, repair_manifold=repair_manifold
        )
        color_source = raw_color_source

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
        emit_progress(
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

    emit_progress(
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
        color_source=color_source,
    )
