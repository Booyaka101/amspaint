"""CPU-only UV-texture, vertex-color, and face-color quantizer for Bambu Lab AMS spools.

Uses only NumPy, SciPy, Pillow, and trimesh (zero PyTorch/CUDA/HuggingFace dependencies).
Implements:
  - Vectorized IEC sRGB -> linear RGB -> D65 XYZ -> CIE Lab and exact CIEDE2000 matching
  - 7-point barycentric interior triangle sampling honoring UV wrap/clamp, alpha, and PBR baseColorFactor
  - Adaptive conformal Red-Green (1-to-4 / 1-to-2 / 1-to-3) edge subdivision across high-contrast boundaries
  - Deterministic area-weighted Lab k-means++ with greedy distinct Bambu filament preset selection
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from amspaint.mesh.loader import (
    FACE_MAT_FACE_COLOR,
    FACE_MAT_VERTEX_COLOR,
    MaterialTexture,
    MeshBundle,
    MeshColorSource,
    emit_progress,
)
from amspaint.presets.spools import (
    FILAMENT_PRESETS,
    FilamentPreset,
    SpoolRack,
    SpoolSlot,
    hex_to_rgb_f32,
)

ProgressCallback = Callable[[str, float, str], None]

# Standard IEC 61966-2-1 sRGB -> CIE XYZ (D65, 2-deg observer) matrix
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# 7 strictly-interior barycentric sample points per triangle:
# centroid (0), 3 near-vertex points (1..3), 3 mid-edge points (4..6)
_BARY_7 = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.80, 0.10, 0.10],
        [0.10, 0.80, 0.10],
        [0.10, 0.10, 0.80],
        [0.45, 0.45, 0.10],
        [0.10, 0.45, 0.45],
        [0.45, 0.10, 0.45],
    ],
    dtype=np.float64,
)

# All 21 unordered pairs (i < j) among the 7 barycentric samples
_PAIR_I, _PAIR_J = np.triu_indices(7, k=1)


# ---------------------------------------------------------------------------
# Vectorized sRGB -> linear -> XYZ -> CIE Lab and CIEDE2000
# ---------------------------------------------------------------------------


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in ``[0, 1]`` to linear RGB via IEC 61966-2-1 transfer."""
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_rgb_to_xyz(lin_rgb: np.ndarray) -> np.ndarray:
    """Convert linear RGB ``(..., 3)`` to CIE XYZ (D65)."""
    return np.asarray(lin_rgb, dtype=np.float64) @ _SRGB_TO_XYZ.T


def xyz_to_lab(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ (D65) ``(..., 3)`` to CIE L*a*b*."""
    t = np.maximum(np.asarray(xyz, dtype=np.float64) / _D65_WHITE, 0.0)
    delta = 6.0 / 29.0
    delta3 = delta**3
    kappa = 1.0 / (3.0 * delta * delta)
    offset = 4.0 / 29.0
    f = np.where(t > delta3, np.cbrt(t), kappa * t + offset)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack((L, a, b), axis=-1)


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB ``(..., 3)`` (uint8 ``0..255`` or float ``0..1``) to CIE L*a*b*."""
    arr = np.asarray(srgb)
    if np.issubdtype(arr.dtype, np.integer):
        f_rgb = arr.astype(np.float64) / 255.0
    else:
        f_rgb = arr.astype(np.float64, copy=False)
    return xyz_to_lab(linear_rgb_to_xyz(srgb_to_linear(f_rgb)))


def ciede2000(
    lab1: np.ndarray,
    lab2: np.ndarray,
    *,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> np.ndarray:
    """Vectorized exact CIEDE2000 perceptual color difference (Sharma, Wu, Dalal 2005).

    Supports arbitrary broadcastable leading shapes ending in ``3``.
    """
    a1_lab = np.asarray(lab1, dtype=np.float64)
    a2_lab = np.asarray(lab2, dtype=np.float64)

    L1, a1, b1 = a1_lab[..., 0], a1_lab[..., 1], a1_lab[..., 2]
    L2, a2, b2 = a2_lab[..., 0], a2_lab[..., 1], a2_lab[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7.0)
    pow25_7 = 25.0**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + pow25_7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.where((b1 == 0.0) & (a1p == 0.0), 0.0, np.degrees(np.arctan2(b1, a1p)) % 360.0)
    h2p = np.where((b2 == 0.0) & (a2p == 0.0), 0.0, np.degrees(np.arctan2(b2, a2p)) % 360.0)

    dLp = L2 - L1
    dCp = C2p - C1p

    C1pC2p = C1p * C2p
    dh = h2p - h1p
    dhp = np.where(
        C1pC2p == 0.0,
        0.0,
        np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)),
    )
    dHp = 2.0 * np.sqrt(np.maximum(C1pC2p, 0.0)) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hp_bar = np.where(
        C1pC2p == 0.0,
        hsum,
        np.where(
            np.abs(dh) <= 180.0,
            0.5 * hsum,
            np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * np.exp(-np.square((hp_bar - 275.0) / 25.0))
    Cp_bar7 = np.power(Cp_bar, 7.0)
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + pow25_7))

    L50_sq = np.square(Lp_bar - 50.0)
    SL = 1.0 + (0.015 * L50_sq) / np.sqrt(20.0 + L50_sq)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    term_L = dLp / (k_l * SL)
    term_C = dCp / (k_c * SC)
    term_H = dHp / (k_h * SH)
    dE_sq = term_L * term_L + term_C * term_C + term_H * term_H + RT * term_C * term_H
    return np.sqrt(np.maximum(dE_sq, 0.0))


# ---------------------------------------------------------------------------
# 7-Point Barycentric Triangle Sampling & Spread Estimation
# ---------------------------------------------------------------------------


def _apply_wrap(coords: np.ndarray, mode: str) -> np.ndarray:
    if mode == "clamp":
        return np.clip(coords, 0.0, 1.0)
    if mode == "mirrored_repeat":
        # OpenGL / glTF MIRRORED_REPEAT (33648): even tiles keep frac, odd tiles mirror 1 - frac.
        in_unit = (coords >= 0.0) & (coords <= 1.0)
        fl = np.floor(coords)
        frac = coords - fl
        is_odd = (np.abs(fl.astype(np.int64)) % 2) == 1
        mirrored = np.where(is_odd, 1.0 - frac, frac)
        return np.where(in_unit, coords, mirrored)
    # Keep [0, 1] intact so edge coordinates don't wrap 1.0 -> 0.0, while wrapping out-of-range UVs.
    return np.where((coords >= 0.0) & (coords <= 1.0), coords, np.mod(coords, 1.0))


def _sample_material_uvs(
    uv_pts: np.ndarray,
    mat: MaterialTexture,
    tex_cache: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``(M, 7, 2)`` UVs from one ``MaterialTexture``, returning ``(rgb (M,7,3), alpha (M,7))``."""
    factor = np.asarray(mat.base_color_factor, dtype=np.float64)
    if mat.image_rgba is None:
        shape = uv_pts.shape[:2]
        rgb = np.broadcast_to(factor[:3], (*shape, 3)).copy()
        alpha = np.full(shape, factor[3], dtype=np.float64)
        return rgb, alpha

    key = id(mat.image_rgba)
    tex_arr = tex_cache.get(key)
    if tex_arr is None:
        tex_arr = np.asarray(mat.image_rgba.convert("RGBA"), dtype=np.uint8)
        tex_cache[key] = tex_arr

    h, w = tex_arr.shape[:2]
    u = _apply_wrap(uv_pts[..., 0], mat.wrap_s)
    v = _apply_wrap(uv_pts[..., 1], mat.wrap_t)

    # OpenGL/trimesh convention: v=0 is bottom row (h-1), v=1 is top row (0)
    px = np.clip(np.floor(u * w).astype(np.int64), 0, w - 1)
    py = np.clip(np.floor((1.0 - v) * h).astype(np.int64), 0, h - 1)

    sampled = tex_arr[py, px].astype(np.float64) / 255.0
    rgb = np.clip(sampled[..., :3] * factor[:3], 0.0, 1.0)
    alpha = np.clip(sampled[..., 3] * factor[3], 0.0, 1.0)
    return rgb, alpha


def sample_triangle_colors(
    faces: np.ndarray,
    color_source: MeshColorSource,
    *,
    tex_cache: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 7 barycentric interior points per triangle.

    Returns
    -------
    dominant_lab : (F, 3) float64
        Dominant CIE Lab color per triangle (medoid-cluster mean, avoiding seam-blend artifacts).
    max_spread_de : (F,) float64
        Maximum pairwise CIEDE2000 color spread across the 7 interior samples.
    """
    n_faces = len(faces)
    if n_faces == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)

    cache = tex_cache if tex_cache is not None else {}

    # Fast path for pure per-face colors (uniform within each triangle -> spread = 0)
    if color_source.kind == "face_color" and color_source.face_colors is not None:
        rgb = color_source.face_colors[:, :3].astype(np.float64) / 255.0
        alpha = color_source.face_colors[:, 3:4].astype(np.float64) / 255.0
        comp = rgb * alpha + (1.0 - alpha)
        return srgb_to_lab(comp), np.zeros(n_faces, dtype=np.float64)

    samples_rgb = np.ones((n_faces, 7, 3), dtype=np.float64)
    samples_alpha = np.ones((n_faces, 7), dtype=np.float64)

    if color_source.kind == "uv_texture" and color_source.uv is not None:
        tri_uvs = color_source.uv[faces]  # (F, 3, 2)
        uv_7 = np.einsum("sb,fbc->fsc", _BARY_7, tri_uvs)  # (F, 7, 2)

        if color_source.face_material_ids is not None and color_source.materials:
            mat_ids = color_source.face_material_ids
            for mat_idx in np.unique(mat_ids).tolist():
                mask = mat_ids == mat_idx
                if mat_idx >= 0 and mat_idx < len(color_source.materials):
                    rgb_m, alpha_m = _sample_material_uvs(
                        uv_7[mask], color_source.materials[mat_idx], cache
                    )
                    samples_rgb[mask] = rgb_m
                    samples_alpha[mask] = alpha_m
                elif mat_idx == FACE_MAT_FACE_COLOR and color_source.face_colors is not None:
                    fc_m = color_source.face_colors[mask].astype(np.float64) / 255.0
                    samples_rgb[mask] = fc_m[:, None, :3]
                    samples_alpha[mask] = fc_m[:, None, 3]
                elif mat_idx == FACE_MAT_VERTEX_COLOR and color_source.vertex_colors is not None:
                    tri_vc = color_source.vertex_colors[faces[mask]].astype(np.float64) / 255.0
                    rgba_m = np.einsum("sb,fbc->fsc", _BARY_7, tri_vc)
                    samples_rgb[mask] = rgba_m[..., :3]
                    samples_alpha[mask] = rgba_m[..., 3]
                elif color_source.face_colors is not None:
                    fc_m = color_source.face_colors[mask].astype(np.float64) / 255.0
                    samples_rgb[mask] = fc_m[:, None, :3]
                    samples_alpha[mask] = fc_m[:, None, 3]
        elif color_source.materials:
            samples_rgb, samples_alpha = _sample_material_uvs(
                uv_7, color_source.materials[0], cache
            )
    elif color_source.kind == "vertex_color" and color_source.vertex_colors is not None:
        tri_vc = color_source.vertex_colors[faces].astype(np.float64) / 255.0  # (F, 3, 4)
        rgba_7 = np.einsum("sb,fbc->fsc", _BARY_7, tri_vc)
        samples_rgb = rgba_7[..., :3]
        samples_alpha = rgba_7[..., 3]
    else:
        raise ValueError(f"Unsupported or empty MeshColorSource kind: {color_source.kind!r}")

    # Composite semi-transparent pixels over white filament base; track opaque mask for cutout handling
    opaque = samples_alpha >= 0.05
    any_opaque = opaque.any(axis=1)
    comp_rgb = samples_rgb * samples_alpha[..., None] + (1.0 - samples_alpha[..., None])
    samples_lab = srgb_to_lab(comp_rgb)  # (F, 7, 3)

    # Fast Euclidean Lab screening across the 21 pairs to skip exact CIEDE2000 on uniform faces
    diff_euc = samples_lab[:, _PAIR_I, :] - samples_lab[:, _PAIR_J, :]
    pair_euc = np.linalg.norm(diff_euc, axis=-1)  # (F, 21)
    # Ignore transparent cutout samples if the triangle also has opaque samples
    pair_valid = opaque[:, _PAIR_I] & opaque[:, _PAIR_J]
    mask_cutout = any_opaque[:, None] & (~pair_valid)
    pair_euc_masked = np.where(mask_cutout, 0.0, pair_euc)
    max_euc = pair_euc_masked.max(axis=1)

    # Default dominant Lab uses only opaque samples when present (prevents cutout white bleed)
    base_weights = np.where(any_opaque[:, None], opaque.astype(np.float64), 1.0)
    base_denom = np.maximum(base_weights.sum(axis=1, keepdims=True), 1.0)
    dominant_lab = (samples_lab * base_weights[:, :, None]).sum(axis=1) / base_denom
    max_spread_de = np.zeros(n_faces, dtype=np.float64)

    # Compute exact CIEDE2000 spread and medoid-majority dominant color on non-uniform triangles
    varying_idx = np.flatnonzero(max_euc > 1.5)
    if varying_idx.size > 0:
        v_lab = samples_lab[varying_idx]  # (M, 7, 3)
        v_opaque = opaque[varying_idx]  # (M, 7)
        v_any_op = any_opaque[varying_idx]

        pair_de = ciede2000(v_lab[:, _PAIR_I, :], v_lab[:, _PAIR_J, :])  # (M, 21)
        m_cut = v_any_op[:, None] & (~(v_opaque[:, _PAIR_I] & v_opaque[:, _PAIR_J]))
        pair_de_masked = np.where(m_cut, 0.0, pair_de)
        max_spread_de[varying_idx] = pair_de_masked.max(axis=1)

        # Assemble symmetric (M, 7, 7) pairwise CIEDE2000 matrix
        m = varying_idx.size
        de_mat = np.zeros((m, 7, 7), dtype=np.float64)
        de_mat[:, _PAIR_I, _PAIR_J] = pair_de
        de_mat[:, _PAIR_J, _PAIR_I] = pair_de

        # Mask out transparent cutout points from voting when opaque samples exist
        sample_ok = np.where(v_any_op[:, None], v_opaque, True)  # (M, 7)
        in_cluster = (de_mat <= 10.0) & sample_ok[:, None, :] & sample_ok[:, :, None]
        votes = in_cluster.sum(axis=2).astype(np.float64)  # (M, 7)
        cluster_dist = (de_mat * in_cluster).sum(axis=2)
        # Prefer largest vote cluster, breaking ties by tightest intra-cluster distance & centroid index
        centroid_tie = np.array([1e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        score = votes * 1000.0 - cluster_dist + centroid_tie[None, :]
        score = np.where(sample_ok, score, -1e9)
        best_sample = np.argmax(score, axis=1)  # (M,)

        row_idx = np.arange(m)
        win_mask = in_cluster[row_idx, best_sample, :]  # (M, 7)
        win_weights = win_mask.astype(np.float64)
        win_denom = np.maximum(win_weights.sum(axis=1, keepdims=True), 1.0)
        dominant_lab[varying_idx] = (v_lab * win_weights[:, :, None]).sum(axis=1) / win_denom

    return dominant_lab, max_spread_de


# ---------------------------------------------------------------------------
# Adaptive Conformal Edge Subdivision (1-to-4 Red / 1-to-2 & 1-to-3 Green)
# ---------------------------------------------------------------------------


def _canonical_3d_pos_ids(vertices: np.ndarray) -> np.ndarray:
    """Assign an identical integer ID to vertices at the same quantized 3D position."""
    digits = trimesh.util.decimal_to_digits(trimesh.tol.merge)
    quant = np.round(vertices * (10**digits)).astype(np.int64)
    _, inv = trimesh.grouping.unique_rows(quant, keep_order=True)
    return inv.astype(np.int64, copy=False)


def _edge_in_sorted(keys: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    """Fast vectorized membership check against a sorted 1D int64 key array."""
    if sorted_set.size == 0 or keys.size == 0:
        return np.zeros(len(keys), dtype=bool)
    idx = np.searchsorted(sorted_set, keys)
    idx = np.minimum(idx, sorted_set.size - 1)
    return sorted_set[idx] == keys


def _conformal_subdivide_pass(
    vertices: np.ndarray,
    faces: np.ndarray,
    color_source: MeshColorSource,
    split_face_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, MeshColorSource]:
    """Perform one conformal Red-Green refinement pass resolving all T-junctions."""
    pos_id = _canonical_3d_pos_ids(vertices)
    n_pos = int(pos_id.max()) + 1 if pos_id.size > 0 else 1

    # Collect all 3D edges belonging to triangles marked for 1-to-4 refinement
    marked_faces = faces[split_face_mask]
    if len(marked_faces) == 0:
        return vertices, faces, color_source

    p0 = pos_id[marked_faces[:, 0]]
    p1 = pos_id[marked_faces[:, 1]]
    p2 = pos_id[marked_faces[:, 2]]

    e0_k = np.minimum(p0, p1) * n_pos + np.maximum(p0, p1)
    e1_k = np.minimum(p1, p2) * n_pos + np.maximum(p1, p2)
    e2_k = np.minimum(p2, p0) * n_pos + np.maximum(p2, p0)
    split_edge_keys = np.unique(np.concatenate((e0_k, e1_k, e2_k)))

    # Check every triangle's 3 edges against split_edge_keys (handles UV seams without T-junctions)
    fp0 = pos_id[faces[:, 0]]
    fp1 = pos_id[faces[:, 1]]
    fp2 = pos_id[faces[:, 2]]
    k0 = np.minimum(fp0, fp1) * n_pos + np.maximum(fp0, fp1)
    k1 = np.minimum(fp1, fp2) * n_pos + np.maximum(fp1, fp2)
    k2 = np.minimum(fp2, fp0) * n_pos + np.maximum(fp2, fp0)

    s0 = _edge_in_sorted(k0, split_edge_keys)
    s1 = _edge_in_sorted(k1, split_edge_keys)
    s2 = _edge_in_sorted(k2, split_edge_keys)

    split_count = s0.astype(np.int8) + s1.astype(np.int8) + s2.astype(np.int8)
    if not np.any(split_count > 0):
        return vertices, faces, color_source

    # Allocate midpoint vertices keyed by undirected vertex-index pair (min(a,b), max(a,b))
    # so vertices within a UV chart share exact midpoint indices, while UV-seam sides keep separate UVs
    # at identical 3D coordinates.
    new_verts_list: list[np.ndarray] = [vertices]
    new_uv_list: list[np.ndarray] = [color_source.uv] if color_source.uv is not None else []
    new_vc_list: list[np.ndarray] = (
        [color_source.vertex_colors] if color_source.vertex_colors is not None else []
    )

    edge_pairs_parts: list[np.ndarray] = []
    if np.any(s0):
        edge_pairs_parts.append(faces[s0][:, [0, 1]])
    if np.any(s1):
        edge_pairs_parts.append(faces[s1][:, [1, 2]])
    if np.any(s2):
        edge_pairs_parts.append(faces[s2][:, [2, 0]])
    all_split_pairs = np.vstack(edge_pairs_parts)
    ea = np.minimum(all_split_pairs[:, 0], all_split_pairs[:, 1])
    eb = np.maximum(all_split_pairs[:, 0], all_split_pairs[:, 1])
    n_verts = len(vertices)
    pair_keys = ea * n_verts + eb
    uniq_keys, uniq_idx = np.unique(pair_keys, return_index=True)
    ua = ea[uniq_idx]
    ub = eb[uniq_idx]

    # Compute 3D midpoints from canonical pos_id coordinates so UV-seam twins stay bit-for-bit coincident
    first_pos_v = np.empty(n_pos, dtype=np.int64)
    first_pos_v[pos_id[::-1]] = np.arange(n_verts - 1, -1, -1, dtype=np.int64)
    canon_verts = vertices[first_pos_v[pos_id]]
    mid_verts = 0.5 * (canon_verts[ua] + canon_verts[ub])
    new_verts_list.append(mid_verts)
    if color_source.uv is not None:
        new_uv_list.append(0.5 * (color_source.uv[ua] + color_source.uv[ub]))
    if color_source.vertex_colors is not None:
        mid_vc = np.round(
            0.5
            * (
                color_source.vertex_colors[ua].astype(np.float64)
                + color_source.vertex_colors[ub].astype(np.float64)
            )
        ).astype(np.uint8)
        new_vc_list.append(mid_vc)

    out_verts = np.vstack(new_verts_list)
    out_uv = np.vstack(new_uv_list) if new_uv_list else None
    out_vc = np.vstack(new_vc_list) if new_vc_list else None

    # Vectorized lookup of midpoint vertex index for each triangle edge
    mid_indices_base = np.arange(n_verts, n_verts + len(uniq_keys), dtype=np.int64)

    def _lookup_mid(va: np.ndarray, vb: np.ndarray, active: np.ndarray) -> np.ndarray:
        res = np.full(len(va), -1, dtype=np.int64)
        if not np.any(active):
            return res
        a = np.minimum(va[active], vb[active])
        b = np.maximum(va[active], vb[active])
        pk = a * n_verts + b
        pos = np.searchsorted(uniq_keys, pk)
        res[active] = mid_indices_base[pos]
        return res

    v0 = faces[:, 0]
    v1 = faces[:, 1]
    v2 = faces[:, 2]
    m0 = _lookup_mid(v0, v1, s0)
    m1 = _lookup_mid(v1, v2, s1)
    m2 = _lookup_mid(v2, v0, s2)

    out_face_blocks: list[np.ndarray] = []
    parent_idx_blocks: list[np.ndarray] = []

    # Case 0: untouched triangles
    c0 = np.flatnonzero(split_count == 0)
    if c0.size > 0:
        out_face_blocks.append(faces[c0])
        parent_idx_blocks.append(c0)

    # Case 3: Red 1-to-4 subdivision
    c3 = np.flatnonzero(split_count == 3)
    if c3.size > 0:
        a, b, c = v0[c3], v1[c3], v2[c3]
        ab, bc, ca = m0[c3], m1[c3], m2[c3]
        out_face_blocks.append(
            np.vstack(
                (
                    np.column_stack((a, ab, ca)),
                    np.column_stack((ab, b, bc)),
                    np.column_stack((ca, bc, c)),
                    np.column_stack((ab, bc, ca)),
                )
            )
        )
        parent_idx_blocks.append(np.tile(c3, 4))

    # Case 1: Green 1-to-2 subdivision (resolves single T-junction)
    for edge_id, mask_arr in (
        (0, (split_count == 1) & s0),
        (1, (split_count == 1) & s1),
        (2, (split_count == 1) & s2),
    ):
        idx = np.flatnonzero(mask_arr)
        if idx.size == 0:
            continue
        if edge_id == 0:
            a, b, c, m = v0[idx], v1[idx], v2[idx], m0[idx]
        elif edge_id == 1:
            a, b, c, m = v1[idx], v2[idx], v0[idx], m1[idx]
        else:
            a, b, c, m = v2[idx], v0[idx], v1[idx], m2[idx]
        out_face_blocks.append(
            np.vstack(
                (
                    np.column_stack((a, m, c)),
                    np.column_stack((m, b, c)),
                )
            )
        )
        parent_idx_blocks.append(np.tile(idx, 2))

    # Case 2: Conformal 1-to-3 subdivision (resolves two T-junctions; picks shorter quad diagonal)
    for unsplit_edge, mask_arr in (
        (2, (split_count == 2) & (~s2)),  # s0 & s1 split, shared vertex v1
        (0, (split_count == 2) & (~s0)),  # s1 & s2 split, shared vertex v2
        (1, (split_count == 2) & (~s1)),  # s2 & s0 split, shared vertex v0
    ):
        idx = np.flatnonzero(mask_arr)
        if idx.size == 0:
            continue
        if unsplit_edge == 2:
            a, b, c, mab, mbc = v0[idx], v1[idx], v2[idx], m0[idx], m1[idx]
        elif unsplit_edge == 0:
            a, b, c, mab, mbc = v1[idx], v2[idx], v0[idx], m1[idx], m2[idx]
        else:
            a, b, c, mab, mbc = v2[idx], v0[idx], v1[idx], m2[idx], m0[idx]

        # Corner triangle (mab, b, mbc) + quad (a, mab, mbc, c) split along shorter diagonal
        d_a_mbc = np.sum(np.square(out_verts[a] - out_verts[mbc]), axis=1)
        d_mab_c = np.sum(np.square(out_verts[mab] - out_verts[c]), axis=1)
        use_a_mbc = d_a_mbc <= d_mab_c

        q1 = np.where(
            use_a_mbc[:, None],
            np.column_stack((a, mab, mbc)),
            np.column_stack((a, mab, c)),
        )
        q2 = np.where(
            use_a_mbc[:, None],
            np.column_stack((a, mbc, c)),
            np.column_stack((mab, mbc, c)),
        )
        out_face_blocks.append(
            np.vstack((np.column_stack((mab, b, mbc)), q1, q2))
        )
        parent_idx_blocks.append(np.tile(idx, 3))

    out_faces = np.vstack(out_face_blocks).astype(np.int64, copy=False)
    parent_idx = np.concatenate(parent_idx_blocks)

    out_fmat = (
        color_source.face_material_ids[parent_idx]
        if color_source.face_material_ids is not None
        else None
    )
    out_fc = (
        color_source.face_colors[parent_idx]
        if color_source.face_colors is not None
        else None
    )
    out_source = MeshColorSource(
        kind=color_source.kind,
        uv=out_uv,
        materials=list(color_source.materials),
        face_material_ids=out_fmat,
        vertex_colors=out_vc,
        face_colors=out_fc,
    )
    return out_verts, out_faces, out_source


def _weld_geometric_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld purely coincident 3D vertices (e.g. across UV seams) for watertight painted output."""
    pos_id = _canonical_3d_pos_ids(vertices)
    n_unique = int(pos_id.max()) + 1 if pos_id.size > 0 else 0
    if n_unique == len(vertices):
        return vertices, faces
    first_v = np.empty(n_unique, dtype=np.int64)
    first_v[pos_id[::-1]] = np.arange(len(vertices) - 1, -1, -1, dtype=np.int64)
    welded_v = vertices[first_v]
    welded_f = pos_id[faces]
    return welded_v, welded_f


def subdivide_color_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    color_source: MeshColorSource,
    *,
    spread_threshold_de: float = 18.0,
    max_subdivide_faces: int = 150_000,
    max_subdivide_depth: int = 2,
    tex_cache: dict[int, np.ndarray] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[np.ndarray, np.ndarray, MeshColorSource, int]:
    """Adaptively subdivide high-contrast color-boundary triangles while staying manifold."""
    if color_source.kind == "face_color" or max_subdivide_depth <= 0:
        return vertices, faces, color_source, 0

    cur_v = np.asarray(vertices, dtype=np.float64)
    cur_f = np.asarray(faces, dtype=np.int64)
    cur_src = color_source
    cache = tex_cache if tex_cache is not None else {}
    passes_done = 0

    for depth in range(int(max_subdivide_depth)):
        if len(cur_f) >= int(max_subdivide_faces):
            break
        _, spread = sample_triangle_colors(cur_f, cur_src, tex_cache=cache)
        high_contrast = spread > float(spread_threshold_de)
        n_marked = int(np.count_nonzero(high_contrast))
        if n_marked == 0:
            break

        # Reserve conservative budget for 1-to-4 (+3) plus up to 3 conformal neighbor 1-to-2 (+3) splits
        budget = max(0, (int(max_subdivide_faces) - len(cur_f)) // 6)
        if budget == 0:
            break
        if n_marked > budget:
            cand_idx = np.flatnonzero(high_contrast)
            top_order = np.argsort(spread[cand_idx])[::-1][:budget]
            high_contrast = np.zeros(len(cur_f), dtype=bool)
            high_contrast[cand_idx[top_order]] = True
            n_marked = budget

        emit_progress(
            progress_cb,
            "subdivide",
            0.20 + 0.18 * depth,
            f"Conformal edge subdivision pass {depth + 1}: splitting {n_marked:,} high-contrast faces...",
        )
        cur_v, cur_f, cur_src = _conformal_subdivide_pass(cur_v, cur_f, cur_src, high_contrast)
        passes_done += 1

    return cur_v, cur_f, cur_src, passes_done


# ---------------------------------------------------------------------------
# Deterministic Area-Weighted Lab K-Means++ & Greedy Bambu Preset Selection
# ---------------------------------------------------------------------------


def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(faces) == 0:
        return np.empty(0, dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def area_weighted_kmeans_lab(
    face_lab: np.ndarray,
    face_areas: np.ndarray,
    k: int,
    *,
    max_iter: int = 30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic area-weighted k-means++ in CIE Lab space.

    Returns ``(centroids (M, 3), cluster_areas (M,))`` ordered by descending area,
    where ``1 <= M <= k`` is the number of distinct color clusters discovered.
    """
    n = len(face_lab)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)

    weights = np.maximum(np.asarray(face_areas, dtype=np.float64), 1e-12)
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)

    # K-means++ initialization weighted by triangle surface area
    probs0 = weights / weights.sum()
    first_idx = int(rng.choice(n, p=probs0))
    centers: list[np.ndarray] = [face_lab[first_idx].copy()]
    min_d2 = np.sum(np.square(face_lab - centers[0][None, :]), axis=1)

    for _ in range(1, k):
        weighted_d2 = weights * min_d2
        total = float(weighted_d2.sum())
        if total <= 1e-9:
            break
        next_idx = int(rng.choice(n, p=weighted_d2 / total))
        c = face_lab[next_idx].copy()
        centers.append(c)
        d2_new = np.sum(np.square(face_lab - c[None, :]), axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    centroids = np.vstack(centers)
    m = len(centroids)

    # Area-weighted Lloyd refinement
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        d2 = np.sum(np.square(face_lab[:, None, :] - centroids[None, :, :]), axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        new_centroids = centroids.copy()
        for ci in range(m):
            mask = new_labels == ci
            if np.any(mask):
                w_c = weights[mask]
                new_centroids[ci] = (face_lab[mask] * w_c[:, None]).sum(axis=0) / w_c.sum()
        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        centroids = new_centroids
        if np.array_equal(new_labels, labels) or shift < 1e-4:
            labels = new_labels
            break
        labels = new_labels

    cluster_areas = np.bincount(labels, weights=weights, minlength=m)
    keep = cluster_areas > 0.0
    centroids = centroids[keep]
    cluster_areas = cluster_areas[keep]
    order = np.argsort(cluster_areas)[::-1]
    return centroids[order], cluster_areas[order]


def auto_pick_spools(
    face_lab: np.ndarray,
    face_areas: np.ndarray,
    num_spools: int = 4,
    *,
    filament_type: str | None = "PLA",
    rack_name: str | None = None,
) -> SpoolRack:
    """Select ``num_spools`` distinct filament presets matching the mesh's dominant Lab colors."""
    if not 1 <= int(num_spools) <= 16:
        raise ValueError(f"num_spools must be in 1..16, got {num_spools}")
    n_req = int(num_spools)

    centroids, _ = area_weighted_kmeans_lab(face_lab, face_areas, n_req)

    candidates: list[FilamentPreset] = [
        p
        for p in FILAMENT_PRESETS
        if filament_type is None or p.filament_type.upper() == filament_type.upper()
    ]
    if len(candidates) < n_req:
        candidates = list(FILAMENT_PRESETS)

    cand_rgb = np.array([hex_to_rgb_f32(p.color_hex) for p in candidates], dtype=np.float64)
    cand_lab = srgb_to_lab(cand_rgb)

    # Prefer Bambu Lab PLA Basic / Matte slightly on exact color-hex ties
    def _series_rank(p: FilamentPreset) -> int:
        if p.vendor == "Bambu Lab" and p.series == "PLA Basic":
            return 0
        if p.vendor == "Bambu Lab" and p.series == "PLA Matte":
            return 1
        if p.vendor == "Bambu Lab":
            return 2
        return 3

    chosen_presets: list[FilamentPreset] = []
    used_ids: set[str] = set()
    used_hexes: set[str] = set()

    if len(centroids) > 0:
        # Pairwise CIEDE2000 from each area-ranked centroid to all candidate presets
        de_matrix = ciede2000(centroids[:, None, :], cand_lab[None, :, :])  # (M, P)
        for ci in range(len(centroids)):
            best_idx: int | None = None
            best_key: tuple[float, int, str] | None = None
            for pi, preset in enumerate(candidates):
                if preset.id in used_ids or preset.color_hex in used_hexes:
                    continue
                key = (round(float(de_matrix[ci, pi]), 6), _series_rank(preset), preset.id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = pi
            if best_idx is None:
                # Fallback allowing duplicate hex if distinct hexes exhausted
                for pi, preset in enumerate(candidates):
                    if preset.id in used_ids:
                        continue
                    key = (round(float(de_matrix[ci, pi]), 6), _series_rank(preset), preset.id)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_idx = pi
            if best_idx is not None:
                picked = candidates[best_idx]
                chosen_presets.append(picked)
                used_ids.add(picked.id)
                used_hexes.add(picked.color_hex)

    # Pad remaining bays with distinct high-contrast Bambu presets if mesh had < num_spools colors
    if len(chosen_presets) < n_req:
        sorted_cands = sorted(candidates, key=lambda p: (_series_rank(p), p.id))
        for allow_dup_hex in (False, True):
            for preset in sorted_cands:
                if len(chosen_presets) >= n_req:
                    break
                if preset.id in used_ids:
                    continue
                if not allow_dup_hex and preset.color_hex in used_hexes:
                    continue
                chosen_presets.append(preset)
                used_ids.add(preset.id)
                used_hexes.add(preset.color_hex)

    slots = [
        SpoolSlot.from_preset(idx, preset, prompt="")
        for idx, preset in enumerate(chosen_presets[:n_req])
    ]
    return SpoolRack(name=rack_name or f"Auto-Picked {n_req}-Spool AMS", slots=slots)


def auto_pick_spools_for_bundle(
    bundle: MeshBundle,
    *,
    num_spools: int = 4,
    filament_type: str | None = "PLA",
) -> SpoolRack:
    """Sample a loaded ``MeshBundle`` and return an auto-picked ``SpoolRack``."""
    if not bundle.color_source.has_color:
        raise ValueError(
            "Mesh has no UV texture, vertex colors, or face colors for Auto-Pick Spools."
        )
    verts = np.asarray(bundle.full_mesh.vertices, dtype=np.float64)
    faces = np.asarray(bundle.full_mesh.faces, dtype=np.int64)
    face_lab, _ = sample_triangle_colors(faces, bundle.color_source)
    areas = _triangle_areas(verts, faces)
    return auto_pick_spools(
        face_lab,
        areas,
        num_spools=num_spools,
        filament_type=filament_type,
    )


# ---------------------------------------------------------------------------
# Connected-Component Regions & Main Texture Quantizer Entry Point
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextureRegionInfo:
    """Region metadata compatible with ``RegionInfo`` (without PyTorch import)."""

    region_id: int
    face_count: int
    area_norm: float
    area_mm2: float
    centroid_norm: tuple[float, float, float]
    best_view_index: int = -1
    best_view_pixel_count: int = 0


@dataclass(frozen=True, slots=True)
class TexturePaintConfig:
    """Configuration for CPU texture / vertex-color AMS quantization."""

    subdivide_edges: bool = True
    spread_threshold_de: float = 18.0
    max_subdivide_faces: int = 150_000
    max_subdivide_depth: int = 2
    auto_spools: int | None = None
    filament_type: str | None = "PLA"


@dataclass(slots=True)
class TexturePaintResult:
    """Output of quantizing a textured or vertex-colored mesh onto an AMS spool rack."""

    mesh: trimesh.Trimesh
    face_slots: np.ndarray  # (F,) int32
    face_regions: np.ndarray  # (F,) int32
    rack: SpoolRack
    color_source_kind: str
    subdivided: bool
    subdivision_passes: int
    initial_faces: int
    final_faces: int
    mean_delta_e: float
    active_slots: list[int] = field(default_factory=list)
    region_slots: dict[int, int] = field(default_factory=dict)
    region_scores: dict[int, dict[int, float]] = field(default_factory=dict)
    region_reasons: dict[int, str] = field(default_factory=dict)
    regions: list[TextureRegionInfo] = field(default_factory=list)


def _build_slot_regions(
    mesh: trimesh.Trimesh,
    face_slots: np.ndarray,
    de_matrix: np.ndarray,
    norm_center: np.ndarray,
    norm_scale: float,
) -> tuple[
    np.ndarray,
    list[TextureRegionInfo],
    dict[int, int],
    dict[int, dict[int, float]],
    dict[int, str],
]:
    """Group edge-connected same-slot triangles into regions for Studio Region Inspector."""
    n_faces = len(face_slots)
    if n_faces == 0:
        return np.empty(0, dtype=np.int32), [], {}, {}, {}

    pairs = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if pairs.size > 0:
        same = face_slots[pairs[:, 0]] == face_slots[pairs[:, 1]]
        eu = pairs[same, 0]
        ev = pairs[same, 1]
        rows = np.concatenate((eu, ev))
        cols = np.concatenate((ev, eu))
        graph = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(n_faces, n_faces),
        )
        n_reg, raw_reg = connected_components(graph, directed=False, return_labels=True)
        face_regions = raw_reg.astype(np.int32, copy=False)
    else:
        n_reg = n_faces
        face_regions = np.arange(n_faces, dtype=np.int32)

    tri_areas = _triangle_areas(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )
    centroids_norm = (np.asarray(mesh.triangles_center, dtype=np.float64) - norm_center[None, :]) / norm_scale

    reg_counts = np.bincount(face_regions, minlength=n_reg)
    reg_areas = np.bincount(face_regions, weights=tri_areas, minlength=n_reg)

    first_face = np.empty(n_reg, dtype=np.int32)
    first_face[face_regions[::-1]] = np.arange(n_faces - 1, -1, -1, dtype=np.int32)
    reg_slot_arr = face_slots[first_face]

    # Sort region IDs largest-area first so Region #0 is the primary body
    order = np.argsort(reg_areas)[::-1]
    remap = np.empty(n_reg, dtype=np.int32)
    remap[order] = np.arange(n_reg, dtype=np.int32)
    face_regions = remap[face_regions]

    n_slots = de_matrix.shape[1]
    regions: list[TextureRegionInfo] = []
    region_slots: dict[int, int] = {}
    region_scores: dict[int, dict[int, float]] = {}
    region_reasons: dict[int, str] = {}

    # Compute weighted mean centroid and per-slot CIEDE2000 similarity per region (cap inspector list cleanly)
    wc = np.zeros((n_reg, 3), dtype=np.float64)
    for d in range(3):
        wc[:, d] = np.bincount(face_regions, weights=tri_areas * centroids_norm[:, d], minlength=n_reg)
    sorted_areas = reg_areas[order]
    sorted_counts = reg_counts[order]
    sorted_slots = reg_slot_arr[order]
    reg_centroids = wc / np.maximum(sorted_areas[:, None], 1e-12)

    # Area-weighted mean Delta-E per (region, slot)
    reg_de = np.zeros((n_reg, n_slots), dtype=np.float64)
    for s in range(n_slots):
        reg_de[:, s] = np.bincount(
            face_regions, weights=tri_areas * de_matrix[:, s], minlength=n_reg
        ) / np.maximum(sorted_areas, 1e-12)

    scale2 = max(norm_scale * norm_scale, 1e-12)
    for rid in range(n_reg):
        slot_val = int(sorted_slots[rid])
        region_slots[rid] = slot_val
        region_reasons[rid] = "texture ciede2000"
        # Convert perceptual Delta-E into 0..1 closeness score for Studio Region Inspector bars
        region_scores[rid] = {
            s: round(float(1.0 / (1.0 + reg_de[rid, s] / 20.0)), 4) for s in range(n_slots)
        }
        c_vec = reg_centroids[rid]
        regions.append(
            TextureRegionInfo(
                region_id=rid,
                face_count=int(sorted_counts[rid]),
                area_norm=float(sorted_areas[rid] / scale2),
                area_mm2=float(sorted_areas[rid]),
                centroid_norm=(float(c_vec[0]), float(c_vec[1]), float(c_vec[2])),
            )
        )

    return face_regions, regions, region_slots, region_scores, region_reasons


def paint_textured_mesh(
    bundle: MeshBundle,
    rack: SpoolRack,
    *,
    config: TexturePaintConfig | None = None,
    progress_cb: ProgressCallback | None = None,
) -> TexturePaintResult:
    """Quantize a UV-textured, vertex-colored, or face-colored mesh onto AMS spools."""
    cfg = config or TexturePaintConfig()
    if not bundle.color_source.has_color:
        raise ValueError(
            "Mesh has no surface color data (UV texture, vertex colors, or face colors). "
            "Use AI Clay mode for untextured meshes."
        )

    verts = np.asarray(bundle.full_mesh.vertices, dtype=np.float64)
    faces = np.asarray(bundle.full_mesh.faces, dtype=np.int64)
    initial_faces = len(faces)
    color_source = bundle.color_source
    tex_cache: dict[int, np.ndarray] = {}

    emit_progress(
        progress_cb,
        "texture",
        0.08,
        f"Sampling {initial_faces:,} triangles ({color_source.kind})...",
    )

    passes = 0
    if cfg.subdivide_edges and color_source.kind in ("uv_texture", "vertex_color"):
        verts, faces, color_source, passes = subdivide_color_edges(
            verts,
            faces,
            color_source,
            spread_threshold_de=cfg.spread_threshold_de,
            max_subdivide_faces=cfg.max_subdivide_faces,
            max_subdivide_depth=cfg.max_subdivide_depth,
            tex_cache=tex_cache,
            progress_cb=progress_cb,
        )

    emit_progress(
        progress_cb,
        "texture",
        0.58,
        f"Computing 7-point CIE Lab colors on {len(faces):,} triangles...",
    )
    dominant_lab, _ = sample_triangle_colors(faces, color_source, tex_cache=tex_cache)

    effective_rack = rack
    if cfg.auto_spools is not None:
        emit_progress(
            progress_cb,
            "auto_spools",
            0.68,
            f"Auto-picking {cfg.auto_spools} Bambu spools via Lab k-means++...",
        )
        areas = _triangle_areas(verts, faces)
        effective_rack = auto_pick_spools(
            dominant_lab,
            areas,
            num_spools=cfg.auto_spools,
            filament_type=cfg.filament_type,
        )

    emit_progress(
        progress_cb,
        "quantize",
        0.78,
        f"Matching triangles to {len(effective_rack.slots)} AMS spools via CIEDE2000...",
    )
    rack_rgb = np.array([s.rgb_f32 for s in effective_rack.slots], dtype=np.float64)
    rack_lab = srgb_to_lab(rack_rgb)  # (K, 3)

    de_matrix = ciede2000(dominant_lab[:, None, :], rack_lab[None, :, :])  # (F, K)
    face_slots = np.argmin(de_matrix, axis=1).astype(np.int32)
    min_de = de_matrix[np.arange(len(faces)), face_slots]
    mean_de = float(np.mean(min_de)) if len(min_de) > 0 else 0.0

    # Weld purely geometric duplicate vertices (e.g., UV seams) on the final quantized mesh so
    # SwapPlanner adjacency and 3MF export are manifold/watertight.
    final_v, final_f = _weld_geometric_vertices(verts, faces)
    out_mesh = trimesh.Trimesh(vertices=final_v, faces=final_f, process=False)

    face_regions, regions, region_slots, region_scores, region_reasons = _build_slot_regions(
        out_mesh,
        face_slots,
        de_matrix,
        bundle.norm_center,
        bundle.norm_scale,
    )
    active_slots = sorted({int(s) for s in np.unique(face_slots).tolist() if s >= 0})

    emit_progress(
        progress_cb,
        "quantize",
        0.92,
        f"Mapped {len(final_f):,} triangles to {len(active_slots)} spools (mean dE={mean_de:.2f}).",
    )

    return TexturePaintResult(
        mesh=out_mesh,
        face_slots=face_slots,
        face_regions=face_regions,
        rack=effective_rack,
        color_source_kind=bundle.color_source.kind,
        subdivided=passes > 0,
        subdivision_passes=passes,
        initial_faces=initial_faces,
        final_faces=len(final_f),
        mean_delta_e=mean_de,
        active_slots=active_slots,
        region_slots=region_slots,
        region_scores=region_scores,
        region_reasons=region_reasons,
        regions=regions,
    )
