"""Windows-safe ModernGL offscreen multi-view renderer for exact face-ID & shading maps."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Self

import moderngl
import numpy as np
import trimesh

ProgressCallback = Callable[[str, float, str], None]

FACE_ID_SENTINEL = 0xFFFFFF
MAX_ENCODABLE_FACES = 0xFFFFFE  # 16,777,214 triangles


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Configuration for Fibonacci sphere multi-view offscreen rendering."""

    num_views: int = 16
    image_size: int = 1024
    fov_deg: float = 42.0
    camera_distance: float = 3.1
    projection: Literal["perspective", "orthographic"] = "perspective"
    ortho_half_extent: float = 1.25
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    double_sided: bool = True
    up_axis: Literal["z", "y"] = "z"


@dataclass(frozen=True, slots=True)
class CameraView:
    """Camera extrinsics and intrinsics for a single rendered viewpoint."""

    view_index: int
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    view_matrix: np.ndarray
    proj_matrix: np.ndarray


@dataclass(slots=True)
class RenderedView:
    """All rasterized outputs for a single camera viewpoint (top-left origin)."""

    view_index: int
    camera: CameraView
    face_id_map: np.ndarray  # (H, W) int32, -1 on background, 0..F-1 on mesh
    face_id_rgb: np.ndarray  # (H, W, 3) uint8, (255,255,255) on background
    normal_map: np.ndarray  # (H, W, 3) uint8, view-space normals mapped to [0,255]
    shaded_image: np.ndarray  # (H, W, 3) uint8, matte clay shading
    foreground_mask: np.ndarray  # (H, W) bool


_FACE_ID_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in int in_face_id;

uniform mat4 u_mvp;

flat out int v_face_id;

void main() {
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    v_face_id = in_face_id;
}
"""

_FACE_ID_FRAGMENT_SHADER = """
#version 330 core
flat in int v_face_id;
out vec4 frag_color;

void main() {
    uint fid = uint(v_face_id);
    float r = float(fid & 0xFFu) / 255.0;
    float g = float((fid >> 8u) & 0xFFu) / 255.0;
    float b = float((fid >> 16u) & 0xFFu) / 255.0;
    frag_color = vec4(r, g, b, 1.0);
}
"""

_NORMAL_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;

uniform mat4 u_mvp;
uniform mat3 u_view_rot;

out vec3 v_view_normal;

void main() {
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    v_view_normal = normalize(u_view_rot * in_normal);
}
"""

_SHADE_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;

uniform mat4 u_mvp;
uniform mat3 u_view_rot;

out vec3 v_view_normal;
out vec3 v_color;

void main() {
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    v_view_normal = normalize(u_view_rot * in_normal);
    v_color = in_color;
}
"""

_NORMAL_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_view_normal;
uniform bool u_double_sided;
out vec4 frag_color;

void main() {
    vec3 n = normalize(v_view_normal);
    if (u_double_sided && !gl_FrontFacing) {
        n = -n;
    }
    frag_color = vec4(n * 0.5 + 0.5, 1.0);
}
"""

_SHADED_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_view_normal;
in vec3 v_color;
uniform bool u_double_sided;
out vec4 frag_color;

void main() {
    vec3 n = normalize(v_view_normal);
    if (u_double_sided && !gl_FrontFacing) {
        n = -n;
    }
    // Three-point clay/studio lighting in view space so all angles stay legible
    vec3 key_dir = normalize(vec3(0.42, 0.58, 0.70));
    vec3 fill_dir = normalize(vec3(-0.65, 0.15, 0.45));
    vec3 rim_dir = normalize(vec3(0.0, -0.55, 0.84));

    float ndotl_key = max(dot(n, key_dir), 0.0);
    float ndotl_fill = max(dot(n, fill_dir), 0.0);
    float ndotl_rim = max(dot(n, rim_dir), 0.0);
    float hemi = 0.5 * n.y + 0.5;

    float light = 0.24 + 0.14 * hemi + 0.52 * ndotl_key + 0.20 * ndotl_fill + 0.10 * ndotl_rim;
    vec3 lit = clamp(v_color * light, 0.0, 1.0);
    frag_color = vec4(lit, 1.0);
}
"""


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / max(float(np.linalg.norm(forward)), 1e-8)

    up_norm = up / max(float(np.linalg.norm(up)), 1e-8)
    if abs(float(np.dot(forward, up_norm))) > 0.98:
        up_norm = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(up_norm[2])) > 0.9
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )

    right = np.cross(forward, up_norm)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    true_up = np.cross(right, forward)

    mat = np.eye(4, dtype=np.float32)
    mat[0, :3] = right.astype(np.float32)
    mat[1, :3] = true_up.astype(np.float32)
    mat[2, :3] = (-forward).astype(np.float32)
    mat[0, 3] = -float(np.dot(right, eye))
    mat[1, 3] = -float(np.dot(true_up, eye))
    mat[2, 3] = float(np.dot(forward, eye))
    return mat


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = f / aspect
    mat[1, 1] = f
    mat[2, 2] = (far + near) / (near - far)
    mat[2, 3] = (2.0 * far * near) / (near - far)
    mat[3, 2] = -1.0
    return mat


def _orthographic(half_extent: float, aspect: float, near: float, far: float) -> np.ndarray:
    r = half_extent * aspect
    l = -r
    t = half_extent
    b = -t
    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = 2.0 / (r - l)
    mat[1, 1] = 2.0 / (t - b)
    mat[2, 2] = -2.0 / (far - near)
    mat[2, 3] = -(far + near) / (far - near)
    mat[3, 3] = 1.0
    return mat


def _build_projection_matrix(
    *,
    camera_distance: float,
    fov_deg: float,
    projection: Literal["perspective", "orthographic"],
    ortho_half_extent: float,
    aspect: float,
) -> np.ndarray:
    near = 0.05
    far = max(20.0, camera_distance * 4.0)
    if projection == "orthographic":
        return _orthographic(ortho_half_extent, aspect, near, far)
    return _perspective(fov_deg, aspect, near, far)


def turntable_views(
    azimuths_deg: tuple[float, ...] = (35.0, 125.0, 215.0, 305.0),
    *,
    elevation_deg: float = 22.0,
    camera_distance: float = 3.55,
    fov_deg: float = 40.0,
    projection: Literal["perspective", "orthographic"] = "perspective",
    ortho_half_extent: float = 1.25,
    aspect: float = 1.0,
    up_axis: Literal["z", "y"] = "z",
) -> list[CameraView]:
    """Generate canonical upright turntable viewpoints for multi-angle inspection."""
    if not azimuths_deg:
        raise ValueError("azimuths_deg must not be empty")

    target = np.zeros(3, dtype=np.float64)
    up = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if up_axis == "z"
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    proj = _build_projection_matrix(
        camera_distance=camera_distance,
        fov_deg=fov_deg,
        projection=projection,
        ortho_half_extent=ortho_half_extent,
        aspect=aspect,
    )
    elev_rad = math.radians(elevation_deg)
    cos_el = math.cos(elev_rad)
    sin_el = math.sin(elev_rad)

    views: list[CameraView] = []
    for idx, az_deg in enumerate(azimuths_deg):
        az_rad = math.radians(az_deg)
        if up_axis == "z":
            direction = np.array(
                [math.cos(az_rad) * cos_el, math.sin(az_rad) * cos_el, sin_el],
                dtype=np.float64,
            )
        else:
            direction = np.array(
                [math.cos(az_rad) * cos_el, sin_el, math.sin(az_rad) * cos_el],
                dtype=np.float64,
            )
        eye = direction * float(camera_distance)
        view_mat = _look_at(eye, target, up)
        views.append(
            CameraView(
                view_index=idx,
                eye=eye.astype(np.float32),
                target=target.astype(np.float32),
                up=up.astype(np.float32),
                view_matrix=view_mat,
                proj_matrix=proj,
            )
        )
    return views


def fibonacci_sphere_views(
    num_views: int = 16,
    *,
    camera_distance: float = 3.1,
    fov_deg: float = 42.0,
    projection: Literal["perspective", "orthographic"] = "perspective",
    ortho_half_extent: float = 1.25,
    aspect: float = 1.0,
    up_axis: Literal["z", "y"] = "z",
) -> list[CameraView]:
    """Generate evenly distributed Fibonacci sphere viewpoints around the origin."""
    if num_views < 1:
        raise ValueError("num_views must be >= 1")

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    target = np.zeros(3, dtype=np.float64)
    up = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if up_axis == "z"
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    proj = _build_projection_matrix(
        camera_distance=camera_distance,
        fov_deg=fov_deg,
        projection=projection,
        ortho_half_extent=ortho_half_extent,
        aspect=aspect,
    )

    views: list[CameraView] = []
    for idx in range(num_views):
        # Midpoint sampling avoids exact poles while maintaining uniform area spacing
        polar = 1.0 - 2.0 * ((idx + 0.5) / float(num_views))
        radius_eq = math.sqrt(max(0.0, 1.0 - polar * polar))
        theta = golden_angle * idx
        if up_axis == "z":
            direction = np.array(
                [math.cos(theta) * radius_eq, math.sin(theta) * radius_eq, polar],
                dtype=np.float64,
            )
        else:
            direction = np.array(
                [math.cos(theta) * radius_eq, polar, math.sin(theta) * radius_eq],
                dtype=np.float64,
            )
        eye = direction * float(camera_distance)
        view_mat = _look_at(eye, target, up)
        views.append(
            CameraView(
                view_index=idx,
                eye=eye.astype(np.float32),
                target=target.astype(np.float32),
                up=up.astype(np.float32),
                view_matrix=view_mat,
                proj_matrix=proj,
            )
        )
    return views


class ModernGLRenderer:
    """Reusable standalone offscreen ModernGL context and FBO renderer."""

    def __init__(self, image_size: int = 1024) -> None:
        self.image_size = int(image_size)
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)

        self._face_id_prog = self.ctx.program(
            vertex_shader=_FACE_ID_VERTEX_SHADER,
            fragment_shader=_FACE_ID_FRAGMENT_SHADER,
        )
        self._normal_prog = self.ctx.program(
            vertex_shader=_NORMAL_VERTEX_SHADER,
            fragment_shader=_NORMAL_FRAGMENT_SHADER,
        )
        self._shaded_prog = self.ctx.program(
            vertex_shader=_SHADE_VERTEX_SHADER,
            fragment_shader=_SHADED_FRAGMENT_SHADER,
        )

        # Single-sample RGBA8 + depth FBO (zero MSAA so face IDs never bleed)
        self._color_tex = self.ctx.texture((self.image_size, self.image_size), 4, dtype="f1")
        self._color_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._depth_rb = self.ctx.depth_renderbuffer((self.image_size, self.image_size))
        self._fbo = self.ctx.framebuffer(
            color_attachments=[self._color_tex],
            depth_attachment=self._depth_rb,
        )

    def close(self) -> None:
        """Release GPU framebuffer, programs, and standalone OpenGL context."""
        for obj in (
            self._fbo,
            self._color_tex,
            self._depth_rb,
            self._face_id_prog,
            self._normal_prog,
            self._shaded_prog,
            self.ctx,
        ):
            try:
                obj.release()
            except Exception:
                pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def render_mesh_views(
        self,
        mesh: trimesh.Trimesh,
        *,
        config: RenderConfig | None = None,
        face_colors: np.ndarray | None = None,
        cameras: list[CameraView] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> list[RenderedView]:
        """Render face-ID, view-space normal, and shaded maps from Fibonacci viewpoints."""
        cfg = config or RenderConfig(image_size=self.image_size)
        if cfg.image_size != self.image_size:
            raise ValueError(
                f"Renderer initialized for {self.image_size}px, got config {cfg.image_size}px."
            )

        num_faces = len(mesh.faces)
        if num_faces == 0:
            raise ValueError("Cannot render an empty mesh.")
        if num_faces > MAX_ENCODABLE_FACES:
            raise ValueError(
                f"Mesh has {num_faces} faces, exceeding 24-bit face-ID limit ({MAX_ENCODABLE_FACES})."
            )

        # Unroll triangles so each triangle carries flat per-face normal, color, and face_id
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        tri_pos = np.ascontiguousarray(verts[faces].reshape(-1, 3), dtype=np.float32)

        face_ids = np.repeat(np.arange(num_faces, dtype=np.int32), 3)
        tri_face_ids = np.ascontiguousarray(face_ids, dtype=np.int32)

        face_normals = np.asarray(mesh.face_normals, dtype=np.float32)
        tri_normals = np.ascontiguousarray(np.repeat(face_normals, 3, axis=0), dtype=np.float32)

        if face_colors is not None:
            fc = np.asarray(face_colors, dtype=np.float32)
            if fc.shape != (num_faces, 3):
                raise ValueError(f"Expected face_colors shape {(num_faces, 3)}, got {fc.shape}")
            if fc.max() > 1.0:
                fc = fc / 255.0
        else:
            fc = np.full((num_faces, 3), 0.78, dtype=np.float32)
        tri_colors = np.ascontiguousarray(np.repeat(fc, 3, axis=0), dtype=np.float32)

        vbo_pos = self.ctx.buffer(tri_pos.tobytes())
        vbo_fid = self.ctx.buffer(tri_face_ids.tobytes())
        vbo_nrm = self.ctx.buffer(tri_normals.tobytes())
        vbo_col = self.ctx.buffer(tri_colors.tobytes())

        vao_fid = self.ctx.vertex_array(
            self._face_id_prog,
            [(vbo_pos, "3f", "in_pos"), (vbo_fid, "1i", "in_face_id")],
        )
        vao_normal = self.ctx.vertex_array(
            self._normal_prog,
            [
                (vbo_pos, "3f", "in_pos"),
                (vbo_nrm, "3f", "in_normal"),
            ],
        )
        vao_shaded = self.ctx.vertex_array(
            self._shaded_prog,
            [
                (vbo_pos, "3f", "in_pos"),
                (vbo_nrm, "3f", "in_normal"),
                (vbo_col, "3f", "in_color"),
            ],
        )

        cameras = (
            cameras
            if cameras is not None
            else fibonacci_sphere_views(
                cfg.num_views,
                camera_distance=cfg.camera_distance,
                fov_deg=cfg.fov_deg,
                projection=cfg.projection,
                ortho_half_extent=cfg.ortho_half_extent,
                aspect=1.0,
                up_axis=cfg.up_axis,
            )
        )

        if cfg.double_sided:
            self.ctx.disable(moderngl.CULL_FACE)
        else:
            self.ctx.enable(moderngl.CULL_FACE)

        bg_r, bg_g, bg_b = (c / 255.0 for c in cfg.background_rgb)
        results: list[RenderedView] = []
        vertex_count = num_faces * 3
        size = self.image_size

        try:
            self._fbo.use()
            self.ctx.viewport = (0, 0, size, size)

            for idx, cam in enumerate(cameras):
                if progress_cb is not None:
                    progress_cb(
                        "render",
                        (idx + 0.5) / len(cameras),
                        f"Rendering view {idx + 1}/{len(cameras)}...",
                    )

                mvp = cam.proj_matrix @ cam.view_matrix
                # OpenGL expects column-major matrices, so transpose row-major numpy matrices
                mvp_bytes = np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes()
                view_rot_bytes = np.ascontiguousarray(cam.view_matrix[:3, :3].T, dtype=np.float32).tobytes()

                # 1. Exact unantialiased 24-bit face-ID pass (0xFFFFFF background sentinel)
                self._fbo.clear(1.0, 1.0, 1.0, 1.0, depth=1.0)
                self._face_id_prog["u_mvp"].write(mvp_bytes)
                vao_fid.render(moderngl.TRIANGLES, vertices=vertex_count)
                raw_fid = np.frombuffer(
                    self._fbo.read(components=3, dtype="f1"), dtype=np.uint8
                ).reshape(size, size, 3)
                face_id_rgb = np.ascontiguousarray(np.flipud(raw_fid))
                packed = (
                    face_id_rgb[..., 0].astype(np.int32)
                    | (face_id_rgb[..., 1].astype(np.int32) << 8)
                    | (face_id_rgb[..., 2].astype(np.int32) << 16)
                )
                # Clamp 0xFFFFFF sentinel and any OOB value cleanly to -1
                valid_mask = (packed >= 0) & (packed < num_faces)
                face_id_map = np.where(valid_mask, packed, -1).astype(np.int32)

                # 2. View-space normal map pass
                self._fbo.clear(bg_r, bg_g, bg_b, 1.0, depth=1.0)
                self._normal_prog["u_mvp"].write(mvp_bytes)
                self._normal_prog["u_view_rot"].write(view_rot_bytes)
                self._normal_prog["u_double_sided"].value = bool(cfg.double_sided)
                vao_normal.render(moderngl.TRIANGLES, vertices=vertex_count)
                raw_nrm = np.frombuffer(
                    self._fbo.read(components=3, dtype="f1"), dtype=np.uint8
                ).reshape(size, size, 3)
                normal_map = np.ascontiguousarray(np.flipud(raw_nrm))

                # 3. Shaded clay render pass
                self._fbo.clear(bg_r, bg_g, bg_b, 1.0, depth=1.0)
                self._shaded_prog["u_mvp"].write(mvp_bytes)
                self._shaded_prog["u_view_rot"].write(view_rot_bytes)
                self._shaded_prog["u_double_sided"].value = bool(cfg.double_sided)
                vao_shaded.render(moderngl.TRIANGLES, vertices=vertex_count)
                raw_shd = np.frombuffer(
                    self._fbo.read(components=3, dtype="f1"), dtype=np.uint8
                ).reshape(size, size, 3)
                shaded_image = np.ascontiguousarray(np.flipud(raw_shd))

                results.append(
                    RenderedView(
                        view_index=idx,
                        camera=cam,
                        face_id_map=face_id_map,
                        face_id_rgb=face_id_rgb,
                        normal_map=normal_map,
                        shaded_image=shaded_image,
                        foreground_mask=valid_mask,
                    )
                )
        finally:
            for obj in (vao_fid, vao_normal, vao_shaded, vbo_pos, vbo_fid, vbo_nrm, vbo_col):
                try:
                    obj.release()
                except Exception:
                    pass

        if progress_cb is not None:
            progress_cb("render", 1.0, f"Rendered {len(results)} views at {size}x{size}.")

        return results


def render_multiview(
    mesh: trimesh.Trimesh,
    *,
    config: RenderConfig | None = None,
    face_colors: np.ndarray | None = None,
    cameras: list[CameraView] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> list[RenderedView]:
    """Convenience wrapper that creates a standalone ModernGLRenderer and renders all views."""
    cfg = config or RenderConfig()
    with ModernGLRenderer(image_size=cfg.image_size) as renderer:
        return renderer.render_mesh_views(
            mesh,
            config=cfg,
            face_colors=face_colors,
            cameras=cameras,
            progress_cb=progress_cb,
        )
