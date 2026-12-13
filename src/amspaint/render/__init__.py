"""Offscreen ModernGL multi-view rendering for face-ID, normal, and shaded maps."""

from amspaint.render.moderngl_views import (
    FACE_ID_SENTINEL,
    CameraView,
    ModernGLRenderer,
    RenderConfig,
    RenderedView,
    fibonacci_sphere_views,
    render_multiview,
)

__all__ = [
    "FACE_ID_SENTINEL",
    "CameraView",
    "ModernGLRenderer",
    "RenderConfig",
    "RenderedView",
    "fibonacci_sphere_views",
    "render_multiview",
]
