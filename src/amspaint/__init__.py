"""AMSPaint: Offline multi-color 3D mesh auto-painting for Bambu Studio and OrcaSlicer."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "1.1.0"

DEFAULT_HF_HOME = Path(r"D:\hf-cache")


def ensure_hf_home() -> Path:
    """Ensure HF_HOME is configured, defaulting to D:\\hf-cache if present."""
    configured = os.environ.get("HF_HOME")
    if configured:
        return Path(configured)
    if DEFAULT_HF_HOME.exists():
        os.environ["HF_HOME"] = str(DEFAULT_HF_HOME)
        return DEFAULT_HF_HOME
    fallback = Path.home() / ".cache" / "huggingface"
    os.environ["HF_HOME"] = str(fallback)
    return fallback


__all__ = ["DEFAULT_HF_HOME", "__version__", "ensure_hf_home"]
