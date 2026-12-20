"""Shared Hugging Face vision model lifecycle and progress helpers for segmentation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from amspaint import ensure_hf_home

ProgressCallback = Callable[[str, float, str], None]


def emit_progress(
    progress_cb: ProgressCallback | None,
    stage: str,
    fraction: float,
    message: str,
) -> None:
    """Invoke a progress callback with a clamped [0.0, 1.0] fraction."""
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))), message)


class BaseVisionModel:
    """Lazy-loaded Hugging Face vision model wrapper with CUDA dtype and unload management."""

    _model_cls: Any = None
    _processor_cls: Any = None
    _cuda_dtype: torch.dtype = torch.float16
    _load_with_dtype: bool = False

    def __init__(self, model_id: str, *, device: str | None = None) -> None:
        ensure_hf_home()
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda"):
            if (
                self._cuda_dtype is torch.bfloat16
                and torch.cuda.is_available()
                and not torch.cuda.is_bf16_supported()
            ):
                self.dtype = torch.float16
            else:
                self.dtype = self._cuda_dtype
        else:
            self.dtype = torch.float32
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is None or self._processor is None:
            self._processor = self._processor_cls.from_pretrained(self.model_id)
            if self._load_with_dtype:
                self._model = (
                    self._model_cls.from_pretrained(self.model_id, dtype=self.dtype)
                    .to(self.device)
                    .eval()
                )
            else:
                self._model = (
                    self._model_cls.from_pretrained(self.model_id)
                    .to(self.device, dtype=self.dtype)
                    .eval()
                )
        return self._model, self._processor

    def unload(self) -> None:
        """Release GPU memory held by the model and processor."""
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
