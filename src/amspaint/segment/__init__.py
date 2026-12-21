"""Segmentation and painting engines: CPU texture quantization, SAM 2.1 lifting, Qwen3-VL SoM, and SigLIP matching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from amspaint.segment.texture_painter import (
    TexturePaintConfig,
    TexturePaintResult,
    TextureRegionInfo,
    area_weighted_kmeans_lab,
    auto_pick_spools,
    auto_pick_spools_for_bundle,
    ciede2000,
    linear_rgb_to_xyz,
    paint_textured_mesh,
    sample_triangle_colors,
    srgb_to_lab,
    srgb_to_linear,
    subdivide_color_edges,
    xyz_to_lab,
)

if TYPE_CHECKING:
    from amspaint.segment.sam_lifter import (
        BasePartFieldLifter,
        LifterBackend,
        MeshSegmentationLifter,
        P3SamLifter,
        PartFieldConfig,
        PartFieldLifter,
        PartMaskProposals,
        RegionInfo,
        Sam2MeshLifter,
        SamLifterConfig,
        SegmentationResult,
        clean_and_consolidate_regions,
        cluster_part_field_features,
        create_mesh_lifter,
        detect_bilateral_symmetry,
        fuse_part_mask_proposals,
        segment_mesh_multiview,
    )
    from amspaint.segment.siglip_matcher import (
        MatchConfig,
        MatchResult,
        SiglipRegionMatcher,
        SpoolTarget,
        match_regions_to_spools,
    )
    from amspaint.segment.vlm_painter import (
        DEFAULT_VLM_MODEL_ID,
        QwenVLPainter,
        VlmPaintConfig,
        is_qwen_vl_available,
    )

_LAZY_SAM = {
    "BasePartFieldLifter",
    "LifterBackend",
    "MeshSegmentationLifter",
    "P3SamLifter",
    "PartFieldConfig",
    "PartFieldLifter",
    "PartMaskProposals",
    "RegionInfo",
    "Sam2MeshLifter",
    "SamLifterConfig",
    "SegmentationResult",
    "clean_and_consolidate_regions",
    "cluster_part_field_features",
    "create_mesh_lifter",
    "detect_bilateral_symmetry",
    "fuse_part_mask_proposals",
    "segment_mesh_multiview",
}
_LAZY_SIGLIP = {
    "MatchConfig",
    "MatchResult",
    "SiglipRegionMatcher",
    "SpoolTarget",
    "match_regions_to_spools",
}
_LAZY_VLM = {
    "DEFAULT_VLM_MODEL_ID",
    "QwenVLPainter",
    "VlmPaintConfig",
    "is_qwen_vl_available",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SAM:
        from amspaint.segment import sam_lifter

        return getattr(sam_lifter, name)
    if name in _LAZY_SIGLIP:
        from amspaint.segment import siglip_matcher

        return getattr(siglip_matcher, name)
    if name in _LAZY_VLM:
        from amspaint.segment import vlm_painter

        return getattr(vlm_painter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_VLM_MODEL_ID",
    "BasePartFieldLifter",
    "LifterBackend",
    "MatchConfig",
    "MatchResult",
    "MeshSegmentationLifter",
    "P3SamLifter",
    "PartFieldConfig",
    "PartFieldLifter",
    "PartMaskProposals",
    "QwenVLPainter",
    "RegionInfo",
    "Sam2MeshLifter",
    "SamLifterConfig",
    "SegmentationResult",
    "SiglipRegionMatcher",
    "SpoolTarget",
    "TexturePaintConfig",
    "TexturePaintResult",
    "TextureRegionInfo",
    "VlmPaintConfig",
    "area_weighted_kmeans_lab",
    "auto_pick_spools",
    "auto_pick_spools_for_bundle",
    "ciede2000",
    "clean_and_consolidate_regions",
    "cluster_part_field_features",
    "create_mesh_lifter",
    "detect_bilateral_symmetry",
    "fuse_part_mask_proposals",
    "is_qwen_vl_available",
    "linear_rgb_to_xyz",
    "match_regions_to_spools",
    "paint_textured_mesh",
    "sample_triangle_colors",
    "segment_mesh_multiview",
    "srgb_to_lab",
    "srgb_to_linear",
    "subdivide_color_edges",
    "xyz_to_lab",
]
