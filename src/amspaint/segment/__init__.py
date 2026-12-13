"""SAM 2.1 multi-view 3D lifting and SigLIP semantic region-to-spool matching."""

from amspaint.segment.sam_lifter import (
    RegionInfo,
    Sam2MeshLifter,
    SamLifterConfig,
    SegmentationResult,
    segment_mesh_multiview,
)
from amspaint.segment.siglip_matcher import (
    MatchConfig,
    MatchResult,
    SiglipRegionMatcher,
    SpoolTarget,
    match_regions_to_spools,
)

__all__ = [
    "MatchConfig",
    "MatchResult",
    "RegionInfo",
    "Sam2MeshLifter",
    "SamLifterConfig",
    "SegmentationResult",
    "SiglipRegionMatcher",
    "SpoolTarget",
    "match_regions_to_spools",
    "segment_mesh_multiview",
]
