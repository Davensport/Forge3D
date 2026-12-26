"""Forge3D Phase 3 — Local inspection, rendering, geometry analysis, comparison, and reporting."""

from forge3d.inspection.renderer import (
    STANDARD_VIEWS,
    SUPPORTED_PASSES,
    InspectionRenderConfig,
    InspectionRenderResult,
    compute_render_cache_key,
    render_inspection_for_mesh,
    render_region_closeup_for_mesh,
    render_studio_preview,
)

__all__ = [
    "STANDARD_VIEWS",
    "SUPPORTED_PASSES",
    "InspectionRenderConfig",
    "InspectionRenderResult",
    "compute_render_cache_key",
    "render_inspection_for_mesh",
    "render_region_closeup_for_mesh",
    "render_studio_preview",
]
