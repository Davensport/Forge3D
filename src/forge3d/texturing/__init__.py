"""Phase 5A.1 universal proxy optimization, UV unwrapping, Cycles high-to-low baking & Godot smoke."""

from forge3d.texturing.baking import (
    TOOL_PIPELINE_VERSION,
    analyze_invalidation,
    compute_stage_cache_key,
    run_high_to_low_bake,
)
from forge3d.texturing.godot_smoke import (
    run_godot_headless_import_smoke,
    verify_baked_glb_structural,
)
from forge3d.texturing.mesh_prep import generate_versioned_proxy
from forge3d.texturing.pipeline import Phase5A1Pipeline
from forge3d.texturing.schemas import (
    BakeConfig,
    BakeResult,
    ComponentBakeMetrics,
    FeatureProtectionZone,
    GodotImportVerification,
    InvalidationReport,
    ObjectProxyMetrics,
    ObjectUvMetrics,
    Phase5A1AssetManifest,
    ProxyConfig,
    ProxyResult,
    TextureCacheKey,
    UvConfig,
    UvResult,
)
from forge3d.texturing.uv_unwrap import unwrap_proxy_with_xatlas

__all__ = [
    "BakeConfig",
    "BakeResult",
    "ComponentBakeMetrics",
    "FeatureProtectionZone",
    "GodotImportVerification",
    "InvalidationReport",
    "ObjectProxyMetrics",
    "ObjectUvMetrics",
    "Phase5A1AssetManifest",
    "Phase5A1Pipeline",
    "ProxyConfig",
    "ProxyResult",
    "TOOL_PIPELINE_VERSION",
    "TextureCacheKey",
    "UvConfig",
    "UvResult",
    "analyze_invalidation",
    "compute_stage_cache_key",
    "generate_versioned_proxy",
    "run_godot_headless_import_smoke",
    "run_high_to_low_bake",
    "unwrap_proxy_with_xatlas",
    "verify_baked_glb_structural",
]
