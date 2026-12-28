"""Asset-agnostic Pydantic v2 schemas for Phase 5A.1 proxy, UV, baking & Godot verification."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.core.models import utc_now_iso

UvMethod = Literal["xatlas", "blender_smart_uv"]


def recommended_padding_px(resolution: int) -> int:
    """Scale bake dilation margin / UV island gutter proportionally to target texture resolution."""
    if resolution <= 1024:
        return 4
    if resolution <= 2048:
        return 8
    return 16


class FeatureProtectionZone(BaseModel):
    """Universal 3D region box (Blender Z-up) receiving higher decimation resistance or UV priority."""

    label: str
    bounds_min: list[float] = Field(min_length=3, max_length=3)
    bounds_max: list[float] = Field(min_length=3, max_length=3)
    weight: float = Field(default=0.35, ge=0.0, le=0.9)
    uv_priority_scale: float = Field(default=1.6, ge=1.0, le=3.5)


class ProxyConfig(BaseModel):
    """Configurable non-destructive baking proxy generation parameters."""

    target_triangles: int = Field(default=70000, ge=100, le=2000000)
    per_object_targets: dict[str, int] | None = None
    min_object_triangles: int = Field(default=250, ge=20, le=500000)
    feature_protection_zones: list[FeatureProtectionZone] = Field(default_factory=list)
    socket_positions_blender: list[list[float]] = Field(default_factory=list)
    vg_factor: float = Field(default=0.25, ge=0.0, le=5.0)
    curvature_weight: float = Field(default=0.25, ge=0.0, le=0.9)
    sharp_edge_weight: float = Field(default=0.45, ge=0.0, le=0.9)
    boundary_weight: float = Field(default=0.75, ge=0.0, le=0.95)
    export_distance_diag: bool = True
    heat_max_dist_ratio: float = Field(default=0.006, gt=0.0001, le=0.25)
    merge_source_vertices: bool = True


class ObjectProxyMetrics(BaseModel):
    object_name: str
    high_verts: int = 0
    high_tris: int = 0
    target_tris: int = 0
    proxy_verts: int = 0
    proxy_tris: int = 0
    reduction_ratio: float = 0.0
    protected_verts: int = 0
    degenerates_collapsed: int = 0
    new_open_boundary_edges: int = 0
    new_non_manifold_edges: int = 0
    proxy_open_boundary_edges: int = 0
    proxy_non_manifold_edges: int = 0
    proxy_degenerate_triangles: int = 0
    proxy_components: int = 0
    proxy_watertight: bool = False
    dist_mean: float = 0.0
    dist_p50: float = 0.0
    dist_p95: float = 0.0
    dist_p99: float = 0.0
    dist_max: float = 0.0
    dist_p95_pct_diag: float = 0.0
    dist_max_pct_diag: float = 0.0
    zone_retention: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ProxyResult(BaseModel):
    source_glb_path: str
    source_sha256: str
    output_glb_path: str
    output_sha256: str
    output_size_bytes: int = 0
    dist_diag_glb_path: str = ""
    bbox_diagonal: float = 0.0
    object_count: int = 0
    socket_count: int = 0
    total_high_verts: int = 0
    total_high_tris: int = 0
    total_proxy_verts: int = 0
    total_proxy_tris: int = 0
    total_reduction_ratio: float = 0.0
    dist_mean: float = 0.0
    dist_p50: float = 0.0
    dist_p95: float = 0.0
    dist_p99: float = 0.0
    dist_max: float = 0.0
    dist_p95_pct_diag: float = 0.0
    dist_max_pct_diag: float = 0.0
    silhouette_iou_by_view: dict[str, float] = Field(default_factory=dict)
    silhouette_iou_mean: float | None = None
    high_pairwise_overlaps: dict[str, int] = Field(default_factory=dict)
    proxy_pairwise_overlaps: dict[str, int] = Field(default_factory=dict)
    objects: list[ObjectProxyMetrics] = Field(default_factory=list)
    independent_geo_summary: dict[str, Any] = Field(default_factory=dict)
    delimit_note: str = ""
    elapsed_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    cache_hit: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class UvConfig(BaseModel):
    uv_method: UvMethod = "xatlas"
    resolution: int = Field(default=2048, ge=256, le=8192)
    padding_px: int | None = None
    allow_fallback_smart_uv: bool = True
    feature_priority_zones: list[FeatureProtectionZone] = Field(default_factory=list)
    priority_scale: float = Field(default=1.6, ge=1.0, le=3.5)
    angle_limit_deg: float = Field(default=66.0, ge=15.0, le=89.0)
    unique_islands_only: bool = True
    export_uv_layout_png: bool = True
    overlap_raster_size: int = Field(default=1024, ge=256, le=2048)

    def resolved_padding_px(self) -> int:
        return int(self.padding_px) if self.padding_px is not None else recommended_padding_px(self.resolution)


class ObjectUvMetrics(BaseModel):
    object_name: str
    uv_method_used: str = "xatlas"
    orig_vertex_count: int = 0
    uv_vertex_count: int = 0
    seam_split_vertices: int = 0
    triangle_count: int = 0
    island_count: int = 0
    packing_efficiency_pct: float = 0.0
    degenerate_uv_triangles: int = 0
    overlapping_texels: int = 0
    overlapping_texel_pct: float = 0.0
    has_overlaps: bool = False
    area_distortion_p50: float = 1.0
    area_distortion_p95: float = 1.0
    conformal_distortion_p95: float = 1.0
    texel_density_min: float = 0.0
    texel_density_median: float = 0.0
    texel_density_max: float = 0.0
    zone_texel_density: dict[str, float] = Field(default_factory=dict)
    uv_layout_png_path: str = ""
    out_of_bounds_uv_count: int = 0


class UvResult(BaseModel):
    proxy_glb_path: str
    proxy_sha256: str
    output_glb_path: str
    output_sha256: str
    output_size_bytes: int = 0
    uv_method_used: str = "xatlas"
    xatlas_version: str = ""
    fallback_used: bool = False
    fallback_reason: str = ""
    resolution: int = 2048
    padding_px: int = 8
    roundtrip_verified: bool = False
    objects: list[ObjectUvMetrics] = Field(default_factory=list)
    mean_packing_efficiency_pct: float = 0.0
    total_degenerate_uv_triangles: int = 0
    any_overlaps: bool = False
    elapsed_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    cache_hit: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class BakeConfig(BaseModel):
    resolution: int = Field(default=2048, ge=256, le=4096)
    padding_px: int | None = None
    cage_extrusion_ratio: float = Field(default=0.012, gt=0.0001, le=0.25)
    max_ray_distance_ratio: float = Field(default=0.035, gt=0.0005, le=0.5)
    ao_distance_ratio: float = Field(default=0.14, gt=0.005, le=2.0)
    cavity_distance_ratio: float = Field(default=0.018, gt=0.001, le=0.5)
    ao_samples: int = Field(default=32, ge=4, le=256)
    prefer_gpu: bool = True
    retry_miss_threshold: float = Field(default=0.015, ge=0.0, le=0.5)
    component_id_prefix: str = ""

    def resolved_padding_px(self) -> int:
        return int(self.padding_px) if self.padding_px is not None else recommended_padding_px(self.resolution)


class ComponentBakeMetrics(BaseModel):
    component_name: str
    high_object_name: str = ""
    component_dir: str = ""
    resolution: int = 2048
    padding_px: int = 8
    cage_extrusion: float = 0.0
    max_ray_distance: float = 0.0
    ao_distance: float = 0.0
    cavity_distance: float = 0.0
    uv_island_pixels: int = 0
    hit_pixels: int = 0
    missed_ray_pixels: int = 0
    coverage_pct: float = 0.0
    missed_ray_pct: float = 0.0
    retry_count: int = 0
    component_id_color_rgba: list[float] = Field(default_factory=list)
    maps: dict[str, str] = Field(default_factory=dict)
    coverage_diag_png_path: str = ""
    invalid_pixel_counts: dict[str, int] = Field(default_factory=dict)


class BakeResult(BaseModel):
    master_glb_path: str
    master_sha256: str
    uv_proxy_glb_path: str
    uv_proxy_sha256: str
    exported_baked_glb_path: str = ""
    exported_baked_sha256: str = ""
    device_used: str = "CPU"
    gpu_to_cpu_fallback: bool = False
    resolution: int = 2048
    padding_px: int = 8
    ao_samples: int = 32
    cache_key: str = ""
    cache_hit: bool = False
    components: list[ComponentBakeMetrics] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    peak_rss_mb: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class TextureCacheKey(BaseModel):
    master_sha256: str
    proxy_config_hash: str
    uv_config_hash: str
    bake_config_hash: str
    tool_version: str
    combined_key: str


class InvalidationReport(BaseModel):
    cache_valid: bool
    invalidated_components: list[str] = Field(default_factory=list)
    preserved_components: list[str] = Field(default_factory=list)
    full_atlas_invalidation: bool = False
    reasons: list[str] = Field(default_factory=list)


class GodotImportVerification(BaseModel):
    glb_path: str
    structural_glb_ok: bool = False
    structural_report: dict[str, Any] = Field(default_factory=dict)
    godot_executable: str = ""
    godot_version: str = ""
    godot_engine_import_tested: bool = False
    godot_engine_import_ok: bool = False
    imported_mesh_count: int = 0
    imported_socket_names: list[str] = Field(default_factory=list)
    imported_materials_with_normal: int = 0
    imported_has_uvs: bool = False
    imported_has_normals: bool = False
    imported_has_tangents: bool = False
    imported_material_count: int = 0
    imported_materials_with_albedo: int = 0
    imported_materials_with_roughness: int = 0
    imported_materials_with_metallic: int = 0
    imported_materials_with_ao: int = 0
    imported_triangle_count: int = 0
    imported_material_names: list[str] = Field(default_factory=list)
    imported_mesh_names: list[str] = Field(default_factory=list)
    godot_screenshot_paths: dict[str, str] = Field(default_factory=dict)
    godot_render_backend: str = ""
    godot_errors: list[str] = Field(default_factory=list)
    godot_stdout_tail: str = ""
    elapsed_seconds: float = 0.0


class Phase5A1AssetManifest(BaseModel):
    """Versioned manifest linking immutable high-poly master to derived 5A.1 proxy/UV/bake outputs."""

    schema_version: int = 1
    asset_name: str
    master_glb_path: str
    master_sha256: str
    assembly_mode: Literal["single_or_merged", "modular_rigid"] = "single_or_merged"
    component_hashes: dict[str, str] = Field(default_factory=dict)
    cache_key: str = ""
    proxy: ProxyResult | None = None
    uv: UvResult | None = None
    bake: BakeResult | None = None
    godot_verification: GodotImportVerification | None = None
    # Reserved hook for future Phase 7/9 LOD generation (not implemented in Phase 5A.1)
    lod_levels: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Phase 5A.2 Universal Multi-View Reference Projection & PBR Material Schemas
# ---------------------------------------------------------------------------

ProvenanceCode = Literal[0, 1, 2, 3, 4, 5, 6]
# 0 = unresolved
# 1 = observed_dedicated (dedicated component reference)
# 2 = observed_global (single dominant global view)
# 3 = blended_multiview (multiple agreeing views blended)
# 4 = inferred_symmetry (asymmetry-guarded bilateral mirror)
# 5 = inferred_zone_propagation (zone-constrained pull-push / inpaint)
# 6 = procedural_material (synthesized procedural interior/fallback)

PROVENANCE_LABELS: dict[int, str] = {
    0: "unresolved",
    1: "observed_dedicated",
    2: "observed_global",
    3: "blended_multiview",
    4: "inferred_symmetry",
    5: "inferred_zone_propagation",
    6: "procedural_material",
}


class PlaneDomain(BaseModel):
    """Universal oriented plane defining a component reference domain (e.g. AssemblyGraph cut_spec)."""

    kind: Literal["plane"] = "plane"
    origin: list[float] = Field(min_length=3, max_length=3)
    normal: list[float] = Field(min_length=3, max_length=3)
    keep_side: Literal["positive", "negative"] = "positive"
    collar_width: float = Field(default=0.04, ge=0.0, le=0.5)
    exclude_aabbs: list[dict[str, Any]] = Field(default_factory=list)
    keep_primary_island_only: bool = False


class BoxDomain(BaseModel):
    """Universal axis-aligned 3D bounding box (Blender Z-up) defining a domain."""

    kind: Literal["box"] = "box"
    bounds_min: list[float] = Field(min_length=3, max_length=3)
    bounds_max: list[float] = Field(min_length=3, max_length=3)
    collar_width: float = Field(default=0.02, ge=0.0, le=0.5)
    exclude_aabbs: list[dict[str, Any]] = Field(default_factory=list)
    keep_primary_island_only: bool = False


class ReferenceViewSpec(BaseModel):
    """Single reference image input for multi-view projection (global or dedicated component)."""

    view_name: str
    image_path: str
    priority: Literal["global", "dedicated"] = "global"
    domain_id: str = "global"
    component_domain: PlaneDomain | BoxDomain | None = None
    object_name: str = ""
    manual_offset_xy: list[float] = Field(default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2)
    manual_scale_xy: list[float] = Field(default_factory=lambda: [1.0, 1.0], min_length=2, max_length=2)
    weight_multiplier: float = Field(default=1.0, gt=0.0, le=20.0)


class PbrMaterialPreset(BaseModel):
    """Universal physically calibrated PBR preset (asset- and character-agnostic)."""

    preset_id: str
    display_name: str
    category: Literal["organic", "textile", "structural", "metal", "transparent_wet", "foliage", "emissive"]
    roughness_base: float = Field(ge=0.02, le=1.0)
    roughness_min: float = Field(ge=0.02, le=1.0)
    roughness_max: float = Field(ge=0.02, le=1.0)
    metallic_base: float = Field(default=0.0, ge=0.0, le=1.0)
    metallic_min: float = Field(default=0.0, ge=0.0, le=1.0)
    metallic_max: float = Field(default=0.0, ge=0.0, le=1.0)
    curvature_roughness_gain: float = Field(default=-0.08, ge=-0.45, le=0.45)
    cavity_roughness_gain: float = Field(default=0.14, ge=-0.3, le=0.5)
    specular_ior_level: float = Field(default=0.5, ge=0.0, le=1.0)
    subsurface_hint: float = Field(default=0.0, ge=0.0, le=1.0)
    procedural_pattern: Literal["none", "wood_plank", "scales", "leather", "cloth", "metal_brushed"] = "none"


class MaterialZoneSpec(BaseModel):
    """Independently editable material zone (pure data — zero engine hardcoding)."""

    zone_id: str
    label: str
    preset_id: str
    color_prototypes_rgb: list[list[int]] = Field(default_factory=list)
    color_tolerance_de: float = Field(default=28.0, ge=2.0, le=120.0)
    spatial_bounds: list[FeatureProtectionZone] = Field(default_factory=list)
    plane_domains: list[PlaneDomain] = Field(default_factory=list)
    component_names: list[str] = Field(default_factory=list)
    require_unseen_only: bool = False
    normal_z_max: float | None = None
    ao_max: float | None = None
    ao_min: float | None = None
    roughness_offset: float = Field(default=0.0, ge=-0.6, le=0.6)
    metallic_override: float | None = Field(default=None, ge=0.0, le=1.0)
    albedo_tint_rgb: list[float] | None = None
    albedo_hsv_adjust: list[float] | None = None  # [hue_deg, sat_scale, val_scale]
    base_color_fallback_rgb: list[int] | None = None
    unseen_fill_strategy: Literal["inherit_zone", "procedural_wood", "procedural_preset"] = "inherit_zone"
    display_color_rgb: list[int] = Field(default_factory=lambda: [160, 160, 160], min_length=3, max_length=3)
    priority: int = Field(default=10, ge=0, le=100)


MaterialStyleMode = Literal["stylized", "realistic"]
AoPolicy = Literal["full_baked", "reference_projected", "blend_custom", "none"]
AssetMaterialHint = Literal[
    "auto",
    "organic_character",
    "organic_creature",
    "hard_surface_prop",
    "architecture",
    "vegetation",
]


class StylizedMaterialConfig(BaseModel):
    """Reusable, asset-agnostic style & AO policy configuration for PBR synthesis."""

    style_mode: MaterialStyleMode = "stylized"
    ao_policy: AoPolicy = "reference_projected"
    ao_observed_strength: float = Field(default=0.22, ge=0.0, le=1.0)
    ao_unseen_strength: float = Field(default=0.65, ge=0.0, le=1.0)
    ao_floor: float = Field(default=0.58, ge=0.0, le=1.0)
    normal_strength: float = Field(default=0.78, ge=0.0, le=2.0)
    shadow_lift_floor_l: float = Field(default=16.0, ge=0.0, le=45.0)
    max_metallic_cap: float = Field(default=0.88, ge=0.0, le=1.0)
    min_dielectric_roughness: float = Field(default=0.44, ge=0.05, le=0.95)
    enable_auto_zone_inference: bool = True
    asset_hint: AssetMaterialHint = "auto"


class MaterialZoneConfig(BaseModel):
    """Editable collection of material zones for an asset or component."""

    asset_name: str
    default_preset_id: str = "stone_concrete"
    zones: list[MaterialZoneSpec] = Field(default_factory=list)
    auto_cluster_unassigned: bool = False
    bilateral_smooth_sigma_space: float = Field(default=2.0, ge=0.0, le=12.0)
    min_region_px: int = Field(default=48, ge=0, le=2000)
    specular_invariant_metals: bool = True
    metal_luma_weight: float = Field(default=0.45, ge=0.1, le=1.0)
    pbr_boundary_feather_sigma: float = Field(default=1.2, ge=0.0, le=4.0)
    style_config: StylizedMaterialConfig | None = None


class ProjectionConfig(BaseModel):
    """Deterministic multi-view projection, delighting & unseen-fill settings."""

    views: list[ReferenceViewSpec] = Field(default_factory=list)
    render_resolution: int = Field(default=1024, ge=256, le=2048)
    silhouette_erode_px: int = Field(default=3, ge=0, le=16)
    depth_tolerance_ratio: float = Field(default=0.012, gt=0.001, le=0.15)
    depth_edge_grad_ratio: float = Field(default=0.025, gt=0.001, le=0.25)
    min_ndotv: float = Field(default=0.22, ge=0.02, le=0.85)
    angle_power: float = Field(default=3.2, ge=1.0, le=8.0)
    enable_color_balancing: bool = True
    max_silhouette_snap_px: int = Field(default=8, ge=0, le=32)
    delight_ao_strength: float = Field(default=0.38, ge=0.0, le=0.9)
    delight_specular_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    delight_directional_strength: float = Field(default=0.30, ge=0.0, le=0.9)
    enable_symmetry_fill: bool = True
    symmetry_max_lab_de: float = Field(default=14.0, ge=2.0, le=60.0)
    gutter_dilation_px: int | None = None
    inpaint_radius_px: int = Field(default=7, ge=1, le=25)
    disagreement_de_threshold: float = Field(default=22.0, ge=5.0, le=80.0)
    apply_ao_crevice_lift: bool = True
    # Phase 5A.2.1 universal upgrades
    projection_mode: Literal["weighted_average", "dominant_view"] = "dominant_view"
    dominant_sharpness: float = Field(default=12.0, ge=1.0, le=40.0)
    dominant_secondary_ratio: float = Field(default=0.72, ge=0.1, le=1.0)
    max_secondary_de: float = Field(default=16.0, ge=2.0, le=80.0)
    occluder_dilate_px: int = Field(default=12, ge=0, le=64)
    use_edge_aware_registration: bool = True
    use_analytical_uv_raster: bool = True
    occluder_objects: list[str] = Field(default_factory=list)
    # R1 primary-reference preservation & constrained DIS optical flow
    primary_view_name: str = "front"
    primary_view_preservation: bool = False
    primary_ownership_min_ndotv: float = Field(default=0.28, ge=0.05, le=0.85)
    primary_transition_width: float = Field(default=0.14, ge=0.02, le=0.45)
    primary_disagreement_reject_de: float = Field(default=14.0, ge=3.0, le=60.0)
    seam_gradient_avoidance: float = Field(default=0.35, ge=0.0, le=1.0)
    enable_dis_flow_registration: bool = False
    dis_flow_max_px: float = Field(default=10.0, ge=1.0, le=32.0)
    dis_flow_max_fb_err_px: float = Field(default=2.5, ge=0.5, le=10.0)
    dis_flow_min_jacobian: float = Field(default=0.40, ge=0.1, le=0.9)


class TexturingCoverageMetrics(BaseModel):
    """Separates geometry bake coverage from actual reference observation & inferred fills."""

    uv_island_pixels: int = 0
    geometry_bake_coverage_pct: float = 0.0
    reference_direct_observed_pct: float = 0.0
    reference_dedicated_pct: float = 0.0
    reference_global_pct: float = 0.0
    reference_blended_pct: float = 0.0
    inferred_symmetry_pct: float = 0.0
    inferred_zone_propagation_pct: float = 0.0
    procedural_fill_pct: float = 0.0
    unresolved_pct: float = 0.0
    excluded_behind_attachment_pct: float = 0.0
    mean_confidence: float = 0.0
    high_disagreement_pct: float = 0.0
    symmetry_blocked_asymmetric_voxels: int = 0
    per_view_registration: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ComponentTexturingResult(BaseModel):
    component_name: str
    output_dir: str
    resolution: int = 2048
    padding_px: int = 8
    maps: dict[str, str] = Field(default_factory=dict)
    coverage: TexturingCoverageMetrics = Field(default_factory=TexturingCoverageMetrics)
    zone_pixel_shares_pct: dict[str, float] = Field(default_factory=dict)
    zone_config_path: str = ""
    normal_strength_used: float = 1.0
    ao_policy_used: str = "full_baked"
    style_mode_used: str = "realistic"
    elapsed_seconds: float = 0.0
    reused_cached_component: bool = False


class Phase5A2TexturingResult(BaseModel):
    schema_version: int = 1
    asset_name: str
    uv_proxy_glb_path: str
    uv_proxy_sha256: str
    exported_pbr_glb_path: str = ""
    exported_pbr_glb_sha256: str = ""
    exported_pbr_glb_size_bytes: int = 0
    components: list[ComponentTexturingResult] = Field(default_factory=list)
    godot_verification: GodotImportVerification | None = None
    elapsed_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Milestone R2-B Universal AI-First Regional Texture Fusion Schemas
# ---------------------------------------------------------------------------

RegionalMetadataSource = Literal[
    "assembly_graph",
    "manual_override",
    "auto_detected_future",
    "regional_generated_future",
]


class RegionalDetailSpec(BaseModel):
    """Asset-agnostic specification for selective high-detail regional fusion over an AI base."""

    region_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    role_tag: str = "focal_detail"
    source_kind: RegionalMetadataSource = "assembly_graph"
    plane_domain: PlaneDomain | None = None
    box_domain: BoxDomain | None = None
    camera_domain_id: str = "head"
    dedicated_view_names: list[str] = Field(default_factory=lambda: ["front", "left", "right"])
    priority: int = Field(default=50, ge=0, le=100)
    core_ndotv_min: float = Field(default=0.22, ge=0.05, le=0.85)
    core_ndotv_full: float = Field(default=0.46, ge=0.10, le=0.95)
    hf_sigma_px: float = Field(default=4.5, ge=1.0, le=20.0)
    hf_strength: float = Field(default=0.72, ge=0.0, le=2.0)
    core_replace_max_weight: float = Field(default=0.92, ge=0.0, le=1.0)
    protect_metallic_above: float = Field(default=0.35, ge=0.05, le=0.98)
    preserve_vivid_accent_sat: float = Field(default=0.50, ge=0.15, le=0.95)
    depth_tolerance_ratio: float = Field(default=0.014, gt=0.001, le=0.15)


class RegionalFusionConfig(BaseModel):
    """Reusable AI-first regional texture fusion configuration (zero asset hardcoding)."""

    regions: list[RegionalDetailSpec] = Field(default_factory=list)
    enable_local_color_match: bool = True
    color_match_clusters: int = Field(default=4, ge=1, le=12)
    match_luma_strength: float = Field(default=0.90, ge=0.0, le=1.0)
    match_chroma_strength: float = Field(default=0.72, ge=0.0, le=1.0)
    enable_focal_orm_recovery: bool = True
    use_marigold_delight: bool = False


class RegionalFusionResult(BaseModel):
    """Result & provenance metrics for an AI-first regional texture fusion pass."""

    schema_version: int = 1
    uv_proxy_glb_path: str
    uv_proxy_sha256: str
    correspondence_ok: bool = True
    correspondence_detail: str = ""
    base_resolution: int = 4096
    regions_processed: list[str] = Field(default_factory=list)
    shares_pct: dict[str, float] = Field(default_factory=dict)
    per_region_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    maps: dict[str, str] = Field(default_factory=dict)
    elapsed_seconds: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
