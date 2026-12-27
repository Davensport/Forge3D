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
