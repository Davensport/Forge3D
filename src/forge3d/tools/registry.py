"""Allowlisted Blender tool registry with explicit Pydantic parameter schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


class ToolCategory(str, Enum):
    GEOMETRY = "geometry"
    SCULPTING = "sculpting"
    INSPECTION = "inspection"
    MATERIALS = "materials"
    PROJECT = "project"


class EmptyParams(BaseModel):
    pass


class PathParam(BaseModel):
    path: str = Field(min_length=1)


class ImportModelParams(BaseModel):
    path: str = Field(min_length=1)
    merge_vertices: bool = False
    import_shading: str = Field(default="NORMALS", pattern="^(NORMALS|FLAT|SMOOTH)$")


class ImportGeneratedAssetParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Generated"
    assign_clay_material: bool = True
    location_offset: list[float] | None = None


class GetCollectionFingerprintParams(BaseModel):
    collection_name: str = "Forge3D_Refined"


class SyncRefinedCollectionParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Refined"
    assign_clay_material: bool = False
    preserve_transforms: bool = True
    hide_generated: bool = False


class ExportCollectionGlbParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Refined"
    apply_modifiers: bool = True
    export_normals: bool = True


class PreviewRegionSelectionParams(BaseModel):
    object_name: str = ""
    cut_spec: dict[str, Any] = Field(default_factory=dict)
    preview_glb_path: str = ""
    export_normals: bool = False


class ExtractComponentRegionParams(BaseModel):
    object_name: str = ""
    cut_spec: dict[str, Any] = Field(default_factory=dict)
    extracted_glb_path: str = Field(min_length=1)
    trimmed_base_glb_path: str = Field(min_length=1)
    export_normals: bool = False
    repair_mount_surface: bool = False


class PrepareComponentCandidateParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    prep_spec: dict[str, Any] = Field(default_factory=dict)
    export_normals: bool = False


class FitComponentToSocketParams(BaseModel):
    host_glb_path: str = Field(min_length=1)
    candidate_glb_path: str = Field(min_length=1)
    socket_origin_blender: list[float] = Field(min_length=3, max_length=3)
    socket_normal_blender: list[float] = Field(min_length=3, max_length=3)
    host_interface_diameter: float = 0.0
    fit_spec: dict[str, Any] | None = None
    explicit_transform: dict[str, Any] | None = None
    original_extracted_glb_path: str = ""
    fitted_preview_glb_path: str = ""
    export_normals: bool = False


class AssembleRigidSocketsParams(BaseModel):
    root_glb_path: str = Field(min_length=1)
    root_name: str = "Asset"
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    collection_name: str = "Forge3D_Assembly"
    output_glb_path: str = ""
    export_normals: bool = False


class IntegrateComponentSeamParams(BaseModel):
    host_glb_path: str = Field(min_length=1)
    candidate_glb_path: str = Field(min_length=1)
    fit_transform: dict[str, Any] | None = None
    collar_width_frac: float = Field(default=0.04, ge=0.01, le=0.10)
    taubin_iterations: int = Field(default=3, ge=0, le=8)
    protected_aabbs: list[Any] | None = None
    expected_scale_range: list[float] = Field(default_factory=lambda: [0.05, 6.0], min_length=2, max_length=2)
    output_glb_path: str = ""
    export_normals: bool = False
    component_label: str = "component"


class ExportAssemblyGlbParams(BaseModel):
    path: str = Field(min_length=1)
    collection_name: str = "Forge3D_Assembly"
    export_normals: bool = False


class AnalyzeComponentInterfaceParams(BaseModel):
    object_name: str = ""
    interface_plane_origin: list[float] | None = Field(default=None, min_length=3, max_length=3)
    interface_plane_normal: list[float] | None = Field(default=None, min_length=3, max_length=3)
    num_z_bins: int = Field(default=20, ge=8, le=40)
    max_components: int = Field(default=40, ge=1, le=200)


class RenderOrthoRefsParams(BaseModel):
    output_dir: str = Field(min_length=1)
    resolution: int = Field(default=1024, ge=256, le=2048)


class RenderInspectionSuiteParams(BaseModel):
    output_dir: str = Field(min_length=1)
    views: list[str] | None = None
    passes: list[str] | None = None
    resolution: int = Field(default=512, ge=512, le=2048)
    camera_type: str = Field(default="ORTHO", pattern="^(ORTHO|PERSP)$")
    transparent_bg: bool = True
    object_names: list[str] | None = None
    fixed_normalization: dict[str, Any] | None = None


class RenderRegionCloseupParams(BaseModel):
    output_dir: str = Field(min_length=1)
    bbox_min: list[float] = Field(min_length=3, max_length=3)
    bbox_max: list[float] = Field(min_length=3, max_length=3)
    views: list[str] | None = None
    passes: list[str] | None = None
    resolution: int = Field(default=1024, ge=512, le=2048)
    margin: float = Field(default=1.35, gt=1.0, le=4.0)
    camera_type: str = Field(default="ORTHO", pattern="^(ORTHO|PERSP)$")
    transparent_bg: bool = True
    object_names: list[str] | None = None


class ExportMeshParams(BaseModel):
    path: str = Field(min_length=1)
    apply_modifiers: bool = True
    export_normals: bool = True


class RestoreCheckpointParams(BaseModel):
    path: str = Field(min_length=1)
    preview_glb_path: str = ""


class SaveCheckpointParams(BaseModel):
    path: str = Field(min_length=1)
    preview_glb_path: str = ""


class PotionStepParams(BaseModel):
    step: int = Field(ge=1, le=8)
    preview_glb_path: str = ""
    reset_if_step_1: bool = True


class CreatePrimitiveParams(BaseModel):
    kind: str = Field(pattern="^(cube|uv_sphere|cylinder|cone|torus|icosphere)$")
    name: str = "ForgePrimitive"
    size: float = Field(default=1.0, gt=0.01, le=100.0)
    location: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)


class BevelParams(BaseModel):
    object_name: str = ""
    width: float = Field(default=0.02, gt=0.0, le=10.0)
    segments: int = Field(default=2, ge=1, le=8)


class SubdivideParams(BaseModel):
    object_name: str = ""
    levels: int = Field(default=1, ge=1, le=3)


class DecimateParams(BaseModel):
    object_name: str = ""
    ratio: float = Field(default=0.5, gt=0.05, le=1.0)


class SmoothParams(BaseModel):
    object_name: str = ""


class RecalculateNormalsParams(BaseModel):
    object_name: str = ""
    skip_open_thin_shells: bool = True


class CleanDegenerateParams(BaseModel):
    object_name: str = ""
    area_eps: float = Field(default=1e-10, gt=0.0, le=1e-3)
    edge_eps: float = Field(default=1e-7, gt=0.0, le=1e-2)
    max_face_drop_ratio: float = Field(default=0.01, gt=0.0, le=0.2)
    target_face_indices: list[int] | None = None


class RemoveDoublesSafeParams(BaseModel):
    object_name: str = ""
    distance: float = Field(default=0.0, ge=0.0, le=0.1)
    preserve_uv_seams: bool = True
    preserve_sharp_edges: bool = True
    preserve_material_boundaries: bool = True
    preserve_separate_closed_components: bool = True


class FillSmallHolesParams(BaseModel):
    object_name: str = ""
    max_sides: int = Field(default=16, ge=3, le=64)
    max_hole_area_ratio: float = Field(default=0.02, gt=0.0, le=0.2)
    require_predominantly_closed: bool = True
    max_boundary_edge_ratio: float = Field(default=0.15, gt=0.0, le=0.5)
    max_loops_to_fill: int = Field(default=8, ge=1, le=50)
    protected_bounds_blender: list[list[list[float]]] | None = None


class RemoveSmallFloatersGuardedParams(BaseModel):
    object_name: str = ""
    max_face_ratio: float = Field(default=0.005, gt=0.0, le=0.05)
    max_span_ratio: float = Field(default=0.08, gt=0.0, le=0.25)
    max_area_ratio: float = Field(default=0.005, gt=0.0, le=0.05)
    preserve_symmetric_pairs: bool = True
    protected_bounds_blender: list[list[list[float]]] | None = None
    allowed_component_bboxes_blender: list[list[list[float]]] | None = None


class BooleanCarveRegionParams(BaseModel):
    object_name: str = ""
    cutter_kind: str = Field(default="contour_prism", pattern="^(contour_prism|box|cylinder)$")
    polygon_3d_blender: list[list[float]] | None = None
    extrude_vector_blender: list[float] | None = None
    center_blender: list[float] | None = None
    extents_blender: list[float] | None = None
    axis_blender: list[float] | None = None
    solver: str = Field(default="EXACT", pattern="^(EXACT|FLOAT|MANIFOLD)$")
    protected_bounds_blender: list[list[list[float]]] | None = None
    clean_local_degenerates: bool = True


class CleanBooleanResidualFragmentsParams(BaseModel):
    object_name: str = ""
    allowed_fragment_bboxes_blender: list[list[list[float]]] | None = None
    protected_bounds_blender: list[list[list[float]]] | None = None
    max_fragment_area_ratio: float = Field(default=0.08, gt=0.0, le=0.25)


class BuildDeformationMaskParams(BaseModel):
    object_name: str = ""
    mask_spec: dict[str, Any] = Field(default_factory=dict)


class DeformLocalizedRegionParams(BaseModel):
    object_name: str = ""
    mode: str = Field(
        default="contour_pull",
        pattern="^(normal_push_pull|directional_displace|proportional_adjust|contour_pull|surface_project|tube_slice_correct)$",
    )
    mask_spec: dict[str, Any] = Field(default_factory=dict)
    displacement_scale_norm: float = Field(default=0.03, ge=-0.5, le=1.5)
    max_displacement_norm: float = Field(default=0.12, gt=0.0, le=0.5)
    direction_blender: list[float] | None = Field(default=None, min_length=3, max_length=3)
    control_points_blender: list[dict[str, Any]] | None = None
    slice_targets: list[dict[str, Any]] | None = None
    adaptive_subdivide: bool = False
    transition_smoothing_passes: int = Field(default=1, ge=0, le=6)
    smoothing_factor: float = Field(default=0.25, ge=0.0, le=0.5)
    enforce_internal_safety: bool = True


class RelaxAndSmoothRegionParams(BaseModel):
    object_name: str = ""
    mask_spec: dict[str, Any] = Field(default_factory=dict)
    passes: int = Field(default=2, ge=1, le=8)
    smoothing_factor: float = Field(default=0.25, ge=0.05, le=0.45)


class BlendSeamAndCleanupResidualParams(BaseModel):
    object_name: str = ""
    mode: str = Field(
        default="remove_embedded_carved_stub",
        pattern="^(remove_embedded_carved_stub|project_and_blend_seam)$",
    )
    allowed_stub_bboxes_blender: list[list[list[float]]] | None = None
    protected_bounds_blender: list[list[list[float]]] | None = None
    mask_spec: dict[str, Any] | None = None
    max_stub_area_ratio: float = Field(default=0.12, gt=0.0, le=0.35)
    blend_strength: float = Field(default=0.65, ge=0.0, le=1.0)
    smoothing_passes: int = Field(default=2, ge=0, le=6)


class AssignMaterialParams(BaseModel):
    object_name: str = ""
    material_name: str = "ForgeMaterial"
    base_color: list[float] = Field(default_factory=lambda: [0.7, 0.7, 0.72, 1.0], min_length=4, max_length=4)
    metallic: float = Field(default=0.0, ge=0.0, le=1.0)
    roughness: float = Field(default=0.45, ge=0.0, le=1.0)
    transmission: float = Field(default=0.0, ge=0.0, le=1.0)
    ior: float = Field(default=1.45, ge=1.0, le=3.0)


class SculptPlaceholderParams(BaseModel):
    object_name: str = ""
    radius: float = Field(default=0.1, gt=0.0)
    strength: float = Field(default=0.5, ge=0.0, le=1.0)


class RenderPlaceholderParams(BaseModel):
    output_dir: str = ""
    resolution: int = Field(default=512, ge=128, le=4096)


class ModularReconstructParams(BaseModel):
    source_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    output_blend_path: str = ""
    asset_name: str = "Asset"
    candidates: list[dict[str, Any]] | None = None
    triangle_budgets: dict[str, int] | None = None
    texture_library_dir: str = ""
    reconstruction_profile: Literal["fidelity_hybrid", "draft_primitive"] = "fidelity_hybrid"
    harmonized_textures_dir: str = ""
    gem_variant: str = "emerald"


class BuildReusedWheelSecondaryParams(BaseModel):
    wheel_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    output_blend_path: str = ""
    asset_name: str = "Secondary_Rack_Cart"
    wheel_scale: float = Field(default=0.85, gt=0.1, le=5.0)
    texture_library_dir: str = ""


class ExportExplodedOrPosedPreviewParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    explode_factor: float = Field(default=0.0, ge=0.0, le=2.0)
    articulation_value: float = Field(default=0.0, ge=-2.0, le=2.0)


class ToolDefinition(BaseModel):
    name: str
    category: ToolCategory
    description: str
    preconditions: str = "Connected Blender bridge"
    implemented_in_phase1: bool = True
    requires_gui: bool = False
    phase_target: str = "Phase 1"
    params_model: type[BaseModel] = EmptyParams

    model_config = {"arbitrary_types_allowed": True}


class ToolRegistry:
    """Strict allowlist registry validating tool calls before sending them to Blender."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self, category: ToolCategory | None = None, only_active: bool = False) -> list[ToolDefinition]:
        items = list(self._tools.values())
        if category is not None:
            items = [t for t in items if t.category == category]
        if only_active:
            items = [t for t in items if t.implemented_in_phase1]
        return sorted(items, key=lambda t: (t.category.value, not t.implemented_in_phase1, t.name))

    def validate_call(self, tool_name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(f"Tool '{tool_name}' is not registered in the Forge3D allowlist.")
        if not tool.implemented_in_phase1:
            raise NotImplementedError(
                f"Tool '{tool_name}' is planned for {tool.phase_target} and not yet enabled."
            )
        try:
            validated = tool.params_model.model_validate(params or {})
        except ValidationError as exc:
            raise ValueError(f"Invalid parameters for tool '{tool_name}': {exc}") from exc
        return validated.model_dump()


class GenerateDecimatedProxyParams(BaseModel):
    source_glb_path: str
    output_glb_path: str
    target_triangles: int = Field(default=70000, ge=100, le=2000000)
    per_object_targets: dict[str, int] | None = None
    min_object_triangles: int = Field(default=250, ge=20, le=500000)
    feature_protection_zones: list[dict[str, Any]] | None = None
    socket_positions_blender: list[list[float]] | None = None
    vg_factor: float = Field(default=0.25, ge=0.0, le=5.0)
    curvature_weight: float = Field(default=0.25, ge=0.0, le=0.9)
    sharp_edge_weight: float = Field(default=0.45, ge=0.0, le=0.9)
    boundary_weight: float = Field(default=0.75, ge=0.0, le=0.95)
    dist_diag_glb_path: str = ""
    heat_max_dist_ratio: float = Field(default=0.006, gt=0.0001, le=0.25)
    merge_source_vertices: bool = True


class UnwrapProxySmartUvParams(BaseModel):
    proxy_glb_path: str
    output_glb_path: str
    resolution: int = Field(default=2048, ge=256, le=8192)
    padding_px: int = Field(default=8, ge=1, le=64)
    angle_limit_deg: float = Field(default=66.0, ge=15.0, le=89.0)
    feature_priority_zones: list[dict[str, Any]] | None = None
    priority_scale: float = Field(default=1.6, ge=1.0, le=4.0)


class BakeHighToLowMapsParams(BaseModel):
    high_glb_path: str
    low_uv_glb_path: str
    output_dir: str
    exported_baked_glb_path: str = ""
    resolution: int = Field(default=2048, ge=256, le=4096)
    padding_px: int = Field(default=8, ge=1, le=64)
    cage_extrusion_ratio: float = Field(default=0.012, gt=0.0001, le=0.25)
    max_ray_distance_ratio: float = Field(default=0.035, gt=0.0005, le=0.5)
    ao_distance_ratio: float = Field(default=0.14, gt=0.005, le=2.0)
    cavity_distance_ratio: float = Field(default=0.018, gt=0.001, le=0.5)
    ao_samples: int = Field(default=32, ge=4, le=256)
    prefer_gpu: bool = True
    retry_miss_threshold: float = Field(default=0.015, ge=0.0, le=0.5)
    component_id_prefix: str = ""
    adaptive_cage: bool = False


class RenderTextureProofViewsParams(BaseModel):
    glb_path: str
    output_dir: str
    mode: Literal[
        "clay",
        "wireframe",
        "uv_checker",
        "normal_only",
        "normal_ao",
        "surface_distance",
        "base_color_only",
        "pbr_shaded",
        "texture_overlay",
    ] = "clay"
    views: list[str] | None = None
    resolution: int = Field(default=768, ge=128, le=2048)
    normal_map_path: str = ""
    ao_map_path: str = ""
    base_color_map_path: str = ""
    orm_map_path: str = ""
    emission_map_path: str = ""
    overlay_map_path: str = ""
    lighting_env: Literal["neutral_calibrated", "neutral_studio", "warm_outdoor", "dramatic_rim"] = "neutral_studio"
    per_object_maps: dict[str, dict[str, Any]] | None = None
    closeup_regions: list[dict[str, Any]] | None = None
    articulation_overrides: dict[str, Any] | None = None
    fixed_bbox_min: list[float] | None = None
    fixed_bbox_max: list[float] | None = None
    file_prefix: str = ""
    transparent_bg: bool = False
    include_calibration_swatches: bool = False
    normal_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    ao_preview_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    use_normal_map: bool = True
    use_orm_map: bool = True
    specular_ior_level: float = Field(default=0.5, ge=0.0, le=1.0)


class ExportExrToRawF32Params(BaseModel):
    exr_path: str
    out_f32_path: str


class RenderProjectionViewsParams(BaseModel):
    glb_path: str
    output_dir: str
    views: list[str] | None = None
    resolution: int = Field(default=1024, ge=128, le=2048)
    clip_plane: dict[str, Any] | None = None
    object_filter: list[str] | None = None
    exclude_aabbs: list[dict[str, Any]] | None = None
    keep_primary_island_only: bool = False
    occluder_objects: list[str] | None = None
    padding_factor: float = Field(default=1.12, ge=1.0, le=2.0)
    include_pos_normal_maps: bool = False


class ExportTexturedPbrGlbParams(BaseModel):
    uv_proxy_glb_path: str
    output_glb_path: str
    per_object_textures: dict[str, dict[str, Any]]
    export_format: Literal["GLB", "GLTF_SEPARATE"] = "GLB"
    articulation_overrides: dict[str, Any] | None = None


class RepairSmallUnintendedBoundariesParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    intentional_opening_boxes_bl: list[Any] | None = None
    protected_aabbs_bl: list[Any] | None = None
    max_hole_span_ratio: float = Field(default=0.045, gt=0.001, le=0.5)
    max_loop_verts: int = Field(default=260, ge=3, le=4096)
    remove_micro_specks: bool = True
    micro_speck_face_ratio: float = Field(default=0.0005, ge=0.0, le=0.05)
    export_normals: bool = False


class ReconstructFacialAnatomyParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    plan_dict: dict[str, Any]
    eye_texture_paths: dict[str, str]
    output_blend_path: str = Field(min_length=1)
    output_rigged_glb_path: str = Field(min_length=1)
    base_skin_rgb: list[int] | None = None


class BakeV5TexturesOntoR3BSkinParams(BaseModel):
    blend_path: str = Field(min_length=1)
    v5_source_glb: str = Field(min_length=1)
    highres_repaired_glb: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    uv_skin_glb_path: str = ""
    resolution: int = Field(default=2048, ge=512, le=4096)
    padding_px: int = Field(default=8, ge=2, le=32)


class ApplyTransferredTexturesToBlendParams(BaseModel):
    blend_path: str = Field(min_length=1)
    skin_albedo_path: str = Field(min_length=1)
    skin_orm_path: str = Field(min_length=1)
    skin_normal_path: str = Field(min_length=1)
    output_blend_path: str = Field(min_length=1)
    output_textured_glb_path: str = Field(min_length=1)
    eyelid_rgb_override: list[int] | None = None


class RenderFacialAnatomyPosesParams(BaseModel):
    blend_path: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    shots: list[dict[str, Any]] = Field(min_length=1)
    resolution: int = Field(default=768, ge=256, le=2048)
    clay_mode_override_rgb: list[int] | None = None


class ReconstructExtremitiesParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    plan_dict: dict[str, Any]
    output_blend_path: str = Field(min_length=1)
    output_rigged_glb_path: str = Field(min_length=1)
    base_skin_rgb: list[int] | None = None


class RenderExtremityPosesParams(BaseModel):
    blend_path: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    shots: list[dict[str, Any]] = Field(min_length=1)
    resolution: int = Field(default=640, ge=256, le=2048)


class RepairOrganicSeamTransitionParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    plane_origin_bl: list[float] = Field(min_length=3, max_length=3)
    plane_normal_bl: list[float] = Field(min_length=3, max_length=3)
    collar_half_width_m: float = Field(default=0.085, gt=0.005, le=0.5)
    max_lateral_radius_m: float = Field(default=0.28, gt=0.02, le=1.5)
    smooth_iterations: int = Field(default=8, ge=1, le=30)
    inflate_factor: float = Field(default=0.35, ge=0.0, le=1.5)
    protected_aabbs_bl: list[Any] | None = None
    export_normals: bool = False


class OptimizeRegionalTopologyParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    target_triangles: int = Field(default=90000, ge=500, le=500000)
    protection_zones: list[dict[str, Any]] | None = None
    convert_flat_tris_to_quads: bool = True
    reproject_surface: bool = True
    export_normals: bool = True


class AttachExtremitiesToCharacterBlendParams(BaseModel):
    blend_path: str = Field(min_length=1)
    extremity_plan_dict: dict[str, Any]
    output_blend_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    skin_texture_paths: dict[str, str] | None = None


class ComponentFirstReconstructParams(BaseModel):
    archetype: str = "compact_static_prop"
    source_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    output_blend_path: str = ""
    asset_name: str = "Asset"
    candidates: list[dict[str, Any]] | None = None
    triangle_budgets: dict[str, int] | None = None
    texture_library_dir: str = ""
    detail_level: str = "detailed"
    empty_parent_glb_path: str = ""
    gem_variant: str = "emerald"


class ExtractSingleComponentGlbParams(BaseModel):
    assembly_path: str = Field(min_length=1)
    node_name_query: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    include_children: bool = True
    recenter_to_origin: bool = True


class MakeComponentUniqueParams(BaseModel):
    blend_path: str = Field(min_length=1)
    node_name_query: str = Field(min_length=1)
    output_blend_path: str = ""


class ReplaceComponentInAssemblyParams(BaseModel):
    assembly_blend_path: str = Field(min_length=1)
    target_node_query: str = Field(min_length=1)
    replacement_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    output_blend_path: str = ""
    replace_all_matching: bool = False
    match_target_scale: bool = True
    flip_x_for_right_side: bool = False


class RenderComponentStatePreviewParams(BaseModel):
    assembly_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    explode_factor: float = 0.0
    hide_tokens: list[str] | None = None
    move_offsets: dict[str, list[float]] | None = None
    rotate_euler_deg: dict[str, list[float]] | None = None


class ReconstructUniversalComponentAssemblyParams(BaseModel):
    source_glb_path: str = Field(min_length=1)
    output_glb_path: str = Field(min_length=1)
    output_blend_path: str = ""
    asset_name: str = "Asset"
    universal_components: list[dict[str, Any]] = Field(min_length=1)
    linked_motion_drivers: list[dict[str, Any]] | None = None
    texture_library_dir: str = ""
    detail_level: str = "detailed"
    reconstruction_mode: str = "fidelity_first_hybrid"
    empty_parent_glb_path: str = ""
    isolated_components_dir: str = ""


class GenerateMeshLodsParams(BaseModel):
    input_glb_path: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    asset_name: str = "Asset"
    lod_ratios: list[float] | None = None
    preserve_uv_seams: bool = True


def build_default_tool_registry() -> ToolRegistry:
    """Create the default Forge3D tool registry with Phase 1 active tools and future schemas."""
    reg = ToolRegistry()

    # --- Active Phase 1 Tools ---
    active_tools = [
        ToolDefinition(
            name="ping",
            category=ToolCategory.PROJECT,
            description="Health check returning Blender version, PID, mode, and scene name.",
            preconditions="Bridge listening",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="get_scene_info",
            category=ToolCategory.INSPECTION,
            description="List objects, materials, vertex/face totals, and active object.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="reset_scene",
            category=ToolCategory.PROJECT,
            description="Clear all mesh objects from the current Blender scene.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="import_model",
            category=ToolCategory.PROJECT,
            description="Import a GLB, glTF, OBJ, or STL mesh into Blender.",
            params_model=ImportModelParams,
        ),
        ToolDefinition(
            name="import_generated_asset",
            category=ToolCategory.PROJECT,
            description="Import an AI-generated mesh into a named collection without erasing user geometry.",
            params_model=ImportGeneratedAssetParams,
        ),
        ToolDefinition(
            name="create_asymmetric_test_asset",
            category=ToolCategory.GEOMETRY,
            description="Create the asymmetric procedural test totem for multiview orientation verification.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="render_orthographic_references",
            category=ToolCategory.INSPECTION,
            description="Render transparent RGBA orthographic front/back/left/right PNG reference images.",
            params_model=RenderOrthoRefsParams,
        ),
        ToolDefinition(
            name="render_inspection_suite",
            category=ToolCategory.INSPECTION,
            description="Render standardized 10-angle nondestructive inspection passes (clay, silhouette, depth, normal, AO, wireframe, original material).",
            phase_target="Phase 3",
            params_model=RenderInspectionSuiteParams,
        ),
        ToolDefinition(
            name="render_region_closeup",
            category=ToolCategory.INSPECTION,
            description="Render high-resolution close-up inspection passes framed tightly on a 3D bounding box.",
            phase_target="Phase 3",
            params_model=RenderRegionCloseupParams,
        ),
        ToolDefinition(
            name="export_glb",
            category=ToolCategory.PROJECT,
            description="Export the active Blender scene as binary glTF (.glb).",
            params_model=ExportMeshParams,
        ),
        ToolDefinition(
            name="export_blend",
            category=ToolCategory.PROJECT,
            description="Save a copy of the active Blender scene (.blend).",
            params_model=PathParam,
        ),
        ToolDefinition(
            name="export_obj",
            category=ToolCategory.PROJECT,
            description="Export mesh geometry as Wavefront OBJ (.obj).",
            params_model=ExportMeshParams,
        ),
        ToolDefinition(
            name="save_checkpoint",
            category=ToolCategory.PROJECT,
            description="Save a versioned .blend checkpoint and optional preview GLB.",
            params_model=SaveCheckpointParams,
        ),
        ToolDefinition(
            name="restore_checkpoint",
            category=ToolCategory.PROJECT,
            description="Restore a saved .blend checkpoint and optionally export preview GLB.",
            params_model=RestoreCheckpointParams,
        ),
        ToolDefinition(
            name="inspect_mesh",
            category=ToolCategory.INSPECTION,
            description="Inspect mesh statistics, non-manifold edges, disconnected components, degenerate faces, and bounds.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="potion_step",
            category=ToolCategory.GEOMETRY,
            description="Execute step N (1..8) of the progressive Medieval Potion Bottle bmesh pipeline.",
            params_model=PotionStepParams,
        ),
        ToolDefinition(
            name="create_primitive",
            category=ToolCategory.GEOMETRY,
            description="Create a named mesh primitive (cube, uv_sphere, cylinder, cone, torus, icosphere).",
            params_model=CreatePrimitiveParams,
        ),
        ToolDefinition(
            name="bevel_object",
            category=ToolCategory.GEOMETRY,
            description="Apply a bevel modifier to the target or active mesh object.",
            params_model=BevelParams,
        ),
        ToolDefinition(
            name="subdivide_object",
            category=ToolCategory.GEOMETRY,
            description="Apply a Subdivision Surface modifier (Catmull-Clark).",
            params_model=SubdivideParams,
        ),
        ToolDefinition(
            name="decimate_object",
            category=ToolCategory.GEOMETRY,
            description="Apply a Decimate (Collapse) modifier to reduce polygon count.",
            params_model=DecimateParams,
        ),
        ToolDefinition(
            name="smooth_normals",
            category=ToolCategory.GEOMETRY,
            description="Set smooth shading on mesh polygons.",
            params_model=SmoothParams,
        ),
        ToolDefinition(
            name="recalculate_normals",
            category=ToolCategory.GEOMETRY,
            description="Recalculate outward-facing normals via bmesh (skips intentional open thin shells by default).",
            phase_target="Phase 4A",
            params_model=RecalculateNormalsParams,
        ),
        ToolDefinition(
            name="clean_degenerate_geometry",
            category=ToolCategory.GEOMETRY,
            description="T0: Dissolve zero-length edges and remove degenerate faces per object with face-drop guard.",
            phase_target="Phase 4A",
            params_model=CleanDegenerateParams,
        ),
        ToolDefinition(
            name="remove_doubles_safe",
            category=ToolCategory.GEOMETRY,
            description="T0: Scale-relative vertex weld preserving UV seams, sharp edges, materials, and separate closed components.",
            phase_target="Phase 4A",
            params_model=RemoveDoublesSafeParams,
        ),
        ToolDefinition(
            name="fill_small_holes",
            category=ToolCategory.GEOMETRY,
            description="T1: Cap small unintended boundary holes on predominantly closed meshes while skipping open shells and protected openings.",
            phase_target="Phase 4A",
            params_model=FillSmallHolesParams,
        ),
        ToolDefinition(
            name="remove_small_floaters_guarded",
            category=ToolCategory.GEOMETRY,
            description="T1: Remove tiny stray floating specks while protecting primary body, symmetric pairs, and locked bounds.",
            phase_target="Phase 4A",
            params_model=RemoveSmallFloatersGuardedParams,
        ),
        ToolDefinition(
            name="boolean_carve_region",
            category=ToolCategory.GEOMETRY,
            description="T2: Carve a validated, bounded 3D cutter volume via Blender 5.2 BOOLEAN DIFFERENCE with protected-bounds rejection.",
            phase_target="Phase 4A",
            params_model=BooleanCarveRegionParams,
        ),
        ToolDefinition(
            name="clean_boolean_residual_fragments",
            category=ToolCategory.GEOMETRY,
            description="T2: Remove ONLY explicitly authorized detached post-boolean residual fragments disjoint from protected bounds.",
            phase_target="Phase 4A.1",
            params_model=CleanBooleanResidualFragmentsParams,
        ),
        ToolDefinition(
            name="build_deformation_mask",
            category=ToolCategory.GEOMETRY,
            description="T0: Build or rebuild persistent geodesic Forge3D_Target_* and Forge3D_Lock_* Blender vertex groups.",
            phase_target="Phase 4B",
            params_model=BuildDeformationMaskParams,
        ),
        ToolDefinition(
            name="deform_localized_region",
            category=ToolCategory.GEOMETRY,
            description="T2: Localized deformation weighted by geodesic vertex-group masks with sharp/UV/material/component guards (supports tube_slice_correct & guarded adaptive_subdivide).",
            phase_target="Phase 4B/4C",
            params_model=DeformLocalizedRegionParams,
        ),
        ToolDefinition(
            name="relax_and_smooth_region",
            category=ToolCategory.GEOMETRY,
            description="T1: Masked tangential Taubin surface relaxation strictly on w > 0 preserving flat mechanical creases, UV seams, and locked vertices.",
            phase_target="Phase 4C",
            params_model=RelaxAndSmoothRegionParams,
        ),
        ToolDefinition(
            name="blend_seam_and_cleanup_residual",
            category=ToolCategory.GEOMETRY,
            description="T2: Safely remove embedded carved boolean stubs (protected-coverage checked) or project/blend a connected seam bump.",
            phase_target="Phase 4B",
            params_model=BlendSeamAndCleanupResidualParams,
        ),
        ToolDefinition(
            name="assign_pbr_material",
            category=ToolCategory.MATERIALS,
            description="Create/update and assign a Principled BSDF material.",
            params_model=AssignMaterialParams,
        ),
        ToolDefinition(
            name="get_collection_fingerprint",
            category=ToolCategory.PROJECT,
            description="Compute a fast O(V) content fingerprint for a Blender collection (manual-edit detection).",
            phase_target="Phase 4D",
            params_model=GetCollectionFingerprintParams,
        ),
        ToolDefinition(
            name="sync_refined_collection",
            category=ToolCategory.PROJECT,
            description="Non-destructively sync accepted refined mesh into Forge3D_Refined without touching Forge3D_Generated or user objects.",
            phase_target="Phase 4D",
            params_model=SyncRefinedCollectionParams,
        ),
        ToolDefinition(
            name="export_collection_glb",
            category=ToolCategory.PROJECT,
            description="Export only meshes inside the specified Blender collection (e.g., Forge3D_Refined) to GLB.",
            phase_target="Phase 4D",
            params_model=ExportCollectionGlbParams,
        ),
        ToolDefinition(
            name="preview_region_selection",
            category=ToolCategory.INSPECTION,
            description="Non-destructively preview a region selection (plane, OBB, geodesic, component) and optionally export a color-coded preview GLB.",
            phase_target="Phase 4.5A",
            params_model=PreviewRegionSelectionParams,
        ),
        ToolDefinition(
            name="extract_component_region",
            category=ToolCategory.GEOMETRY,
            description="Non-destructively split a working mesh into extracted component and trimmed base GLBs while preserving normal contract.",
            phase_target="Phase 4.5A",
            params_model=ExtractComponentRegionParams,
        ),
        ToolDefinition(
            name="analyze_component_interface",
            category=ToolCategory.INSPECTION,
            description="Analyze a component mesh Z-profile (pedestal vs neck), connected islands, and exact boundary loop edge density.",
            phase_target="Phase 4.5A",
            params_model=AnalyzeComponentInterfaceParams,
        ),
        ToolDefinition(
            name="prepare_component_candidate",
            category=ToolCategory.GEOMETRY,
            description="Prepare a component candidate (pedestal clip, band trim, conservative micro-speck cleanup, degenerate dissolve).",
            phase_target="Phase 4.5B",
            params_model=PrepareComponentCandidateParams,
        ),
        ToolDefinition(
            name="fit_component_to_socket",
            category=ToolCategory.GEOMETRY,
            description="Fit a component candidate to a host socket with common-coord boundary metrics and BVHTree clearance diagnostics.",
            phase_target="Phase 4.5B",
            params_model=FitComponentToSocketParams,
        ),
        ToolDefinition(
            name="assemble_rigid_sockets",
            category=ToolCategory.PROJECT,
            description="Build non-destructive Mode 1 rigid socket hierarchy inside Forge3D_Assembly with pivot articulation & clearance checks.",
            phase_target="Phase 4.5B",
            params_model=AssembleRigidSocketsParams,
        ),
        ToolDefinition(
            name="integrate_component_seam",
            category=ToolCategory.GEOMETRY,
            description="Mode 2 localized collar-band seam integration (zero global remesh) with 13 mandatory safety checks.",
            phase_target="Phase 4.5B",
            params_model=IntegrateComponentSeamParams,
        ),
        ToolDefinition(
            name="export_assembly_glb",
            category=ToolCategory.PROJECT,
            description="Export only Forge3D_Assembly collection preserving hierarchy, Socket_* empties, and extras metadata.",
            phase_target="Phase 4.5B",
            params_model=ExportAssemblyGlbParams,
        ),
        ToolDefinition(
            name="shutdown",
            category=ToolCategory.PROJECT,
            description="Gracefully shut down the Forge3D-owned Blender bridge process.",
            params_model=EmptyParams,
        ),
        ToolDefinition(
            name="generate_decimated_proxy",
            category=ToolCategory.MATERIALS,
            description="Generate a non-destructive feature-weighted decimated baking proxy preserving rigid hierarchy & sockets.",
            phase_target="Phase 5A.1",
            params_model=GenerateDecimatedProxyParams,
        ),
        ToolDefinition(
            name="unwrap_proxy_smart_uv",
            category=ToolCategory.MATERIALS,
            description="Blender 5.2 Smart UV + Pack fallback unwrap for optimized proxy meshes.",
            phase_target="Phase 5A.1",
            params_model=UnwrapProxySmartUvParams,
        ),
        ToolDefinition(
            name="bake_high_to_low_maps",
            category=ToolCategory.MATERIALS,
            description="Bake isolated high-to-low Cycles maps (Normal, AO, Curvature, Cavity, Component ID, Pos/Nrm EXR).",
            phase_target="Phase 5A.1",
            params_model=BakeHighToLowMapsParams,
        ),
        ToolDefinition(
            name="render_texture_proof_views",
            category=ToolCategory.INSPECTION,
            description="Render frozen-camera studio proof views (clay, wireframe, UV checker, normal, normal+AO, distance, base color, PBR shaded, texture overlay).",
            phase_target="Phase 5A.2",
            params_model=RenderTextureProofViewsParams,
        ),
        ToolDefinition(
            name="export_exr_to_raw_f32",
            category=ToolCategory.MATERIALS,
            description="Convert a Blender-readable float32 EXR buffer to raw IEEE-754 float32 RGBA bytes for offline projection.",
            phase_target="Phase 5A.2",
            params_model=ExportExrToRawF32Params,
        ),
        ToolDefinition(
            name="render_projection_views",
            category=ToolCategory.INSPECTION,
            description="Render exact float32 orthographic View-Z depth (.f32), silhouettes, and cameras.json for multi-view reference projection.",
            phase_target="Phase 5A.2",
            params_model=RenderProjectionViewsParams,
        ),
        ToolDefinition(
            name="export_textured_pbr_glb",
            category=ToolCategory.MATERIALS,
            description="Export glTF 2.0 PBR GLB/glTF with shared packed ORM (R=AO, G=Roughness, B=Metallic), normals, tangents, and sockets.",
            phase_target="Phase 5A.2",
            params_model=ExportTexturedPbrGlbParams,
        ),
        ToolDefinition(
            name="repair_small_unintended_boundaries",
            category=ToolCategory.GEOMETRY,
            description="Conservatively cap small accidental boundary holes while preserving intentional openings and protected regions.",
            phase_target="R3-B",
            params_model=RepairSmallUnintendedBoundariesParams,
        ),
        ToolDefinition(
            name="reconstruct_facial_anatomy",
            category=ToolCategory.GEOMETRY,
            description="Construct orbital cavities, movable eyeballs, thick concentric eyelids, curved mouth/oral cavity, inferred internal anatomy, FacialRig armature, and animation clips.",
            phase_target="R3-B",
            params_model=ReconstructFacialAnatomyParams,
        ),
        ToolDefinition(
            name="bake_v5_textures_onto_r3b_skin",
            category=ToolCategory.MATERIALS,
            description="Transfer V5 albedo/ORM and bake fresh R2 tangent normals onto R3-B reconstructed base skin UV atlas.",
            phase_target="R3-B",
            params_model=BakeV5TexturesOntoR3BSkinParams,
        ),
        ToolDefinition(
            name="apply_transferred_textures_to_blend",
            category=ToolCategory.MATERIALS,
            description="Bind transferred PBR skin textures (post painted-eye erasure) onto editable R3-B blend and re-export rigged GLB.",
            phase_target="R3-B",
            params_model=ApplyTransferredTexturesToBlendParams,
        ),
        ToolDefinition(
            name="render_facial_anatomy_poses",
            category=ToolCategory.INSPECTION,
            description="Render consistent multi-angle neutral-clay, material-preview, and wireframe facial anatomy poses.",
            phase_target="R3-B",
            params_model=RenderFacialAnatomyPosesParams,
        ),
        ToolDefinition(
            name="reconstruct_extremities",
            category=ToolCategory.GEOMETRY,
            description="Trim fused stumps and construct separated articulated hands/feet/digits/claws with ExtremityRig and animations.",
            phase_target="R3-C",
            params_model=ReconstructExtremitiesParams,
        ),
        ToolDefinition(
            name="render_extremity_poses",
            category=ToolCategory.INSPECTION,
            description="Render consistent multi-angle clay/material/wireframe poses of reconstructed extremities.",
            phase_target="R3-C",
            params_model=RenderExtremityPosesParams,
        ),
        ToolDefinition(
            name="repair_organic_seam_transition",
            category=ToolCategory.GEOMETRY,
            description="Repair concave neck-to-torso or limb merge indentations via protected Taubin collar smoothing and volume lift.",
            phase_target="R3-D",
            params_model=RepairOrganicSeamTransitionParams,
        ),
        ToolDefinition(
            name="optimize_regional_topology",
            category=ToolCategory.GEOMETRY,
            description="Optimize high-res working master into a balanced regional-budget proxy with flat-angle quad conversion and surface reprojection.",
            phase_target="R3-D",
            params_model=OptimizeRegionalTopologyParams,
        ),
        ToolDefinition(
            name="attach_extremities_to_character_blend",
            category=ToolCategory.GEOMETRY,
            description="Attach R3-C extremities onto a facial-rigged character blend, unifying FacialRig and ExtremityRig into one CharacterRig GLB.",
            phase_target="R3-E",
            params_model=AttachExtremitiesToCharacterBlendParams,
        ),
        ToolDefinition(
            name="reconstruct_wheeled_assembly",
            category=ToolCategory.GEOMETRY,
            description="Reconstruct wheeled vehicle into independent cargo body, frame, axle, handles, and instanced open-spoked wheels with Socket_* empties.",
            phase_target="Modular",
            params_model=ModularReconstructParams,
        ),
        ToolDefinition(
            name="reconstruct_workbench_assembly",
            category=ToolCategory.GEOMETRY,
            description="Reconstruct multi-deck workbench with hollow drawer bays, sliding drawers, glass+liquid potion bottles, mortar, spellbook, candleholder & scroll.",
            phase_target="Modular",
            params_model=ModularReconstructParams,
        ),
        ToolDefinition(
            name="reconstruct_weapon_assembly",
            category=ToolCategory.GEOMETRY,
            description="Reconstruct elongated weapon into independent straight blade, symmetric crossguard, faceted gemstone, wrapped grip, pommel & equipment socket.",
            phase_target="Modular",
            params_model=ModularReconstructParams,
        ),
        ToolDefinition(
            name="reconstruct_stacked_prop_assembly",
            category=ToolCategory.GEOMETRY,
            description="Non-destructively split a stacked prop along its detected vertical waist with capped interfaces and Socket_* mount.",
            phase_target="Modular",
            params_model=ModularReconstructParams,
        ),
        ToolDefinition(
            name="build_reused_wheel_secondary_assembly",
            category=ToolCategory.PROJECT,
            description="Build a secondary 2-wheel hand-truck reusing a saved ComponentLibrary wheel GLB (zero AI inference).",
            phase_target="Modular",
            params_model=BuildReusedWheelSecondaryParams,
        ),
        ToolDefinition(
            name="export_exploded_or_posed_preview",
            category=ToolCategory.INSPECTION,
            description="Export an exploded or articulated preview GLB from any modular multi-node GLB.",
            phase_target="Modular",
            params_model=ExportExplodedOrPosedPreviewParams,
        ),
        ToolDefinition(
            name="reconstruct_component_first_assembly",
            category=ToolCategory.GEOMETRY,
            description="Autonomous Component-First hierarchical assembly builder with clean empty parent checkpoints and linked instanced subcomponents.",
            phase_target="ComponentFirst",
            params_model=ComponentFirstReconstructParams,
        ),
        ToolDefinition(
            name="extract_single_component_glb",
            category=ToolCategory.PROJECT,
            description="Export any single component or sub-assembly node (e.g. Spoke_01, Tire_Rivet_01, Wheel_Left) as a standalone GLB.",
            phase_target="ComponentFirst",
            params_model=ExtractSingleComponentGlbParams,
        ),
        ToolDefinition(
            name="make_component_unique_in_assembly",
            category=ToolCategory.PROJECT,
            description="Clone a shared mesh datablock on a single component instance so it can be edited independently.",
            phase_target="ComponentFirst",
            params_model=MakeComponentUniqueParams,
        ),
        ToolDefinition(
            name="replace_component_in_assembly",
            category=ToolCategory.GEOMETRY,
            description="Replace one component node or all matching instances with a library GLB while preserving sockets and unrelated components.",
            phase_target="ComponentFirst",
            params_model=ReplaceComponentInAssemblyParams,
        ),
        ToolDefinition(
            name="render_component_state_preview",
            category=ToolCategory.INSPECTION,
            description="Export an exploded, hidden, moved, or rotated state preview GLB directly from an assembly.",
            phase_target="ComponentFirst",
            params_model=RenderComponentStatePreviewParams,
        ),
        ToolDefinition(
            name="reconstruct_universal_component_assembly",
            category=ToolCategory.GEOMETRY,
            description="Build a generalized hierarchical modular asset strictly from capability-family specs and linked joint drivers.",
            phase_target="D13",
            params_model=ReconstructUniversalComponentAssemblyParams,
        ),
        ToolDefinition(
            name="generate_mesh_lods",
            category=ToolCategory.GEOMETRY,
            description="Generate UV/seam/material-preserving LOD0, LOD1, LOD2 GLB files directly from a completed asset.",
            phase_target="D13",
            params_model=GenerateMeshLodsParams,
        ),
    ]
    for t in active_tools:
        reg.register(t)

    # --- Planned Future Tool Schemas (Phase 3-5) ---
    planned = [
        ("sculpt_draw", ToolCategory.SCULPTING, "Interactive Draw sculpt brush (GUI context required).", True, "Phase 4", SculptPlaceholderParams),
        ("sculpt_grab", ToolCategory.SCULPTING, "Localized vertex grab deformation.", False, "Phase 4", SculptPlaceholderParams),
        ("voxel_remesh", ToolCategory.SCULPTING, "Uniform voxel remeshing for organic assets.", False, "Phase 4", EmptyParams),
        ("render_multi_angle", ToolCategory.INSPECTION, "Render standardized multi-angle orthographic/3-quarter views.", False, "Phase 3", RenderPlaceholderParams),
        ("capture_depth_normal", ToolCategory.INSPECTION, "Capture depth and normal maps for reference comparison.", False, "Phase 3", RenderPlaceholderParams),
        ("compare_silhouettes", ToolCategory.INSPECTION, "Measure silhouette IoU overlap against reference views.", False, "Phase 3", EmptyParams),
        ("uv_unwrap_smart", ToolCategory.MATERIALS, "Automated UV unwrapping and island packing.", False, "Phase 5", EmptyParams),
        ("bake_pbr_textures", ToolCategory.MATERIALS, "Bake normal, AO, roughness, and metallic texture maps.", False, "Phase 5", EmptyParams),
        ("boolean_operation", ToolCategory.GEOMETRY, "Union/Difference/Intersect boolean modifier.", False, "Phase 4", EmptyParams),
        ("mirror_modifier", ToolCategory.GEOMETRY, "Apply symmetry mirror modifier.", False, "Phase 4", EmptyParams),
        ("separate_components", ToolCategory.GEOMETRY, "Separate disconnected mesh islands into objects.", False, "Phase 4", EmptyParams),
        ("join_components", ToolCategory.GEOMETRY, "Join selected mesh objects into one asset.", False, "Phase 4", EmptyParams),
        ("remove_doubles", ToolCategory.GEOMETRY, "Merge vertices by distance.", False, "Phase 4", EmptyParams),
    ]
    for name, cat, desc, req_gui, phase, pmodel in planned:
        reg.register(
            ToolDefinition(
                name=name,
                category=cat,
                description=desc,
                implemented_in_phase1=False,
                requires_gui=req_gui,
                phase_target=phase,
                params_model=pmodel,
            )
        )

    return reg
