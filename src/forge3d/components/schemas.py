"""Universal asset-agnostic Pydantic v2 schemas for Milestone 4.5A components and assemblies.

Zero character-specific fields appear in the universal core: semantic meaning (e.g. 'head',
'front_lock', 'door_leaf', 'blade', 'wheel_fl', 'branch_a') lives solely in freeform
`role_tag` and `compatibility_tags`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from forge3d.core.models import AssetCategory, new_id, utc_now_iso
from forge3d.inspection.schemas import ReferenceProvenance

SelectionMode = Literal[
    "oriented_plane",
    "oriented_box",
    "geodesic_seed_radius",
    "connected_component",
]
AssemblyMode = Literal["root", "rigid_socket", "seam_merge"]
AttachmentMode = Literal["rigid_socket", "seam_merge"]
ComponentSourceType = Literal["extracted", "generated_regional", "imported", "procedural"]
CandidateSourceType = Literal["generated_regional", "imported_external", "extracted_original"]
ComponentStatus = Literal["draft", "cleaned", "fitted", "integrated", "textured", "archived"]
FloatingAction = Literal["keep_primary", "inspect_detail", "candidate_micro_speck"]
SafetyOverallStatus = Literal["passed", "passed_with_warnings", "failed", "unverified"]
RegionStrategyKind = Literal[
    "universal_generic",
    "organic_anatomy",
    "hard_surface_mechanical",
    "architectural",
    "clothing_accessory",
    "vegetation",
    "weapon_prop",
]
RegionMetadataProvenance = Literal[
    "automatic_geometry",
    "project_metadata",
    "user_configured",
    "future_ai_segmentation",
]
GenerationMode = Literal["standard", "draft_modular", "hybrid", "modular", "autonomous_component_first"]
UniversalReconstructionMode = Literal["fidelity_first_hybrid", "procedural_precision"]
ConstructionDetailLevel = Literal["basic", "functional", "detailed", "maximum"]
QualityPriority = Literal["visual_fidelity", "balanced", "strict_budget"]
ComponentStrategyKind = Literal[
    "independent_ai",
    "procedural_precision",
    "parametric_component",
    "reference_reconstruct",
    "symmetry_replication",
    "instanced_repetition",
    "library_reuse",
    "selective_extraction",
    "hybrid_ai_procedural",
    "user_replacement",
]
ReconstructionStrategy = Literal[
    "preserve",
    "extract_and_repair",
    "independent_ai",
    "procedural_precision",
    "hybrid_reconstruct",
    "library_reuse",
]
ComponentGenerationMethod = Literal[
    "ai_full_mesh",
    "ai_regional_4view",
    "procedural_parametric",
    "geometric_fit",
    "mesh_extraction",
    "template_reconstruct",
    "symmetric_instance",
    "library_reuse",
]
IdentificationProvenance = Literal[
    "automatic_detected",
    "inferred",
    "user_defined",
    "project_metadata",
    "procedural_generated",
    "library_reused",
    "developer_eval_override",
]
RelationshipKind = Literal[
    "parent_child",
    "static_attachment",
    "rigid_socket",
    "rotational_axle",
    "hinge",
    "linear_slide",
    "removable",
    "equipment_attachment",
    "repeated_instance",
    "symmetrical_counterpart",
    "surface_supported",
    "detachable",
]


CapabilityFamily = Literal[
    "hollow_container",
    "cylindrical_assembly",
    "timber_framework",
    "planar_structure",
    "pitched_roof_or_canopy",
    "rotating_shaft_assembly",
    "pivoting_crank_or_handle",
    "suspended_container",
    "flexible_connector",
    "radial_assembly",
    "hinged_assembly",
    "sliding_assembly",
    "fasteners",
    "surface_mounted_object",
    "extract_and_repair",
]
JointKind = Literal[
    "fixed",
    "hinge",
    "rotating_shaft",
    "sliding",
    "pivoting_handle",
    "wheel",
    "suspended",
    "linked_motion",
    "flexible_connector",
]


class LinkedMotionDriver(BaseModel):
    """Kinematic coupling between a driver joint and a driven component (D13/D14)."""

    driver_component_key: str
    driven_component_key: str
    driver_motion: Literal["rotate_deg", "slide_m"] = "rotate_deg"
    driven_motion: Literal["translate_z", "translate_axis", "rotate_deg", "scale_length_z"] = "translate_z"
    ratio: float = 0.0
    axis_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0], min_length=3, max_length=3)
    anchor_top_blender: list[float] | None = None
    notes: str = ""


class JointConstraintSpec(BaseModel):
    """Reusable D13/D14 mechanical joint & articulation constraint schema."""

    joint_kind: JointKind = "fixed"
    pivot_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    axis_blender: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0], min_length=3, max_length=3)
    min_limit: float = 0.0
    max_limit: float = 0.0
    continuous_rotation: bool = False
    clearance_m: float = Field(default=0.008, ge=0.0)
    socket_name: str = ""
    parent_key: str = ""
    linked_drivers: list[LinkedMotionDriver] = Field(default_factory=list)


class FunctionalOpeningSpec(BaseModel):
    """Observed or inferred opening/hollow cavity that repair must NEVER seal."""

    name: str
    bounds_norm: list[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], min_length=6, max_length=6)
    orientation: str = "+Z"
    is_hollow_interior: bool = True
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    observed: bool = True


class UniversalComponentSpec(BaseModel):
    """Validated universal construction plan entry dispatched by capability_family."""

    key: str
    name: str
    role_tag: str
    parent_key: str = ""
    capability_family: CapabilityFamily = "extract_and_repair"
    strategy: ComponentStrategyKind = "selective_extraction"
    spatial_zone_norm: list[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], min_length=6, max_length=6)
    bounds_min_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    bounds_max_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    material_kind: str = "wood"
    hollow_interior: bool = False
    repeated: bool = False
    count: int = Field(default=1, ge=1)
    symmetric: bool = False
    observed_status: Literal["observed", "inferred"] = "observed"
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    geometric_support_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    measured_params: dict[str, Any] = Field(default_factory=dict)
    joint: JointConstraintSpec = Field(default_factory=JointConstraintSpec)
    subcomponents: list[str] = Field(default_factory=list)


class ArticulationSpec(BaseModel):
    """Engine-agnostic articulation and detachment metadata (exported alongside GLB)."""

    articulation_type: Literal[
        "none",
        "rotational_axle",
        "hinge",
        "linear_slide",
        "removable",
        "equipment_grip",
    ] = "none"
    joint_kind: str = ""
    axis_blender: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0], min_length=3, max_length=3)
    pivot_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    rest_value: float = 0.0
    min_limit: float = 0.0
    max_limit: float = 0.0
    continuous_rotation: bool = False
    wheel_radius: float = Field(default=0.0, ge=0.0)
    physics_detachable: bool = False
    companion_notes: str = ""
    linked_drivers: list[LinkedMotionDriver] = Field(default_factory=list)


class ComponentMaterialProfile(BaseModel):
    """Reusable per-component material profile (incl. glass, liquid, gem, rope, fabric, painted, organic & emissive)."""

    material_kind: Literal[
        "auto_pbr",
        "wood",
        "forged_iron",
        "brushed_steel",
        "brass_gold",
        "leather",
        "stone",
        "rope",
        "fabric",
        "glass",
        "painted",
        "organic",
        "parchment",
        "glass_transparent",
        "liquid_colored",
        "gemstone_faceted",
        "emissive_flame",
        "custom",
    ] = "auto_pbr"
    base_color_rgb: list[float] | None = Field(default=None, min_length=3, max_length=3)
    roughness: float | None = Field(default=None, ge=0.0, le=1.0)
    metallic: float | None = Field(default=None, ge=0.0, le=1.0)
    transmission: float = Field(default=0.0, ge=0.0, le=1.0)
    alpha: float = Field(default=1.0, ge=0.0, le=1.0)
    ior: float = Field(default=1.5, ge=1.0, le=3.0)
    emission_rgb: list[float] | None = Field(default=None, min_length=3, max_length=3)
    emission_strength: float = Field(default=0.0, ge=0.0, le=50.0)
    shared_material_id: str = ""


class DetectedComponentCandidate(BaseModel):
    """Logical component candidate produced by universal detection or user override."""

    candidate_key: str
    name: str
    role_tag: str
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    provenance: IdentificationProvenance = "automatic_detected"
    evidence: list[str] = Field(default_factory=list)
    bounds_min_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    bounds_max_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    pivot_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    relationship_kind: RelationshipKind = "static_attachment"
    parent_key: str = ""
    articulation: ArticulationSpec = Field(default_factory=ArticulationSpec)
    suggested_method: ComponentGenerationMethod = "mesh_extraction"
    reconstruction_strategy: ReconstructionStrategy = "extract_and_repair"
    strategy_justification: str = ""
    geometry_retention_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    texture_preservation_mode: str = "original_pbr"
    material_profile: ComponentMaterialProfile = Field(default_factory=ComponentMaterialProfile)
    symmetry_pair_key: str = ""
    extra_params: dict[str, Any] = Field(default_factory=dict)
    selected_for_reconstruction: bool = True


class ComponentDetectionReport(BaseModel):
    """Summary of automatic + user-override component identification for one mesh."""

    source_mesh_path: str
    recommended_mode: GenerationMode = "standard"
    recommendation_reason: str = ""
    detected_archetype: str = "compact_static_prop"
    mesh_bounds_min: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    mesh_bounds_max: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    connected_island_count: int = 1
    bilateral_symmetry_score: float = 0.0
    candidates: list[DetectedComponentCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0


class SegmentedMaskInfo(BaseModel):
    """Semantic mask & isolated cutout metadata for a single component in one reference view."""

    view_slot: str
    mask_rel_path: str = ""
    cutout_rel_path: str = ""
    preview_overlay_rel_path: str = ""
    bbox_norm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0], min_length=4, max_length=4)
    foreground_px: int = 0
    hole_px: int = 0
    occlusion_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    observed_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    inferred_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    method: str = "3d_depth_grabcut"


class GeometricConstraintCheck(BaseModel):
    """Single deterministic geometric or mechanical validation check."""

    constraint_name: str
    passed: bool
    measured_value: float | int | str | None = None
    threshold: str = ""
    detail: str = ""


class MechanicalValidationReport(BaseModel):
    """Validation report for circularity, rotation, spoke openings, drawer clearance, or parent cleanliness."""

    component_key: str
    checks: list[GeometricConstraintCheck] = Field(default_factory=list)
    circularity_rms: float | None = None
    hub_center_offset: float | None = None
    spoke_count_measured: int | None = None
    angular_spacing_err_deg: float | None = None
    open_spoke_gaps_verified: bool | None = None
    wobble_max: float | None = None
    rotation_clearance_min: float | None = None
    passed: bool = True


class ComponentHierarchySpec(BaseModel):
    """Recursive hierarchical component decomposition tree node (max depth bounded)."""

    key: str
    name: str
    role_tag: str
    parent_key: str = ""
    depth: int = Field(default=0, ge=0, le=5)
    detail_tier: ConstructionDetailLevel = "detailed"
    strategy: ComponentStrategyKind = "selective_extraction"
    strategy_reason: str = ""
    alternative_strategy: str = ""
    fallback_history: list[str] = Field(default_factory=list)
    instance_group: str = ""
    instance_count: int = Field(default=1, ge=1)
    symmetry_pair_key: str = ""
    dimensions_est: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    dimensions_is_inferred: bool = True
    triangle_budget: int = 0
    texture_resolution: int = 1024
    articulation: ArticulationSpec = Field(default_factory=ArticulationSpec)
    material_profile: ComponentMaterialProfile = Field(default_factory=ComponentMaterialProfile)
    reference_evidence: list[str] = Field(default_factory=list)
    segmented_masks: list[SegmentedMaskInfo] = Field(default_factory=list)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    provenance: IdentificationProvenance = "automatic_detected"
    modeled_geometry: bool = True
    extra_params: dict[str, Any] = Field(default_factory=dict)
    children: list["ComponentHierarchySpec"] = Field(default_factory=list)


class ObjectUnderstandingPlan(BaseModel):
    """Complete autonomous local object understanding & assembly plan."""

    object_class: str = "object"
    description: str = ""
    archetype: str = "general_multi_component"
    construction_detail: ConstructionDetailLevel = "detailed"
    vlm_used: bool = False
    vlm_model_id: str = ""
    vlm_raw_summary: str = ""
    root_components: list[ComponentHierarchySpec] = Field(default_factory=list)
    universal_components: list[UniversalComponentSpec] = Field(default_factory=list)
    functional_openings: list[FunctionalOpeningSpec] = Field(default_factory=list)
    symmetry_info: dict[str, Any] = Field(default_factory=dict)
    conflicting_references: list[str] = Field(default_factory=list)
    linked_motion_drivers: list[LinkedMotionDriver] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    d12_attribution: dict[str, list[str]] = Field(default_factory=dict)
    unique_triangle_budget: int = 0
    rendered_triangle_budget: int = 0
    elapsed_seconds: float = 0.0


class LibraryComponentMetadata(BaseModel):
    """Metadata stored alongside an immutable reusable component in ComponentLibrary."""

    entry_id: str = Field(default_factory=lambda: new_id("libcomp"))
    name: str
    category: str = AssetCategory.PROP.value
    role_tag: str = "custom"
    provenance: IdentificationProvenance = "procedural_generated"
    dimensions_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    triangle_count: int = 0
    vertex_count: int = 0
    materials: list[str] = Field(default_factory=list)
    attachment_points: list[dict[str, Any]] = Field(default_factory=list)
    pivot_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    compatible_relationships: list[RelationshipKind] = Field(default_factory=list)
    articulation: ArticulationSpec = Field(default_factory=ArticulationSpec)
    generation_params: dict[str, Any] = Field(default_factory=dict)
    version: str = "1.0.0"
    source_sha256: str = ""
    mesh_rel_path: str = "component.glb"
    thumbnail_rel_path: str = ""
    tags: list[str] = Field(default_factory=list)
    variant_of_id: str = ""
    variant_label: str = ""
    version_history: list[dict[str, Any]] = Field(default_factory=list)
    compatible_attachment_types: list[str] = Field(default_factory=list)
    preview_images: list[str] = Field(default_factory=list)
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class RegionalGeometryBudget(BaseModel):
    """Per-region optimization budget enabling higher detail density on focal regions."""

    target_triangles: int | None = Field(default=None, ge=100)
    min_triangles: int = Field(default=250, ge=50)
    priority_weight: float = Field(default=1.0, ge=0.2, le=8.0)
    preserve_silhouette_weight: float = Field(default=1.0, ge=0.0, le=4.0)
    preserve_boundary_edges: bool = True


class AnatomicalRiggingReadiness(BaseModel):
    """Optional future rigging, articulation & facial-anatomy metadata (not required on props)."""

    socket_cavity_required: bool = False
    articulation_type: Literal["none", "hinge", "ball_socket", "eyeball", "jaw", "digit_chain"] = "none"
    blendshape_capable_topology_required: bool = False
    rig_bone_hint: str | None = None
    planned_subcomponents: list[str] = Field(default_factory=list)
    current_readiness_status: Literal["not_ready", "socket_ready", "topology_ready", "rig_ready"] = "not_ready"
    notes: str = ""


class RegionalGeometryQualityReport(BaseModel):
    """Untextured geometric & topological quality report (independent of textures/materials)."""

    mesh_path: str
    mesh_sha256: str = ""
    vertex_count: int = 0
    triangle_count: int = 0
    connected_components: int = 0
    floating_fragments: int = 0
    non_manifold_edges: int = 0
    boundary_edges: int = 0
    degenerate_triangles: int = 0
    self_intersections_confirmed: int | None = None
    inverted_normals: int = 0
    watertight: bool = False
    bbox_extents: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    surface_detail_laplacian_p90: float = 0.0
    surface_normal_variation_p90: float = 0.0
    detail_retention_vs_source_ratio: float | None = None
    silhouette_iou_by_view: dict[str, float] = Field(default_factory=dict)
    silhouette_iou_mean: float | None = None
    assembly_boundary_compatible: bool | None = None
    notes: str = ""


class Transform3D(BaseModel):
    """Rigid/isotropic transform stored canonically in Blender Z-up coordinates."""

    position: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    rotation_xyzw: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0], min_length=4, max_length=4)
    scale: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0], min_length=3, max_length=3)
    coord_frame: Literal["blender_z_up"] = "blender_z_up"


class RegionCutSpec(BaseModel):
    """Asset-independent region selection & non-destructive extraction specification."""

    selection_mode: SelectionMode = "oriented_plane"
    plane_origin: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    plane_normal: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0], min_length=3, max_length=3)
    plane_preview_size: float = Field(default=0.8, gt=0.02, le=20.0)
    box_center: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    box_extents: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5], min_length=3, max_length=3)
    box_rotation_euler_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    bisect_box_faces: bool = True
    bounds_local_min: list[float] | None = Field(default=None, min_length=3, max_length=3)
    bounds_local_max: list[float] | None = Field(default=None, min_length=3, max_length=3)
    seed_points: list[list[float]] = Field(default_factory=list)
    geodesic_radius_ratio: float = Field(default=0.14, gt=0.005, le=1.0)
    component_indices: list[int] = Field(default_factory=list)
    flip_side: bool = False
    keep_primary_island_only: bool = True
    collar_width_frac: float = Field(default=0.04, ge=0.01, le=0.20)
    protected_aabbs: list[dict[str, Any]] = Field(default_factory=list)
    exclusion_aabbs: list[dict[str, Any]] = Field(default_factory=list)


class BoundaryMetrics(BaseModel):
    """Measured boundary loop and local edge density at a cut/socket interface."""

    boundary_loop_count: int = 0
    boundary_edge_count: int = 0
    boundary_vertex_count: int = 0
    edge_length_mean: float = 0.0
    edge_length_median: float = 0.0
    edge_length_min: float = 0.0
    edge_length_max: float = 0.0
    interface_centroid_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    interface_normal_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    interface_radius: float = 0.0
    interface_diameter: float = 0.0
    total_vertex_count: int = 0
    total_face_count: int = 0


class FloatingComponentAudit(BaseModel):
    """Per-island inspection entry preventing blind deletion of intentional small details."""

    component_index: int
    vertex_count: int = 0
    face_count: int = 0
    area_ratio: float = 0.0
    span_ratio: float = 0.0
    bbox_blender: list[list[float]] = Field(default_factory=list)
    centroid_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    location_hint: str = ""
    recommended_action: FloatingAction = "inspect_detail"


class AttachmentSocket(BaseModel):
    """Named transform socket supporting rigid attachment or future seam integration."""

    socket_id: str = Field(default_factory=lambda: new_id("sock"))
    owner_component_id: str
    name: str
    local_transform: Transform3D = Field(default_factory=Transform3D)
    interface_radius: float = 0.0
    interface_normal: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0], min_length=3, max_length=3)
    compatibility_tags: list[str] = Field(default_factory=list)
    attachment_mode: AttachmentMode = "rigid_socket"
    collision_clearance_ratio: float = Field(default=0.02, ge=0.0, le=0.5)
    rig_bone_hint: str | None = None
    boundary_metrics: BoundaryMetrics | None = None
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ComponentReferenceItem(BaseModel):
    """Reference image bound to a specific component with explicit provenance."""

    ref_id: str = Field(default_factory=lambda: new_id("cref"))
    view_slot: str  # front, back, left, right, detail, three_quarter_front, etc.
    image_rel_path: str
    source_filename: str
    source_sha256: str = ""
    provenance: ReferenceProvenance
    native_width: int = 0
    native_height: int = 0
    crop_bbox_norm: list[float] | None = None
    upscaled_warning: bool = False
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ComponentCandidateRecord(BaseModel):
    """A candidate mesh for a component (generated regionally, imported, or original extract)."""

    candidate_id: str = Field(default_factory=lambda: new_id("ccand"))
    component_id: str
    label: str
    source_type: CandidateSourceType = "generated_regional"
    raw_mesh_rel_path: str
    raw_sha256: str
    working_mesh_rel_path: str = ""
    working_sha256: str = ""
    cleaned_working_rel_path: str = ""
    model_id: str = ""
    seed: int | None = None
    octree_resolution: int | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    reference_provenance_summary: str = ""
    views_used: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    inference_seconds: float = 0.0
    mesh_extraction_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    vertex_count: int = 0
    triangle_count: int = 0
    validation_json: str = "{}"
    boundary_metrics: BoundaryMetrics | None = None
    interface_transform: Transform3D | None = None
    floating_audit: list[FloatingComponentAudit] = Field(default_factory=list)
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ComponentVersionRecord(BaseModel):
    """Saved restorable version snapshot of a component's active mesh."""

    version_id: str = Field(default_factory=lambda: new_id("cver"))
    component_id: str
    label: str
    mesh_rel_path: str
    mesh_sha256: str
    active_candidate_id: str | None = None
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ComponentNode(BaseModel):
    """Universal modular component node with independent future UV/texture identity."""

    component_id: str = Field(default_factory=lambda: new_id("comp"))
    name: str
    role_tag: str = "custom"
    parent_component_id: str | None = None
    attached_socket_id: str | None = None
    assembly_mode: AssemblyMode = "rigid_socket"
    source_type: ComponentSourceType = "extracted"
    raw_mesh_rel_path: str = ""
    raw_sha256: str = ""
    active_mesh_rel_path: str = ""
    active_sha256: str = ""
    regional_ref_ids: list[str] = Field(default_factory=list)
    references: list[ComponentReferenceItem] = Field(default_factory=list)
    candidates: list[ComponentCandidateRecord] = Field(default_factory=list)
    active_candidate_id: str | None = None
    versions: list[ComponentVersionRecord] = Field(default_factory=list)
    cut_spec: RegionCutSpec | None = None
    boundary_metrics: BoundaryMetrics | None = None
    local_transform: Transform3D = Field(default_factory=Transform3D)
    # Phase 4.5B fitting, rigid socket attachment & localized seam state
    fit_transform: Transform3D | None = None
    fit_history: list[Transform3D] = Field(default_factory=list)
    attached: bool = False
    attached_transform: Transform3D | None = None
    pivot_angle_deg: float = 0.0
    prepared_mesh_rel_path: str = ""
    prepared_sha256: str = ""
    last_safety_report: AssemblySafetyReport | None = None
    assembly_state: Literal["original", "extracted", "candidate", "fitted_preview", "assembled"] = "extracted"
    # Future Phase 5A texturing independence (zero texturing implemented in 4.5A)
    uv_space_id: str = Field(default_factory=lambda: new_id("uvs"))
    independent_uv_space: bool = True
    material_slot_ids: list[str] = Field(default_factory=list)
    texture_set_ids: list[str] = Field(default_factory=list)
    bake_source_sha256: str = ""
    # R3-A universal regional strategy, optimization budget, readiness & cache invalidation
    region_strategy: RegionStrategyKind = "universal_generic"
    region_provenance: RegionMetadataProvenance = "project_metadata"
    geometry_budget: RegionalGeometryBudget | None = None
    rigging_readiness: AnatomicalRiggingReadiness | None = None
    downstream_cache_version: str = ""
    # Universal modular generation, articulation & library reuse metadata
    generation_method: ComponentGenerationMethod | None = None
    reconstruction_strategy: ReconstructionStrategy = "extract_and_repair"
    strategy_justification: str = ""
    geometry_retention_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    texture_preservation_mode: str = "original_pbr"
    previous_mesh_rel_path: str = ""
    identification_provenance: IdentificationProvenance = "project_metadata"
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    relationship_kind: RelationshipKind = "static_attachment"
    articulation: ArticulationSpec | None = None
    material_profile: ComponentMaterialProfile | None = None
    instance_of_component_id: str | None = None
    library_source_id: str | None = None
    triangle_budget_allocated: int | None = None
    variant_group: str | None = None
    active_variant_id: str | None = None
    detail_level_override: ConstructionDetailLevel | None = None
    modeled_geometry: bool = True
    dimensions_blender: list[float] | None = None
    dimensions_inferred: bool = True
    segmented_masks: list[SegmentedMaskInfo] = Field(default_factory=list)
    alternative_strategy: str = ""
    fallback_history: list[str] = Field(default_factory=list)
    generation_time_seconds: float = 0.0
    mechanical_validation: MechanicalValidationReport | None = None
    is_unique_override: bool = False
    shared_definition_id: str = ""
    # D13 explicit GLB node ownership & geometry stats (prevents false full-mesh isolation)
    glb_node_names: list[str] = Field(default_factory=list)
    mesh_datablock_name: str = ""
    vertex_count: int = 0
    triangle_count: int = 0
    bounds_min_blender: list[float] = Field(default_factory=list)
    bounds_max_blender: list[float] = Field(default_factory=list)
    isolated_mesh_rel_path: str = ""
    visible: bool = True
    isolated: bool = False
    status: ComponentStatus = "draft"
    locked: bool = False
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class FitTransformSpec(BaseModel):
    """Universal fitting parameters relative to a host AttachmentSocket."""

    offset_blender: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    rotation_euler_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    uniform_scale: float = Field(default=1.0, gt=0.01, le=20.0)
    align_normal: bool = True
    match_interface_diameter: bool = False
    pivot_origin_blender: list[float] | None = Field(default=None, min_length=3, max_length=3)
    socket_offset_angle_deg: float = 0.0


class SafetyCheckResult(BaseModel):
    """Single mandatory assembly safety gate. Unexecuted checks MUST use status='unverified'."""

    name: str
    status: Literal["passed", "failed", "unverified", "warning"]
    value: float | int | str | None = None
    threshold: str = ""
    detail: str = ""


class AssemblySafetyReport(BaseModel):
    """Comprehensive Mode 1 / Mode 2 assembly safety & quality verification report.

    The post-validation hook always recomputes counts and overall_status directly from
    `checks` so callers or persisted payloads can never spoof a clean pass.
    """

    overall_passed: bool = False
    overall_status: SafetyOverallStatus = "unverified"
    has_unverified: bool = False
    passed_count: int = 0
    warning_count: int = 0
    failed_count: int = 0
    unverified_count: int = 0
    total_count: int = 0
    checks: list[SafetyCheckResult] = Field(default_factory=list)
    measured_boundary_host: BoundaryMetrics | None = None
    measured_boundary_candidate: BoundaryMetrics | None = None
    common_coord_boundary_ratio: float = 0.0
    collar_width_frac_used: float = 0.0
    collar_exception_note: str = ""
    assembled_vertex_count: int = 0
    assembled_face_count: int = 0
    peak_rss_mb: float = 0.0
    elapsed_seconds: float = 0.0
    diagnostic_summary: dict[str, Any] = Field(default_factory=dict)
    subjective_visual_review_note: str = (
        "Automated geometry checks do NOT replace human visual review of silhouette, proportion, and style."
    )

    @model_validator(mode="after")
    def _recompute_status_from_checks(self) -> "AssemblySafetyReport":
        p = sum(1 for c in self.checks if c.status == "passed")
        w = sum(1 for c in self.checks if c.status == "warning")
        f = sum(1 for c in self.checks if c.status == "failed")
        u = sum(1 for c in self.checks if c.status == "unverified")
        tot = len(self.checks)
        self.passed_count = p
        self.warning_count = w
        self.failed_count = f
        self.unverified_count = u
        self.total_count = tot
        self.has_unverified = u > 0
        if f > 0:
            self.overall_status = "failed"
            self.overall_passed = False
        elif u > 0 or tot == 0:
            self.overall_status = "unverified"
            self.overall_passed = False
        elif w > 0:
            self.overall_status = "passed_with_warnings"
            self.overall_passed = True
        else:
            self.overall_status = "passed"
            self.overall_passed = True
        return self


class CandidatePrepSpec(BaseModel):
    """Non-destructive candidate preparation spec (pedestal clip, band trim, micro-speck cleanup)."""

    clip_plane_origin: list[float] | None = Field(default=None, min_length=3, max_length=3)
    clip_plane_normal: list[float] | None = Field(default=None, min_length=3, max_length=3)
    clip_box_center: list[float] | None = Field(default=None, min_length=3, max_length=3)
    clip_box_extents: list[float] | None = Field(default=None, min_length=3, max_length=3)
    clip_box_rotation_euler_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    remove_micro_specks_only: bool = True
    protected_component_indices: list[int] = Field(default_factory=list)
    clean_degenerates: bool = True
    auto_detect_pedestal_clip: bool = False


class FitPreviewRecord(BaseModel):
    """Isolated fit preview record (never overwrites original, extracted, or accepted assembly)."""

    preview_id: str = Field(default_factory=lambda: new_id("fprev"))
    component_id: str
    candidate_id: str = ""
    socket_id: str = ""
    assembly_mode: AssemblyMode = "rigid_socket"
    transform: Transform3D = Field(default_factory=Transform3D)
    fit_spec: FitTransformSpec = Field(default_factory=FitTransformSpec)
    preview_glb_rel_path: str = ""
    ghost_original_glb_rel_path: str = ""
    collision_count: int = 0
    gap_mean: float = 0.0
    gap_max: float = 0.0
    overlap_count: int = 0
    safety_report: AssemblySafetyReport | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class SeamIntegrationSpec(BaseModel):
    """Schema reserved for Milestone 4.5B Mode 2 collar-band seam integration."""

    collar_width_frac: float = Field(default=0.04, ge=0.01, le=0.10)
    density_match_mode: Literal["local_collar_subdivide_decimate", "masked_collar_remesh"] = (
        "local_collar_subdivide_decimate"
    )
    shrinkwrap_strength: float = Field(default=0.35, ge=0.0, le=0.6)
    taubin_iterations: int = Field(default=3, ge=0, le=10)
    preserve_sharp_deg: float = Field(default=35.0, ge=5.0, le=120.0)
    protected_regions: list[dict[str, Any]] = Field(default_factory=list)


class TextureSetRecord(BaseModel):
    """Schema reserved for Phase 5A per-component UV/PBR texture independence."""

    texture_set_id: str = Field(default_factory=lambda: new_id("tex"))
    target_id: str
    uv_method: Literal["xatlas", "blender_smart_uv", "blender_angle_based", "existing_uv"] = "existing_uv"
    proxy_mesh_rel_path: str = ""
    high_poly_source_sha256: str = ""
    resolution: int = Field(default=2048, ge=256, le=8192)
    texel_density: float | None = None
    albedo_path: str | None = None
    normal_path: str | None = None
    roughness_path: str | None = None
    metallic_path: str | None = None
    ao_path: str | None = None
    height_path: str | None = None
    emissive_path: str | None = None
    packed_orm_path: str | None = None
    generation_source: Literal["ref_projection", "mv_adapter", "hunyuan_paint", "procedural"] = "ref_projection"
    material_zones_json: str = "{}"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class AssemblyGraph(BaseModel):
    """Root asset assembly graph persisted atomically to assemblies/<id>.json + SQLite."""

    schema_version: int = 1
    assembly_id: str = Field(default_factory=lambda: new_id("asm"))
    name: str
    asset_category: str = AssetCategory.PROP.value
    asset_tags: list[str] = Field(default_factory=list)
    root_component_id: str = ""
    original_source_rel_path: str = ""
    original_source_sha256: str = ""
    nodes: dict[str, ComponentNode] = Field(default_factory=dict)
    sockets: dict[str, AttachmentSocket] = Field(default_factory=dict)
    active_variants: dict[str, str] = Field(default_factory=dict)
    merged_cache_rel_path: str | None = None
    merged_cache_sha256: str | None = None
    assembled_master_rel_path: str | None = None
    assembled_master_sha256: str | None = None
    assembled_polygon_count: int = 0
    generation_mode: GenerationMode = "standard"
    detection_report: ComponentDetectionReport | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
