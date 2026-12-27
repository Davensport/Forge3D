"""Universal Pydantic v2 schemas for functional facial anatomy, repair & movement (R3-B).

Zero asset-specific names, colors, or coordinates live here. Every landmark and anatomical
parameter records its provenance explicitly (`auto_detected`, `inferred`, `project_metadata`,
or `manual_config`) so Forge3D never overclaims automation.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from forge3d.core.models import AssetCategory, utc_now_iso

AnatomyValueSource = Literal[
    "auto_detected",
    "inferred",
    "project_metadata",
    "manual_config",
]
AnatomicalStrategyKind = Literal[
    "none_bypass",
    "human_facial",
    "creature_reptilian_facial",
    "generic_organic_facial",
]
BoundaryLoopClassification = Literal[
    "accidental_defect",
    "intentional_opening",
    "protected_skip",
]
SpeciesEyePreset = Literal[
    "reptilian_slit",
    "human_realistic",
    "creature_round",
    "custom",
]
DentalStyle = Literal["none", "reptilian_conical", "human_arch"]
TongueStyle = Literal["reptilian_tapered", "human_rounded"]


class BoundaryLoopAudit(BaseModel):
    """Audit record for a single open boundary loop found during conservative mesh repair."""

    loop_index: int
    vertex_count: int
    edge_count: int
    center_bl: list[float] = Field(min_length=3, max_length=3)
    span_m: float = 0.0
    span_ratio_diag: float = 0.0
    planarity_rms: float = 0.0
    classification: BoundaryLoopClassification = "accidental_defect"
    repaired: bool = False
    reason: str = ""


class MeshRepairReport(BaseModel):
    """Before/after integrity audit for conservative small-defect repair."""

    input_glb_path: str
    output_glb_path: str
    input_sha256: str = ""
    output_sha256: str = ""
    bbox_diagonal: float = 0.0
    before_vertices: int = 0
    before_faces: int = 0
    before_boundary_edges: int = 0
    before_boundary_loops: int = 0
    before_non_manifold_edges: int = 0
    before_degenerate_triangles: int = 0
    before_components: int = 0
    before_watertight: bool = False
    after_vertices: int = 0
    after_faces: int = 0
    after_boundary_edges: int = 0
    after_boundary_loops: int = 0
    after_non_manifold_edges: int = 0
    after_degenerate_triangles: int = 0
    after_components: int = 0
    after_watertight: bool = False
    repaired_loop_count: int = 0
    skipped_intentional_count: int = 0
    skipped_protected_count: int = 0
    degenerates_collapsed: int = 0
    micro_specks_removed: int = 0
    loops: list[BoundaryLoopAudit] = Field(default_factory=list)
    repair_safe_ok: bool = False
    fallback_recommended: bool = False
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class LocalHeadFrame(BaseModel):
    """Scale-normalized anatomical head coordinate frame in Blender Z-up space.

    Canonical Forge3D convention: forward = -Y, up = +Z, anatomical left = +X.
    Normalized coordinates map head bounds to [-0.5, +0.5] in X/Y and [0.0, 1.0] in Z
    (neck base at 0.0, crown at 1.0) so rules transfer across any head scale.
    """

    origin_bl: list[float] = Field(min_length=3, max_length=3)
    forward_axis: list[float] = Field(default_factory=lambda: [0.0, -1.0, 0.0], min_length=3, max_length=3)
    up_axis: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0], min_length=3, max_length=3)
    left_axis: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0], min_length=3, max_length=3)
    bounds_min_bl: list[float] = Field(min_length=3, max_length=3)
    bounds_max_bl: list[float] = Field(min_length=3, max_length=3)
    head_width: float = Field(gt=0.0)
    head_height: float = Field(gt=0.0)
    head_depth: float = Field(gt=0.0)
    scale_norm: float = Field(gt=0.0)
    vertex_count: int = 0
    cut_plane_origin_bl: list[float] | None = None
    cut_plane_normal_bl: list[float] | None = None
    source: AnatomyValueSource = "auto_detected"

    def world_to_local_norm(self, pt_bl: list[float]) -> list[float]:
        """Convert a Blender Z-up point into scale-normalized head coordinates."""
        p = np.asarray(pt_bl, dtype=np.float64)
        o = np.asarray(self.origin_bl, dtype=np.float64)
        d = p - o
        return [
            round(float(d[0] / max(self.head_width, 1e-6)), 5),
            round(float(d[1] / max(self.head_depth, 1e-6)), 5),
            round(float((p[2] - self.bounds_min_bl[2]) / max(self.head_height, 1e-6)), 5),
        ]

    def local_norm_to_world(self, norm_pt: list[float]) -> list[float]:
        """Convert scale-normalized head coordinates back to Blender Z-up space."""
        o = np.asarray(self.origin_bl, dtype=np.float64)
        return [
            round(float(o[0] + norm_pt[0] * self.head_width), 5),
            round(float(o[1] + norm_pt[1] * self.head_depth), 5),
            round(float(self.bounds_min_bl[2] + norm_pt[2] * self.head_height), 5),
        ]


class FacialLandmarkPoint(BaseModel):
    """Named facial landmark with explicit provenance and optional raw auto-detected value."""

    name: str
    position_bl: list[float] = Field(min_length=3, max_length=3)
    position_head_norm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    source: AnatomyValueSource = "inferred"
    auto_raw_bl: list[float] | None = None
    notes: str = ""


class ProtectedRegionBox(BaseModel):
    """World-space AABB (Blender Z-up) protected from orbital recessing or jaw cutting."""

    label: str
    min_bl: list[float] = Field(min_length=3, max_length=3)
    max_bl: list[float] = Field(min_length=3, max_length=3)
    source: AnatomyValueSource = "inferred"


class EyeAnatomySpec(BaseModel):
    """Species-configurable eye, orbital cavity, and concentric eyelid parameters."""

    species_preset: SpeciesEyePreset = "creature_round"
    left_center_bl: list[float] = Field(min_length=3, max_length=3)
    right_center_bl: list[float] = Field(min_length=3, max_length=3)
    eyeball_radius: float = Field(gt=0.002, le=0.25)
    socket_clearance_ratio: float = Field(default=1.18, ge=1.04, le=1.65)
    socket_recess_depth_ratio: float = Field(default=0.95, ge=0.35, le=1.80)
    socket_rim_radius_ratio: float = Field(default=1.32, ge=1.08, le=2.0)
    orbital_yaw_outward_deg: float = Field(default=28.0, ge=-10.0, le=80.0)
    gaze_yaw_outward_deg: float = Field(default=16.0, ge=-10.0, le=65.0)
    gaze_pitch_deg: float = Field(default=-2.0, ge=-25.0, le=25.0)
    upper_eyelid_coverage: float = Field(default=0.24, ge=-0.25, le=0.75)
    lower_eyelid_coverage: float = Field(default=0.22, ge=-0.25, le=0.75)
    eyelid_thickness_ratio: float = Field(default=0.14, ge=0.05, le=0.35)
    lid_arch_skew_deg: float = Field(default=12.0, ge=-30.0, le=35.0)
    blink_upper_deg: float = Field(default=44.0, ge=10.0, le=85.0)
    blink_lower_deg: float = Field(default=18.0, ge=0.0, le=60.0)
    gaze_max_yaw_deg: float = Field(default=22.0, ge=5.0, le=45.0)
    gaze_max_pitch_deg: float = Field(default=15.0, ge=4.0, le=35.0)
    iris_rgb: list[int] = Field(default_factory=lambda: [236, 134, 24], min_length=3, max_length=3)
    iris_outer_rgb: list[int] = Field(default_factory=lambda: [148, 42, 8], min_length=3, max_length=3)
    sclera_rgb: list[int] = Field(default_factory=lambda: [34, 22, 18], min_length=3, max_length=3)
    pupil_shape: Literal["round", "vertical_slit"] = "vertical_slit"
    iris_radius_frac: float = Field(default=0.68, ge=0.20, le=0.88)
    pupil_radius_frac: float = Field(default=0.24, ge=0.06, le=0.48)
    cornea_roughness: float = Field(default=0.06, ge=0.02, le=0.35)
    eyelid_base_rgb: list[int] = Field(default_factory=lambda: [68, 82, 98], min_length=3, max_length=3)
    socket_interior_rgb: list[int] = Field(default_factory=lambda: [20, 22, 26], min_length=3, max_length=3)
    eyelid_uv_transfer_enabled: bool = True
    eyelid_recess_inset_ratio: float = Field(default=0.08, ge=0.0, le=0.35)
    source: AnatomyValueSource = "inferred"


class JawMouthAnatomySpec(BaseModel):
    """Curved mouth separation, lip thickness, inner cheeks, oral cavity & jaw hinge parameters."""

    enabled: bool = True
    jaw_hinge_bl: list[float] = Field(min_length=3, max_length=3)
    jaw_hinge_axis: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0], min_length=3, max_length=3)
    # Ordered polyline from front lip tip (y most negative) back to mouth corner (y larger)
    mouth_seam_points_yz: list[list[float]] = Field(default_factory=list)
    mouth_corner_y: float = 0.0
    mouth_corner_x_ratio: float = Field(default=0.52, ge=0.15, le=0.95)
    mouth_width_profile: list[list[float]] = Field(default_factory=list)  # optional [[y, half_x], ...]
    upper_mouth_width_profile: list[list[float]] = Field(default_factory=list)
    lower_mouth_width_profile: list[list[float]] = Field(default_factory=list)
    inner_cheek_membrane_enabled: bool = True
    lip_roll_inset_m: float = Field(default=0.0032, ge=0.0, le=0.02)
    slit_half_height_m: float = Field(default=0.0004, ge=0.0002, le=0.02)
    lip_wall_thickness_m: float = Field(default=0.014, ge=0.003, le=0.08)
    oral_cavity_depth_m: float = Field(default=0.18, ge=0.02, le=1.0)
    oral_cavity_height_m: float = Field(default=0.068, ge=0.01, le=0.5)
    oral_cavity_width_m: float = Field(default=0.145, ge=0.02, le=0.8)
    throat_depth_m: float = Field(default=0.09, ge=0.01, le=0.6)
    jaw_open_partial_deg: float = Field(default=18.0, ge=2.0, le=45.0)
    jaw_open_roar_deg: float = Field(default=36.0, ge=8.0, le=65.0)
    jaw_corner_blend_radius: float = Field(default=0.055, ge=0.01, le=0.25)
    throat_blend_z_min: float = 0.0
    mouth_interior_rgb: list[int] = Field(default_factory=lambda: [92, 34, 38], min_length=3, max_length=3)
    source: AnatomyValueSource = "inferred"


class InternalAnatomySpec(BaseModel):
    """Optional inferred internal oral anatomy (gums, teeth, deformable tongue, throat)."""

    enabled: bool = True
    inferred_from_closed_reference: bool = True
    source: AnatomyValueSource = "inferred"
    dental_style: DentalStyle = "reptilian_conical"
    upper_tooth_count: int = Field(default=14, ge=0, le=48)
    lower_tooth_count: int = Field(default=12, ge=0, le=48)
    tooth_length_m: float = Field(default=0.022, ge=0.002, le=0.12)
    tooth_radius_m: float = Field(default=0.0055, ge=0.0005, le=0.04)
    tooth_inward_curve: float = Field(default=0.20, ge=0.0, le=0.65)
    gum_thickness_m: float = Field(default=0.013, ge=0.002, le=0.06)
    gum_rgb: list[int] = Field(default_factory=lambda: [118, 48, 52], min_length=3, max_length=3)
    teeth_rgb: list[int] = Field(default_factory=lambda: [218, 206, 178], min_length=3, max_length=3)
    tongue_enabled: bool = True
    tongue_style: TongueStyle = "reptilian_tapered"
    tongue_length_m: float = Field(default=0.155, ge=0.02, le=0.6)
    tongue_width_m: float = Field(default=0.048, ge=0.008, le=0.25)
    tongue_thickness_m: float = Field(default=0.020, ge=0.004, le=0.12)
    tongue_rgb: list[int] = Field(default_factory=lambda: [142, 54, 58], min_length=3, max_length=3)
    throat_enabled: bool = True


class FacialAnatomyPlan(BaseModel):
    """Complete universal + strategy-specific facial reconstruction plan with provenance audit."""

    schema_version: int = 1
    asset_name: str
    asset_category: AssetCategory = AssetCategory.CUSTOM
    art_style: str = "stylized_realistic"
    strategy_kind: AnatomicalStrategyKind = "none_bypass"
    bypass_reason: str = ""
    head_frame: LocalHeadFrame | None = None
    landmarks: dict[str, FacialLandmarkPoint] = Field(default_factory=dict)
    eye_spec: EyeAnatomySpec | None = None
    jaw_spec: JawMouthAnatomySpec | None = None
    internal_spec: InternalAnatomySpec | None = None
    protected_regions: list[ProtectedRegionBox] = Field(default_factory=list)
    provenance_audit: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class FacialAnatomyBuildResult(BaseModel):
    """Output artifact, verification, and animation readiness summary for R3-B."""

    asset_name: str
    strategy_kind: AnatomicalStrategyKind
    bypassed: bool = False
    bypass_reason: str = ""
    highres_repaired_glb: str = ""
    working_base_glb: str = ""
    editable_blend: str = ""
    working_rigged_clay_glb: str = ""
    working_rigged_textured_glb: str = ""
    eye_textures: dict[str, str] = Field(default_factory=dict)
    mesh_repair_report: MeshRepairReport | None = None
    budget_stats: dict[str, Any] = Field(default_factory=dict)
    reconstruction_stats: dict[str, Any] = Field(default_factory=dict)
    texture_transfer_stats: dict[str, Any] = Field(default_factory=dict)
    movement_checks: dict[str, Any] = Field(default_factory=dict)
    godot_verification: dict[str, Any] = Field(default_factory=dict)
    bones: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
