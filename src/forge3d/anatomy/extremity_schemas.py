"""Universal Pydantic v2 schemas for R3-C extremity reconstruction (hands, feet, digits, claws).

Supports configurable anatomical structures with zero hardcoded asset coordinates or 5-finger bias:
  - human_five_finger (5 digits w/ opposable thumb)
  - humanoid_hand (configurable 3-5 digits)
  - clawed_creature_hand (e.g. 4 digits w/ curved ivory claws)
  - clawed_creature_foot (e.g. 3 splayed clawed toes + heel pad)
  - paw / talon (future extensible structures)
  - none_bypass (props, weapons, architecture, etc.)
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.anatomy.schemas import AnatomyValueSource
from forge3d.core.models import AssetCategory, utc_now_iso

ExtremityKind = Literal["hand_left", "hand_right", "foot_left", "foot_right"]

ExtremityStructureType = Literal[
    "human_five_finger",
    "humanoid_hand",
    "clawed_creature_hand",
    "clawed_creature_foot",
    "paw",
    "talon",
    "none_bypass",
]


class DigitSpec(BaseModel):
    """Parametric descriptor for one articulated digit (finger, thumb, or toe)."""

    name: str
    is_thumb: bool = False
    # Normalized offset on palm distal/radial frame: [lateral_(-1..+1), dorsal_(-1..+1), distal_(0..1)]
    base_offset_norm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0], min_length=3, max_length=3)
    # Yaw/spread (deg) around dorsal axis and pitch/opposition (deg) around lateral axis
    spread_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    length_ratio: float = Field(default=0.95, gt=0.15, le=2.2)
    base_radius_ratio: float = Field(default=0.22, gt=0.05, le=0.65)
    phalanx_ratios: list[float] = Field(default_factory=lambda: [0.42, 0.32, 0.26])
    rest_curl_deg: list[float] = Field(default_factory=lambda: [10.0, 14.0, 8.0])
    has_claw: bool = False
    claw_length_ratio: float = Field(default=0.42, ge=0.0, le=1.2)
    claw_curve_deg: float = Field(default=32.0, ge=0.0, le=85.0)
    claw_radius_ratio: float = Field(default=0.82, ge=0.3, le=1.35)


class ExtremitySpec(BaseModel):
    """Complete parametric reconstruction specification for a single hand or foot."""

    kind: ExtremityKind
    structure_type: ExtremityStructureType = "clawed_creature_hand"
    side_sign: float = 1.0  # +1.0 = anatomical left (+X), -1.0 = anatomical right (-X)
    # Wrist / ankle attachment plane in Blender Z-up
    boundary_center_bl: list[float] = Field(min_length=3, max_length=3)
    boundary_normal_bl: list[float] = Field(min_length=3, max_length=3)  # points distally into hand/foot
    dorsal_axis_bl: list[float] = Field(min_length=3, max_length=3)      # points toward back of hand / top of foot
    lateral_axis_bl: list[float] = Field(min_length=3, max_length=3)     # points away from body thumb->pinky or inner->outer
    wrist_radius_major: float = Field(gt=0.005, le=0.5)
    wrist_radius_minor: float = Field(gt=0.005, le=0.5)
    palm_length: float = Field(gt=0.01, le=0.8)
    palm_width: float = Field(gt=0.01, le=0.8)
    palm_thickness: float = Field(gt=0.008, le=0.5)
    digit_base_length: float = Field(gt=0.01, le=0.6)
    ground_z_bl: float | None = None
    digits: list[DigitSpec] = Field(default_factory=list)
    skin_rgb: list[int] = Field(default_factory=lambda: [66, 82, 98], min_length=3, max_length=3)
    palm_pad_rgb: list[int] = Field(default_factory=lambda: [112, 102, 92], min_length=3, max_length=3)
    claw_rgb: list[int] = Field(default_factory=lambda: [216, 204, 174], min_length=3, max_length=3)
    mitten_diagnostic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    source: AnatomyValueSource = "auto_detected"
    notes: str = ""


class ExtremityReconstructionPlan(BaseModel):
    """Asset-level plan covering all detected/configured extremities."""

    schema_version: int = 1
    asset_name: str
    asset_category: AssetCategory = AssetCategory.CUSTOM
    strategy_kind: ExtremityStructureType = "none_bypass"
    bypass_reason: str = ""
    extremities: list[ExtremitySpec] = Field(default_factory=list)
    provenance_audit: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ExtremityBuildResult(BaseModel):
    """Output artifact and movement verification summary for R3-C."""

    asset_name: str
    bypassed: bool = False
    bypass_reason: str = ""
    editable_blend: str = ""
    rigged_glb: str = ""
    bones: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    stitch_stats: dict[str, Any] = Field(default_factory=dict)
    movement_checks: dict[str, Any] = Field(default_factory=dict)
    elapsed_seconds: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
