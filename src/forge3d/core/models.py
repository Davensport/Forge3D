"""Structured Pydantic v2 domain models for Forge3D."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    token = uuid4().hex[:12]
    return f"{prefix}_{token}" if prefix else token


class AssetCategory(str, Enum):
    CHARACTER = "character"
    CREATURE = "creature"
    ORGANIC = "organic"
    APPAREL_ARMOR = "apparel_armor"
    WEAPON_EQUIPMENT = "weapon_equipment"
    ARCHITECTURE = "architecture"
    FURNITURE_PROP = "furniture_prop"
    VEGETATION = "vegetation"
    VEHICLE_MECHANICAL = "vehicle_mechanical"
    ENVIRONMENT = "environment"
    PRECISION = "precision"
    PROP = "prop"
    CUSTOM = "custom"


class ProcessingMode(str, Enum):
    QUICK = "quick"
    STUDIO = "studio"
    OVERNIGHT = "overnight"
    PRECISION = "precision"
    CUSTOM = "custom"


PROCESSING_MODE_BUDGETS: dict[ProcessingMode, tuple[str, int]] = {
    ProcessingMode.QUICK: ("1–5 min target budget", 5),
    ProcessingMode.STUDIO: ("15–120 min target budget", 120),
    ProcessingMode.OVERNIGHT: ("4–12 hr target budget", 720),
    ProcessingMode.PRECISION: ("12–24 hr target budget", 1440),
    ProcessingMode.CUSTOM: ("User-defined budget", 60),
}


class BlenderMode(str, Enum):
    LIVE = "live"
    BACKGROUND = "background"


class ReferenceSlotType(str, Enum):
    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    THREE_QUARTER_FRONT = "three_quarter_front"
    THREE_QUARTER_REAR = "three_quarter_rear"
    DETAIL = "detail"


class ReferenceTransform(BaseModel):
    """Non-destructive transform settings applied to a reference image."""

    crop_x: float = Field(default=0.0, ge=0.0, lt=1.0)
    crop_y: float = Field(default=0.0, ge=0.0, lt=1.0)
    crop_w: float = Field(default=1.0, gt=0.0, le=1.0)
    crop_h: float = Field(default=1.0, gt=0.0, le=1.0)
    rotation_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    mirror_horizontal: bool = False
    mirror_vertical: bool = False
    remove_background: bool = False
    normalize_scale: bool = False
    zoom: float = Field(default=1.0, ge=0.25, le=4.0)


class ReferenceImageItem(BaseModel):
    """A single reference image attached to a canonical project slot."""

    id: str = Field(default_factory=lambda: new_id("ref"))
    slot: ReferenceSlotType
    original_rel_path: str
    processed_rel_path: str
    source_filename: str
    width: int = 0
    height: int = 0
    foreground_height_ratio: float | None = None
    has_alpha: bool = False
    weight: float = Field(default=1.0, ge=0.0, le=2.0)
    annotation: str = ""
    transform: ReferenceTransform = Field(default_factory=ReferenceTransform)
    created_at: str = Field(default_factory=utc_now_iso)


ReferenceRole = Literal[
    "static_multiview",
    "regional_detail",
    "functional_state",
    "internal_anatomy",
    "material_callout",
]

FunctionalStateTag = Literal[
    "neutral_closed",
    "eyes_closed",
    "eye_closeup",
    "mouth_open",
    "mouth_interior",
    "teeth_tongue",
    "hand_palm",
    "hand_back",
    "foot_detail",
    "armor_accessory",
    "mechanical_open",
    "mechanical_closed",
    "detached_component",
    "internal_cutaway",
    "custom",
]

ReferenceSourceKind = Literal["user_supplied", "locally_generated", "inferred"]


class FunctionalReferenceItem(BaseModel):
    """Optional dedicated reference image for a specific asset region or functional state.

    Keeps articulated/expression states (open mouth, closed eyes, mechanical open) strictly
    separate from static neutral multi-view geometry reconstruction inputs.
    """

    id: str = Field(default_factory=lambda: new_id("fref"))
    region_tag: str = "global"
    state_tag: FunctionalStateTag = "neutral_closed"
    view_slot: ReferenceSlotType = ReferenceSlotType.DETAIL
    role: ReferenceRole = "regional_detail"
    source_kind: ReferenceSourceKind = "user_supplied"
    image_rel_path: str
    source_filename: str
    source_sha256: str = ""
    width: int = 0
    height: int = 0
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ConsistencyWarning(BaseModel):
    """Structured warning raised when reference views may be inconsistent."""

    code: str
    severity: str = "warning"
    slots: list[ReferenceSlotType] = Field(default_factory=list)
    message: str


class ProjectMetadata(BaseModel):
    """Root metadata persisted atomically to project.json."""

    schema_version: int = 1
    project_id: str = Field(default_factory=lambda: new_id("prj"))
    name: str
    description: str = ""
    asset_category: AssetCategory = AssetCategory.PROP
    asset_tags: list[str] = Field(default_factory=list)
    processing_mode: ProcessingMode = ProcessingMode.QUICK
    max_budget_minutes: int = Field(default=5, ge=1, le=2880)
    max_refinement_iterations: int = Field(default=12, ge=1, le=500)
    candidate_count: int = Field(default=1, ge=1, le=16)
    texture_resolution: int = Field(default=2048, ge=256, le=8192)
    geometry_resolution: int = Field(default=256, ge=64, le=1024)
    max_polygon_count: int = Field(default=120000, ge=500, le=5000000)
    target_game_polygon_count: int = Field(default=12000, ge=200, le=500000)
    random_seed: int = 42
    agent_instructions: str = ""
    locked_regions: list[str] = Field(default_factory=list)
    references: list[ReferenceImageItem] = Field(default_factory=list)
    functional_references: list[FunctionalReferenceItem] = Field(default_factory=list)
    active_model_rel_path: str = ""
    active_blend_rel_path: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class MeshStats(BaseModel):
    """Quantitative geometry inspection summary."""

    source: str = "trimesh"
    object_count: int = 0
    vertex_count: int = 0
    edge_count: int = 0
    face_count: int = 0
    triangle_count: int = 0
    unique_vertex_count: int = 0
    unique_triangle_count: int = 0
    material_names: list[str] = Field(default_factory=list)
    object_names: list[str] = Field(default_factory=list)
    non_manifold_edges: int = 0
    disconnected_components: int = 0
    degenerate_faces: int = 0
    watertight: bool | None = None
    bounds_min: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    dimensions: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class CheckpointRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("chk"))
    label: str
    step_name: str = ""
    blend_path: str
    preview_glb_path: str = ""
    vertex_count: int = 0
    face_count: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


class OperationRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("op"))
    job_id: str = ""
    tool_name: str
    status: str  # ok, error, cancelled, paused
    duration_ms: float = 0.0
    summary: str = ""
    details_json: str = "{}"
    created_at: str = Field(default_factory=utc_now_iso)


class JobRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("job"))
    title: str
    status: str  # queued, running, paused, completed, cancelled, failed
    total_steps: int = 0
    completed_steps: int = 0
    current_step: str = ""
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ExportRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("exp"))
    export_format: str
    output_path: str
    file_size_bytes: int = 0
    vertex_count: int = 0
    face_count: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


class HardwareSnapshot(BaseModel):
    timestamp: str = Field(default_factory=utc_now_iso)
    cpu_percent: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0
    gpu_available: bool = False
    gpu_name: str = ""
    gpu_util_percent: float = 0.0
    gpu_temp_c: float | None = None
    vram_used_mb: float = 0.0
    vram_free_mb: float = 0.0
    vram_total_mb: float = 0.0


class BlenderInstallation(BaseModel):
    executable: str
    version: str
    source: str
    extra: dict[str, Any] = Field(default_factory=dict)


class GenerationJobState(str, Enum):
    """Exact Phase 2 local AI generation lifecycle states."""

    QUEUED = "queued"
    PREPARING_REFERENCES = "preparing_references"
    VALIDATING_ENVIRONMENT = "validating_environment"
    LOADING_MODEL = "loading_model"
    RUNNING_INFERENCE = "running_inference"
    EXTRACTING_GEOMETRY = "extracting_geometry"
    VALIDATING_MESH = "validating_mesh"
    IMPORTING_FORGE3D = "importing_forge3d"
    IMPORTING_BLENDER = "importing_blender"
    SAVING_CHECKPOINT = "saving_checkpoint"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class GenerationQualityPreset(str, Enum):
    DRAFT = "draft"
    STANDARD = "standard"
    BALANCED = "balanced"  # Backward-compatible alias for STANDARD
    HIGH = "high"
    MAXIMUM = "maximum"
    CUSTOM = "custom"


class BackgroundIsolationMode(str, Enum):
    AUTO = "auto"
    PRESERVE_ALPHA = "preserve_alpha"
    GRABCUT = "grabcut"


class GenerationRecord(BaseModel):
    """Persisted record for a single AI-generated geometry candidate."""

    id: str = Field(default_factory=lambda: new_id("gen"))
    job_id: str = ""
    backend_id: str = "hy3dgen_local"
    model_id: str = ""
    model_version: str = ""
    seed: int = 42
    candidate_index: int = 0
    views_used_json: str = "[]"
    params_json: str = "{}"
    raw_mesh_path: str = ""
    working_mesh_path: str = ""
    metadata_json_path: str = ""
    duration_seconds: float = 0.0
    inference_seconds: float = 0.0
    mesh_extraction_seconds: float = 0.0
    load_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    vertex_count: int = 0
    triangle_count: int = 0
    validation_json: str = "{}"
    created_at: str = Field(default_factory=utc_now_iso)
