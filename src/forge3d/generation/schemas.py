"""Pydantic schemas and official quality presets for local AI image-to-3D generation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from forge3d.core.models import (
    AssetCategory,
    BackgroundIsolationMode,
    GenerationQualityPreset,
)

# Grounded in Hunyuan3D-2mv official examples & 16 GB VRAM RTX 4070 Ti SUPER envelope.
# Updated with D13 Phase 2 controlled GPU benchmark measurements.
QUALITY_PRESETS: dict[GenerationQualityPreset, dict[str, int | float]] = {
    GenerationQualityPreset.DRAFT: {
        "num_inference_steps": 25,
        "guidance_scale": 5.0,
        "octree_resolution": 256,
        "num_chunks": 10000,
        "input_resolution": 512,
    },
    GenerationQualityPreset.STANDARD: {
        "num_inference_steps": 30,
        "guidance_scale": 5.0,
        "octree_resolution": 380,
        "num_chunks": 16000,
        "input_resolution": 512,
    },
    GenerationQualityPreset.BALANCED: {
        "num_inference_steps": 30,
        "guidance_scale": 5.0,
        "octree_resolution": 380,
        "num_chunks": 16000,
        "input_resolution": 512,
    },
    GenerationQualityPreset.HIGH: {
        "num_inference_steps": 50,
        "guidance_scale": 5.5,
        "octree_resolution": 512,
        "num_chunks": 8000,
        "input_resolution": 512,
    },
    GenerationQualityPreset.MAXIMUM: {
        "num_inference_steps": 75,
        "guidance_scale": 5.5,
        "octree_resolution": 640,
        "num_chunks": 6000,
        "input_resolution": 512,
    },
}


class GenerationParams(BaseModel):
    """Parameters passed to a generation backend (only real model-supported controls)."""

    backend_id: str = "hy3dgen_local"
    model_id: str = "hunyuan3d-2mv"
    asset_category: AssetCategory = AssetCategory.PROP
    input_mode: Literal["single", "multiview"] = "multiview"
    quality_preset: GenerationQualityPreset = GenerationQualityPreset.BALANCED
    seed: int = Field(default=42, ge=0, le=2147483647)
    candidate_count: int = Field(default=1, ge=1, le=8)
    num_inference_steps: int = Field(default=30, ge=5, le=120)
    guidance_scale: float = Field(default=5.0, ge=1.0, le=15.0)
    octree_resolution: int = Field(default=380, ge=128, le=768)
    num_chunks: int = Field(default=16000, ge=2000, le=120000)
    input_resolution: int = Field(default=512, ge=256, le=1024)
    background_mode: BackgroundIsolationMode = BackgroundIsolationMode.AUTO
    border_ratio: float = Field(default=0.15, ge=0.05, le=0.35)
    use_flashvdm_decoder: bool = False
    low_vram_offload: bool = False
    auto_unload_model: bool = False
    blender_target: Literal["viewport_only", "current_blender", "live_blender"] = "viewport_only"


class PreparedViewImage(BaseModel):
    """A preprocessed reference view prepared for inference."""

    backend_view_key: str  # "front", "left", "back", "right"
    source_slot: str
    source_filename: str
    input_rgba_path: str
    preview_rgb_path: str
    original_size: tuple[int, int]
    output_size: tuple[int, int]
    used_background_removal: bool = False


class RetainedReferenceInfo(BaseModel):
    """A reference image intentionally retained for future inspection/refinement."""

    source_slot: str
    source_filename: str
    reason: str


class PreparedReferenceBundle(BaseModel):
    """Complete view routing & processed inputs for a generation request."""

    model_id: str
    input_mode: Literal["single", "multiview"]
    used_views: dict[str, PreparedViewImage] = Field(default_factory=dict)
    retained_views: list[RetainedReferenceInfo] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def backend_image_paths(self) -> dict[str, str]:
        return {k: v.input_rgba_path for k, v in self.used_views.items()}


class GeometryValidationReport(BaseModel):
    """Non-destructive validation findings for an AI-generated raw or working mesh."""

    path: str
    valid: bool
    is_empty: bool = False
    vertex_count: int = 0
    face_count: int = 0
    triangle_count: int = 0
    invalid_vertex_count: int = 0
    degenerate_face_count: int = 0
    disconnected_components: int = 0
    non_manifold_edge_count: int = 0
    winding_consistent: bool | None = None
    watertight: bool | None = None
    bounds_min: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    dimensions: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    issues: list[str] = Field(default_factory=list)


class CandidateResult(BaseModel):
    """Result record for one generated candidate."""

    generation_id: str
    candidate_index: int
    seed: int
    raw_mesh_path: str
    metadata_json_path: str
    duration_seconds: float
    inference_seconds: float = 0.0
    mesh_extraction_seconds: float = 0.0
    load_seconds: float
    peak_vram_mb: float
    validation: GeometryValidationReport


class GenerationJobResult(BaseModel):
    """Final aggregate output from a GenerationJobWorker run."""

    job_id: str
    ok: bool
    cancelled: bool = False
    error_code: str = ""
    message: str = ""
    candidates: list[CandidateResult] = Field(default_factory=list)
    used_views: list[str] = Field(default_factory=list)
    retained_views: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    peak_vram_mb: float = 0.0
