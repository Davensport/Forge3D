"""Minimal reusable interface for future isolated R2 AI texturing workers.

Zero model imports, zero downloads, zero worker venv creation during R1.
Coordinates strictly through `GpuResourceManager` ("texture" slot) and follows
the exact authenticated loopback security contract of `worker_server.py`:
  - Bind strictly to 127.0.0.1 ephemeral port (port=0)
  - 256-bit per-session random HMAC token verified via hmac.compare_digest
  - FORGE3D_STRICT_OFFLINE=1, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1
  - FORGE3D_PARENT_PID watchdog preventing orphaned VRAM leaks
  - Per-worker pinned Python environment (3.10 / 3.11 / 3.13 per Decision D4)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from forge3d.hardware.gpu_manager import GpuResourceManager

TextureAiCapability = Literal[
    "per_view_delight",
    "intrinsic_lighting_decomp",
    "intrinsic_material_estimate",
    "multiview_image_synthesis",
    "mesh_conditioned_texture_paint",
    "uv_seam_inpaint",
]


class IsolatedTextureWorkerSpec(BaseModel):
    """Configuration contract for spawning an isolated R2 AI texturing worker process."""

    worker_id: str = Field(min_length=1)
    backend_id: str = Field(min_length=1)
    python_executable: str = Field(min_length=1)
    python_version_hint: str = "3.11"
    capabilities: list[TextureAiCapability] = Field(default_factory=list)
    model_dir: str = ""
    estimated_vram_mb: float = Field(default=6000.0, gt=0.0)
    estimated_ram_mb: float = Field(default=10000.0, gt=0.0)
    license_id: str = ""
    commercial_notes: str = ""
    regional_restrictions: list[str] = Field(default_factory=list)
    requires_cuda_extension_build: bool = False
    strict_offline: bool = True
    bind_host: Literal["127.0.0.1"] = "127.0.0.1"


class DelightRequest(BaseModel):
    input_image_path: str = Field(min_length=1)
    output_albedo_path: str = Field(min_length=1)
    output_shading_path: str = ""
    output_residual_path: str = ""
    denoising_steps: int = Field(default=4, ge=1, le=50)
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    seed: int = 42


class DelightResponse(BaseModel):
    ok: bool = False
    albedo_path: str = ""
    shading_path: str = ""
    residual_path: str = ""
    elapsed_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    error: str = ""


class MaterialEstimateRequest(BaseModel):
    input_image_path: str = Field(min_length=1)
    output_albedo_path: str = Field(min_length=1)
    output_roughness_path: str = Field(min_length=1)
    output_metallic_path: str = Field(min_length=1)
    denoising_steps: int = Field(default=4, ge=1, le=50)
    seed: int = 42


class MaterialEstimateResponse(BaseModel):
    ok: bool = False
    albedo_path: str = ""
    roughness_path: str = ""
    metallic_path: str = ""
    elapsed_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    error: str = ""


class MultiviewSynthRequest(BaseModel):
    master_reference_path: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    normal_condition_paths: dict[str, str] = Field(default_factory=dict)
    position_condition_paths: dict[str, str] = Field(default_factory=dict)
    prompt: str = ""
    negative_prompt: str = ""
    views: list[str] = Field(default_factory=lambda: ["front", "back", "left", "right"])
    resolution: int = Field(default=768, ge=256, le=1024)
    guidance_scale: float = Field(default=3.0, ge=0.5, le=15.0)
    num_inference_steps: int = Field(default=30, ge=4, le=100)
    seed: int = 42


class MultiviewSynthResponse(BaseModel):
    ok: bool = False
    view_image_paths: dict[str, str] = Field(default_factory=dict)
    provenance_label: str = "ai_synthesized"
    elapsed_seconds: float = 0.0
    peak_vram_mb: float = 0.0
    error: str = ""


class TextureAiBackendAdapter(ABC):
    """Abstract adapter enforcing GpuResourceManager coordination for future R2 AI workers."""

    def __init__(self, spec: IsolatedTextureWorkerSpec, gpu_manager: GpuResourceManager) -> None:
        self.spec = spec
        self.gpu_manager = gpu_manager
        self._loaded = False
        self.gpu_manager.register_unload_hook("texture", self.unload)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def acquire_gpu_slot(self) -> tuple[bool, str, list[str]]:
        """Ensure peer heavy models (generation/vision) are unloaded before allocating VRAM."""
        return self.gpu_manager.ensure_capacity_for(
            "texture",
            required_vram_mb=self.spec.estimated_vram_mb,
            prefer_sequential=True,
        )

    def mark_slot_loaded(self, measured_vram_mb: float = 0.0) -> None:
        self._loaded = True
        self.gpu_manager.mark_loaded(
            "texture",
            model_id=self.spec.worker_id,
            backend_id=self.spec.backend_id,
            estimated_vram_mb=self.spec.estimated_vram_mb,
            measured_vram_mb=measured_vram_mb,
        )

    def mark_slot_unloaded(self) -> None:
        self._loaded = False
        self.gpu_manager.mark_unloaded("texture")

    def handle_cuda_oom(self) -> str:
        """Delegate OOM recovery to GpuResourceManager (never silently switches models)."""
        self._loaded = False
        return self.gpu_manager.handle_oom("texture")

    def offline_worker_env(self, ipc_token: str, parent_pid: int) -> dict[str, str]:
        """Standard strict-offline environment variables matching worker_server.py."""
        return {
            "FORGE3D_STRICT_OFFLINE": "1" if self.spec.strict_offline else "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "FORGE3D_IPC_TOKEN": ipc_token,
            "FORGE3D_PARENT_PID": str(int(parent_pid)),
        }

    def validate_model_dir(self) -> bool:
        return bool(self.spec.model_dir) and Path(self.spec.model_dir).exists()

    @abstractmethod
    def load(self) -> dict[str, Any]:
        """Start isolated worker and load model weights into VRAM."""

    @abstractmethod
    def unload(self) -> dict[str, Any]:
        """Release model weights and terminate/idle the isolated worker."""

    def delight(self, request: DelightRequest) -> DelightResponse:
        raise NotImplementedError(f"{self.spec.backend_id} does not implement delight().")

    def estimate_materials(self, request: MaterialEstimateRequest) -> MaterialEstimateResponse:
        raise NotImplementedError(f"{self.spec.backend_id} does not implement estimate_materials().")

    def synthesize_multiview(self, request: MultiviewSynthRequest) -> MultiviewSynthResponse:
        raise NotImplementedError(f"{self.spec.backend_id} does not implement synthesize_multiview().")
