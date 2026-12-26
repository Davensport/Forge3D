"""Researched local image-to-3D backend catalog for the Model Manager view."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class LocalModelEntry(BaseModel):
    model_id: str
    display_name: str
    provider: str
    repository: str
    supported_views: list[str]
    supports_texturing: bool
    estimated_download_gb: float
    estimated_vram_gb: float
    license_name: str
    license_notes: str
    windows_compatibility: str
    phase_available: str = "Phase 2"
    relative_subdir: str
    installed: bool = False
    disk_usage_gb: float = 0.0
    notes: str = ""
    tags: list[str] = Field(default_factory=list)


def get_model_catalog(models_dir: Path | None = None, gpu_vram_gb: float = 16.0) -> list[LocalModelEntry]:
    """Return the researched local AI backend catalog checked against models_dir."""
    entries = [
        LocalModelEntry(
            model_id="hunyuan3d-2mv",
            display_name="Tencent Hunyuan3D 2mv (Shape)",
            provider="Tencent Hunyuan",
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            supported_views=["front", "back", "left", "right"],
            supports_texturing=False,
            estimated_download_gb=5.8,
            estimated_vram_gb=8.0,
            license_name="Tencent Hunyuan 3D Community License",
            license_notes="Check regional restrictions before commercial deployment.",
            windows_compatibility="Supported (native Python or ComfyUI-Hunyuan3DWrapper)",
            relative_subdir="hunyuan3d-2mv",
            notes="Primary Phase 2 multiview geometry candidate. Requires alpha-masked transparent PNGs.",
            tags=["multiview", "geometry", "recommended"],
        ),
        LocalModelEntry(
            model_id="hunyuan3d-2-shape",
            display_name="Tencent Hunyuan3D 2 (DiT Shape)",
            provider="Tencent Hunyuan",
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            supported_views=["front"],
            supports_texturing=False,
            estimated_download_gb=5.2,
            estimated_vram_gb=6.5,
            license_name="Tencent Hunyuan 3D Community License",
            license_notes="Check regional restrictions before commercial deployment.",
            windows_compatibility="Supported",
            relative_subdir="hunyuan3d-2-shape",
            notes="Single-image geometry generator; pairs well with split-stage texturing on 16 GB VRAM.",
            tags=["single-image", "geometry"],
        ),
        LocalModelEntry(
            model_id="hunyuan3d-paint",
            display_name="Tencent Hunyuan3D-Paint (Texture)",
            provider="Tencent Hunyuan",
            repository="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
            supported_views=["front", "back", "left", "right"],
            supports_texturing=True,
            estimated_download_gb=7.5,
            estimated_vram_gb=14.0,
            license_name="Tencent Hunyuan 3D Community License",
            license_notes="Check regional restrictions before commercial deployment.",
            windows_compatibility="Requires custom rasterizer build (MSVC + CUDA)",
            phase_available="Phase 5",
            relative_subdir="hunyuan3d-paint",
            notes="Must run split-stage after unloading the shape model to fit within 16 GB VRAM.",
            tags=["texturing", "split-stage"],
        ),
        LocalModelEntry(
            model_id="triposg",
            display_name="TripoSG (1.5B Rectified Flow)",
            provider="VAST AI Research",
            repository="https://github.com/VAST-AI-Research/TripoSG",
            supported_views=["front"],
            supports_texturing=False,
            estimated_download_gb=3.8,
            estimated_vram_gb=8.0,
            license_name="MIT",
            license_notes="Permissive open-source license.",
            windows_compatibility="Supported (native or ComfyUI-TripoSG)",
            relative_subdir="triposg",
            notes="Lightweight and fast single-image mesh generator with comfortable VRAM headroom.",
            tags=["single-image", "fast", "mit"],
        ),
        LocalModelEntry(
            model_id="step1x-3d",
            display_name="Step1X-3D (1.3B Hybrid VAE-DiT)",
            provider="StepFun AI",
            repository="https://github.com/stepfun-ai/Step1X-3D",
            supported_views=["front"],
            supports_texturing=True,
            estimated_download_gb=9.2,
            estimated_vram_gb=15.0,
            license_name="Apache 2.0",
            license_notes="Permissive commercial-friendly license.",
            windows_compatibility="Geometry supported; texture stage tighter on 16 GB",
            relative_subdir="step1x-3d",
            notes="Strong commercial-friendly alternative with SDXL-based texture pipeline.",
            tags=["single-image", "apache-2.0"],
        ),
        LocalModelEntry(
            model_id="trellis-v1",
            display_name="Microsoft TRELLIS (v1)",
            provider="Microsoft",
            repository="https://github.com/microsoft/TRELLIS",
            supported_views=["front"],
            supports_texturing=True,
            estimated_download_gb=6.5,
            estimated_vram_gb=16.0,
            license_name="MIT (verify nvdiffrast dependency terms)",
            license_notes="Core model is MIT; optional CUDA rasterizer deps have separate licenses.",
            windows_compatibility="Recommended via WSL2 for CUDA extensions",
            relative_subdir="trellis-v1",
            notes="High-fidelity shape + texture at 16 GB VRAM. TRELLIS.2 requires 24 GB+.",
            tags=["single-image", "wsl2-preferred"],
        ),
        LocalModelEntry(
            model_id="comfyui-local",
            display_name="ComfyUI Local Inference Server",
            provider="ComfyUI Community",
            repository="https://github.com/comfyanonymous/ComfyUI",
            supported_views=["front", "back", "left", "right"],
            supports_texturing=True,
            estimated_download_gb=2.5,
            estimated_vram_gb=8.0,
            license_name="GPL-3.0",
            license_notes="Local HTTP/WebSocket host; model licenses apply individually.",
            windows_compatibility="Windows Portable fully supported",
            relative_subdir="comfyui",
            notes="Optional isolated inference backend keeping PyTorch/CUDA separate from Forge3D.",
            tags=["backend-host", "optional"],
        ),
    ]

    for entry in entries:
        if models_dir:
            target = models_dir / entry.relative_subdir
            if target.exists() and any(target.iterdir()):
                entry.installed = True
                total_bytes = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
                entry.disk_usage_gb = round(total_bytes / (1024**3), 2)
        if gpu_vram_gb >= entry.estimated_vram_gb + 1.5:
            entry.tags.append("fits-vram")
        elif gpu_vram_gb >= entry.estimated_vram_gb:
            entry.tags.append("tight-vram")
        else:
            entry.tags.append("exceeds-vram")

    return entries
