"""Persistent application settings using Pydantic v2 with atomic writes."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def get_app_data_dir() -> Path:
    """Return the Forge3D configuration/log directory (overridable for tests)."""
    override = os.environ.get("FORGE3D_CONFIG_DIR")
    if override:
        base = Path(override)
    else:
        appdata = os.environ.get("APPDATA")
        base = (Path(appdata) / "Forge3D") if appdata else (Path.home() / ".forge3d")
    base.mkdir(parents=True, exist_ok=True)
    return base


def is_isolated_config_dir() -> bool:
    """Return True when FORGE3D_CONFIG_DIR redirects config/logs away from user APPDATA."""
    return bool(os.environ.get("FORGE3D_CONFIG_DIR"))


def get_settings_path() -> Path:
    return get_app_data_dir() / "settings.json"


def atomic_write_text(target: Path, content: str, keep_backup: bool = True) -> None:
    """Write text atomically to target path via temp file + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    if keep_backup and target.exists():
        bak_path = target.with_suffix(target.suffix + ".bak")
        try:
            os.replace(target, bak_path)
        except OSError:
            pass
    os.replace(tmp_path, target)


class AppSettings(BaseModel):
    """User-configurable desktop application settings."""

    default_projects_dir: str = Field(default=r"H:\Forge3D\Projects")
    default_export_dir: str = Field(default=r"H:\Blender Assets")
    models_dir: str = Field(default=r"H:\Forge3D\Models")
    blender_executable: str = Field(default="")
    ai_worker_python: str = Field(default="")
    default_generation_backend: str = Field(default="hy3dgen_local")
    default_generation_model: str = Field(default="hunyuan3d-2mv")
    auto_unload_ai_model: bool = Field(default=False)
    low_vram_cpu_offload: bool = Field(default=False)
    checkpoint_retention_count: int = Field(default=20, ge=2, le=200)
    preferred_blender_mode: Literal["live", "background"] = Field(default="background")
    gpu_vram_budget_mb: int = Field(default=14500, ge=2048, le=131072)
    gpu_vram_reserve_mb: int = Field(default=2048, ge=512, le=16384)
    vision_backend_type: Literal["llamacpp_local", "transformers_vision_local", "external_openai_local"] = Field(
        default="llamacpp_local"
    )
    default_vision_model: str = Field(default="qwen3-vl-8b-gguf-q8")
    auto_unload_vision_model: bool = Field(default=False)
    llama_server_path: str = Field(default="")
    external_vision_endpoint: str = Field(default="http://127.0.0.1:8081/v1")
    external_vision_model: str = Field(default="local/qwen4")
    vision_worker_python: str = Field(default="")
    auto_checkpoint_steps: bool = Field(default=True)
    # Milestone 4D resource & refinement governance
    render_worker_max_rss_mb: int = Field(default=1800, ge=512, le=16384)
    render_worker_max_jobs: int = Field(default=24, ge=4, le=500)
    render_worker_idle_timeout_s: float = Field(default=300.0, ge=30.0, le=3600.0)
    refinement_default_approval_mode: Literal[
        "suggest_only",
        "approve_each",
        "supervised_auto_safe",
        "bounded_auto_verified",
    ] = Field(default="suggest_only")
    refinement_max_disk_mb: int = Field(default=1024, ge=128, le=16384)
    # Phase 5A texturing & external validation config
    godot_executable: str = Field(default="")
    default_texture_resolution: int = Field(default=2048, ge=512, le=4096)
    prefer_cycles_gpu: bool = Field(default=True)
    window_geometry_b64: str = Field(default="")
    window_state_b64: str = Field(default="")
    recent_projects: list[str] = Field(default_factory=list)

    def resolve_godot_executable(self) -> Path | None:
        """Return configured Godot executable path if present on disk (never auto-installs)."""
        raw = self.godot_executable.strip()
        if not raw:
            return None
        p = Path(raw)
        return p if p.exists() and p.is_file() else None

    def resolve_ai_worker_python(self) -> Path:
        """Return configured AI worker python executable or default <repo>/.venv-ai/Scripts/python.exe."""
        if self.ai_worker_python.strip():
            return Path(self.ai_worker_python.strip())
        repo_root = Path(__file__).resolve().parents[3]
        return repo_root / ".venv-ai" / "Scripts" / "python.exe"

    def resolve_vision_worker_python(self) -> Path:
        """Return configured vision worker python executable or default <repo>/.venv-vision/Scripts/python.exe."""
        if self.vision_worker_python.strip():
            return Path(self.vision_worker_python.strip())
        repo_root = Path(__file__).resolve().parents[3]
        return repo_root / ".venv-vision" / "Scripts" / "python.exe"

    def add_recent_project(self, project_dir: str, limit: int = 12) -> None:
        norm = str(Path(project_dir).resolve())
        existing = [p for p in self.recent_projects if str(Path(p).resolve()) != norm]
        self.recent_projects = [norm, *existing][:limit]

    @classmethod
    def load(cls, path: Path | None = None) -> "AppSettings":
        target = path or get_settings_path()
        candidates = [target, target.with_suffix(target.suffix + ".bak")]
        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                return cls.model_validate(raw)
            except Exception as exc:
                logger.warning("Failed to load settings from %s: %s", candidate, exc)
        return cls()

    def save(self, path: Path | None = None) -> Path:
        target = path or get_settings_path()
        payload = json.dumps(self.model_dump(mode="json"), indent=2)
        atomic_write_text(target, payload, keep_backup=True)
        return target
