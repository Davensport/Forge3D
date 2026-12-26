"""Abstract backend adapter interface decoupling UI/jobs from concrete AI models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from forge3d.generation.schemas import GenerationParams, PreparedReferenceBundle
from forge3d.models.catalog import LocalModelEntry


ProgressEventFn = Callable[[dict[str, Any]], None]


class GenerationCancelledError(RuntimeError):
    """Raised when a generation job is cancelled by the user."""


class GenerationOOMError(RuntimeError):
    """Raised on CUDA out-of-memory error (never triggers silent model switching)."""


class GenerationBackendAdapter(ABC):
    """Interchangeable adapter contract for local image-to-3D backends."""

    backend_id: str = "abstract"
    display_name: str = "Abstract Backend"

    @abstractmethod
    def env_info(self) -> dict[str, Any]:
        """Return backend environment/GPU/VRAM readiness info."""

    @abstractmethod
    def is_model_loaded(self, model_id: str | None = None) -> bool:
        """Return True if a model (or specific model_id) is currently loaded in VRAM."""

    @abstractmethod
    def loaded_model_id(self) -> str:
        """Return currently loaded model_id, or empty string."""

    @abstractmethod
    def load_model(self, entry: LocalModelEntry, models_dir: Path, low_vram_offload: bool = False) -> dict[str, Any]:
        """Load the specified local model into GPU memory."""

    @abstractmethod
    def unload_model(self) -> dict[str, Any]:
        """Unload model weights and release VRAM."""

    @abstractmethod
    def generate_candidate(
        self,
        entry: LocalModelEntry,
        references: PreparedReferenceBundle,
        params: GenerationParams,
        seed: int,
        output_glb_path: Path,
        event_cb: ProgressEventFn | None = None,
    ) -> dict[str, Any]:
        """Generate a single untextured geometry GLB candidate."""

    @abstractmethod
    def request_cancel(self) -> None:
        """Signal immediate cancellation at the next safe step boundary."""

    @abstractmethod
    def shutdown(self) -> None:
        """Gracefully terminate backend resources/subprocesses."""

    def emergency_stop(self) -> int:
        """Force-stop only Forge3D-owned backend worker processes."""
        self.shutdown()
        return 0
