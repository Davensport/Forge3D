"""Tests for Phase 2 reference preprocessing, mesh validation, job lifecycle, cancellation, and AI worker recovery."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest
import trimesh
from PIL import Image, ImageDraw

from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    BackgroundIsolationMode,
    GenerationJobState,
    ReferenceSlotType,
)
from forge3d.generation.backends.base import (
    GenerationBackendAdapter,
    GenerationCancelledError,
    GenerationOOMError,
    ProgressEventFn,
)
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.generation.job_runner import GenerationJobWorker
from forge3d.generation.preprocessor import prepare_references_for_generation, route_references_preview
from forge3d.generation.schemas import GenerationParams, PreparedReferenceBundle
from forge3d.generation.validator import create_optional_cleaned_copy, validate_generated_mesh
from forge3d.models.catalog import LocalModelEntry, get_model_entry
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file


class _MockTestBackend(GenerationBackendAdapter):
    """Test-only deterministic backend for verifying job runner lifecycle (NEVER used in production UI)."""

    backend_id = "mock_test"
    display_name = "Mock Test Backend"

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self._cancel = threading.Event()
        self._loaded = ""
        self.last_image_keys: list[str] = []

    def env_info(self) -> dict[str, Any]:
        return {"cuda_available": True, "gpu_name": "MockGPU", "torch_version": "test", "vram_free_mb": 12000.0}

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        return bool(self._loaded) and (model_id is None or self._loaded == model_id)

    def loaded_model_id(self) -> str:
        return self._loaded

    def load_model(self, entry: LocalModelEntry, models_dir: Path, low_vram_offload: bool = False) -> dict[str, Any]:
        self._loaded = entry.model_id
        return {"already_loaded": False, "load_seconds": 0.01, "vram_allocated_mb": 100.0, "peak_vram_mb": 120.0}

    def unload_model(self) -> dict[str, Any]:
        self._loaded = ""
        return {"unloaded": True}

    def request_cancel(self) -> None:
        self._cancel.set()

    def shutdown(self) -> None:
        self._loaded = ""

    def generate_candidate(
        self,
        entry: LocalModelEntry,
        references: PreparedReferenceBundle,
        params: GenerationParams,
        seed: int,
        output_glb_path: Path,
        event_cb: ProgressEventFn | None = None,
    ) -> dict[str, Any]:
        self.last_image_keys = list(references.used_views.keys())
        if self.mode == "oom":
            raise GenerationOOMError("Simulated CUDA OOM")
        for step in range(params.num_inference_steps):
            if self._cancel.is_set():
                raise GenerationCancelledError("Cancelled in mock test")
            if event_cb:
                event_cb({"stage": "running_inference", "step": step + 1, "total_steps": params.num_inference_steps, "vram_allocated_mb": 512.0, "peak_vram_mb": 768.0, "message": f"step {step + 1}"})
            if self.mode == "slow":
                time.sleep(0.05)
        if self.mode == "invalid_nan":
            bad = trimesh.Trimesh(vertices=np.array([[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]]), faces=np.array([[0, 1, 2]]), process=False)
            bad.export(str(output_glb_path))
        elif self.mode == "empty":
            output_glb_path.write_bytes(b"")
        else:
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
            mesh.export(str(output_glb_path))
        return {"duration_seconds": 0.05, "peak_vram_mb": 768.0}


def _make_rect_ref(path: Path, w: int, h: int, color: tuple[int, int, int]) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((int(w * 0.2), int(h * 0.1), int(w * 0.8), int(h * 0.9)), fill=(*color, 255))
    img.save(path)


def test_multiview_preprocessing_preserves_aspect_and_routes_views(tmp_path: Path) -> None:
    entry = get_model_entry("hunyuan3d-2mv")
    assert entry is not None

    proj = ProjectManager.create(tmp_path, "MVPrep")
    try:
        # Non-square tall front image -> must NOT stretch
        p_front = tmp_path / "front.png"
        p_back = tmp_path / "back.png"
        p_left = tmp_path / "left.png"
        p_right = tmp_path / "right.png"
        p_detail = tmp_path / "detail.png"
        _make_rect_ref(p_front, 200, 600, (30, 120, 220))
        _make_rect_ref(p_back, 300, 300, (220, 60, 60))
        _make_rect_ref(p_left, 300, 300, (40, 200, 130))
        _make_rect_ref(p_right, 300, 300, (230, 160, 40))
        _make_rect_ref(p_detail, 256, 256, (180, 180, 180))

        import_reference_file(proj, ReferenceSlotType.FRONT, p_front)
        import_reference_file(proj, ReferenceSlotType.DETAIL, p_detail)

        # 1. Front only
        b1 = prepare_references_for_generation(proj, entry, "multiview", BackgroundIsolationMode.PRESERVE_ALPHA, 0.15, tmp_path / "p1")
        assert list(b1.used_views.keys()) == ["front"]
        assert len(b1.retained_views) == 1 and b1.retained_views[0].source_slot == "detail"

        # Verify aspect ratio preserved in 512x512 RGBA output (tall foreground stays narrower than tall!)
        arr = np.array(Image.open(b1.used_views["front"].input_rgba_path))
        assert arr.shape == (512, 512, 4)
        ys, xs = np.nonzero(arr[..., 3] > 128)
        fg_h = ys.max() - ys.min()
        fg_w = xs.max() - xs.min()
        assert fg_h > fg_w * 2.5

        # 2. Front + Back
        import_reference_file(proj, ReferenceSlotType.BACK, p_back)
        used2, ret2, _ = route_references_preview(proj.metadata.references, entry, "multiview")
        assert list(used2.keys()) == ["front", "back"]
        assert len(ret2) == 1

        # 3. Single mode retains Back
        used_s, ret_s, _ = route_references_preview(proj.metadata.references, entry, "single")
        assert list(used_s.keys()) == ["front"]
        assert len(ret_s) == 2

        # 4. Front + Back + Left
        import_reference_file(proj, ReferenceSlotType.LEFT, p_left)
        used3, _, _ = route_references_preview(proj.metadata.references, entry, "multiview")
        assert list(used3.keys()) == ["front", "left", "back"]

        # 5. All 4 views
        import_reference_file(proj, ReferenceSlotType.RIGHT, p_right)
        used4, ret4, _ = route_references_preview(proj.metadata.references, entry, "multiview")
        assert list(used4.keys()) == ["front", "left", "back", "right"]
        assert len(ret4) == 1
    finally:
        proj.close()


def test_mesh_validator_and_nondestructive_cleanup(tmp_path: Path) -> None:
    main = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    floater = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    floater.apply_translation((1.5, 0.0, 0.0))
    combined = trimesh.util.concatenate([main, floater])
    raw = tmp_path / "raw.glb"
    clean = tmp_path / "clean.glb"
    combined.export(str(raw))
    raw_bytes = raw.read_bytes()

    report = validate_generated_mesh(raw)
    assert report.valid is True
    assert report.disconnected_components == 2

    clean_report = create_optional_cleaned_copy(raw, clean, min_component_ratio=0.05)
    assert clean_report.valid is True
    assert clean_report.disconnected_components == 1
    assert raw.read_bytes() == raw_bytes  # Raw mesh untouched

    empty_file = tmp_path / "empty.glb"
    empty_file.write_bytes(b"")
    assert validate_generated_mesh(empty_file).valid is False


def test_job_runner_lifecycle_cancel_oom_and_invalid_output(tmp_path: Path) -> None:
    entry = get_model_entry("hunyuan3d-2mv")
    assert entry is not None
    proj = ProjectManager.create(tmp_path, "JobRunnerTest")
    p_front = tmp_path / "f.png"
    _make_rect_ref(p_front, 256, 256, (50, 150, 130))
    import_reference_file(proj, ReferenceSlotType.FRONT, p_front)

    try:
        # 1. Success run + SQLite record + auto-unload
        backend = _MockTestBackend("ok")
        states: list[str] = []
        results = []
        params = GenerationParams(num_inference_steps=5, auto_unload_model=True)
        w = GenerationJobWorker(backend, entry, tmp_path / "models", proj, params)
        w.state_changed.connect(lambda st, _m: states.append(st))
        w.finished_job.connect(results.append)
        w.run()
        assert results and results[0].ok is True
        assert GenerationJobState.COMPLETED.value in states
        assert GenerationJobState.VALIDATING_MESH.value in states
        assert backend.is_model_loaded() is False
        assert len(proj.db.list_generations()) == 1

        # 2. OOM handling (does NOT switch models)
        oom_be = _MockTestBackend("oom")
        oom_res = []
        w_oom = GenerationJobWorker(oom_be, entry, tmp_path / "models", proj, GenerationParams(num_inference_steps=5))
        w_oom.finished_job.connect(oom_res.append)
        w_oom.run()
        assert oom_res and oom_res[0].ok is False and oom_res[0].error_code == "CUDA_OOM"
        assert "will NOT silently switch models" in oom_res[0].message

        # 3. Empty/invalid mesh rejected
        bad_be = _MockTestBackend("empty")
        bad_res = []
        w_bad = GenerationJobWorker(bad_be, entry, tmp_path / "models", proj, GenerationParams(num_inference_steps=5))
        w_bad.finished_job.connect(bad_res.append)
        w_bad.run()
        assert bad_res and bad_res[0].ok is False

        # 4. Cancellation mid-run
        slow_be = _MockTestBackend("slow")
        canc_res = []
        w_c = GenerationJobWorker(slow_be, entry, tmp_path / "models", proj, GenerationParams(num_inference_steps=20))
        w_c.finished_job.connect(canc_res.append)
        threading.Timer(0.12, w_c.cancel).start()
        w_c.run()
        assert canc_res and canc_res[0].cancelled is True
    finally:
        proj.close()


def test_real_ai_worker_auth_missing_model_and_crash_recovery(tmp_path: Path) -> None:
    ai_py = AppSettings().resolve_ai_worker_python()
    if not ai_py.exists():
        pytest.skip(".venv-ai not yet created.")

    backend = Hunyuan3DLocalBackend(ai_py)
    entry = get_model_entry("hunyuan3d-2mv")
    assert entry is not None

    try:
        info = backend.env_info()
        assert info["cuda_available"] is True
        assert info["hy3dgen_available"] is True
        pid1 = backend.owned_pid
        assert pid1 is not None

        # Wrong token MUST be rejected
        with pytest.raises(RuntimeError, match="token"):
            backend._request_once("ping", token_override="wrong_token")

        # Missing model files fail gracefully without crashing worker
        with pytest.raises(RuntimeError, match="not found"):
            backend.load_model(entry, tmp_path / "empty_models")

        # Simulate unexpected worker kill and verify automatic restart recovery
        psutil.Process(pid1).kill()
        psutil.Process(pid1).wait(timeout=5)
        info2 = backend.env_info()
        assert info2["cuda_available"] is True
        assert backend.owned_pid != pid1
    finally:
        backend.shutdown()
        assert backend.owned_pid is None
