"""Regression tests for Phase 2.1 freeze root cause, watchdog, recovery, and clean Blender startup."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import (
    BackgroundIsolationMode,
    BlenderMode,
    GenerationQualityPreset,
    JobRecord,
    ReferenceSlotType,
)
from forge3d.diagnostics.watchdog import GuiResponsivenessWatchdog
from forge3d.generation.backends.base import GenerationBackendAdapter
from forge3d.generation.job_runner import GenerationJobWorker
from forge3d.generation.schemas import GenerationParams, PreparedReferenceBundle
from forge3d.models.catalog import get_model_entry
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.references.processor import import_reference_file
from forge3d.viewport.mesh_loader import load_model_file


def test_fast_vectorized_mesh_loader_no_scipy_fallback(tmp_path: Path, caplog) -> None:
    """High-poly mesh load must complete rapidly via O(F) NumPy normals with zero SciPy fallback."""
    # ~120k-triangle smooth sphere (subdivisions=7 -> 163,840? use 6 -> 81,920; combine 2 -> 163,840 tris)
    s1 = trimesh.creation.icosphere(subdivisions=6, radius=0.45)
    s2 = trimesh.creation.icosphere(subdivisions=6, radius=0.25)
    s2.apply_translation([0.8, 0.0, 0.0])
    combined = trimesh.util.concatenate([s1, s2])
    glb = tmp_path / "dense_160k.glb"
    combined.export(str(glb))

    caplog.set_level(logging.WARNING)
    t0 = time.perf_counter()
    loaded = load_model_file(glb)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"Mesh loader took too long: {elapsed:.2f}s"
    assert loaded.stats.triangle_count == len(combined.faces)
    assert loaded.stats.disconnected_components == 2
    assert not any("unable to use sparse matrix" in r.message for r in caplog.records)
    for sm in loaded.submeshes:
        norms = np.linalg.norm(sm.normals, axis=1)
        assert np.isfinite(sm.normals).all()
        assert np.all(norms > 0.99)


def test_gui_responsiveness_watchdog_detects_stall_and_dumps_stacks(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    dump_log = tmp_path / "freeze.log"
    wd = GuiResponsivenessWatchdog(interval_ms=40, freeze_threshold_s=0.20, log_path=dump_log)
    wd.start()
    try:
        t_end = time.monotonic() + 0.12
        while time.monotonic() < t_end:
            app.processEvents()
            time.sleep(0.01)
        # Deliberately stall main thread past 0.20s threshold
        time.sleep(0.35)
        app.processEvents()
        time.sleep(0.05)
        app.processEvents()
        snap = wd.snapshot()
        assert snap["freeze_dump_count"] >= 1
        assert snap["max_stall_ms"] >= 200.0
        assert dump_log.exists()
        txt = dump_log.read_text(encoding="utf-8")
        assert "MainThread" in txt
        assert "GUI FREEZE WATCHDOG DUMP" in txt
    finally:
        wd.stop()


class _FakeOkBackend(GenerationBackendAdapter):
    backend_id = "fake_ok"
    display_name = "Fake OK"

    def env_info(self) -> dict:
        return {"cuda_available": True, "gpu_name": "TestGPU", "torch_version": "0.0", "vram_free_mb": 12000.0}

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        return True

    def loaded_model_id(self) -> str:
        return "hunyuan3d-2mv"

    def load_model(self, entry, models_dir: Path, low_vram_offload: bool = False) -> dict:
        return {"load_seconds": 0.01, "vram_allocated_mb": 100.0, "peak_vram_mb": 100.0}

    def unload_model(self) -> dict:
        return {"unloaded": True}

    def generate_candidate(self, entry, references: PreparedReferenceBundle, params: GenerationParams, seed: int, output_glb_path: Path, event_cb=None) -> dict:
        output_glb_path.parent.mkdir(parents=True, exist_ok=True)
        mesh = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
        mesh.export(str(output_glb_path))
        return {
            "output_glb_path": str(output_glb_path),
            "duration_seconds": 0.1,
            "inference_seconds": 0.05,
            "mesh_extraction_seconds": 0.05,
            "peak_vram_mb": 200.0,
        }

    def request_cancel(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def emergency_stop(self) -> int:
        return 0


class _FailingBlenderBridge:
    is_connected = True
    mode = BlenderMode.LIVE

    def execute_tool(self, *_args, **_kwargs):
        raise RuntimeError("Simulated Blender IPC failure")

    def save_checkpoint(self, *_args, **_kwargs):
        raise RuntimeError("Simulated checkpoint failure")


def test_raw_mesh_preserved_when_blender_import_fails(tmp_path: Path) -> None:
    from PIL import Image
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    proj = ProjectManager.create(tmp_path / "proj", "FailBlenderTest")
    try:
        img = tmp_path / "front.png"
        arr = np.zeros((128, 128, 4), dtype=np.uint8)
        arr[24:104, 32:96] = (80, 160, 220, 255)
        Image.fromarray(arr, mode="RGBA").save(img)
        import_reference_file(proj, ReferenceSlotType.FRONT, img)

        entry = get_model_entry("hunyuan3d-2mv")
        assert entry is not None
        params = GenerationParams(
            input_mode="single",
            quality_preset=GenerationQualityPreset.DRAFT,
            num_inference_steps=5,
            octree_resolution=128,
            background_mode=BackgroundIsolationMode.PRESERVE_ALPHA,
            blender_target="live_blender",
        )
        worker = GenerationJobWorker(
            backend=_FakeOkBackend(),
            model_entry=entry,
            models_dir=tmp_path / "Models",
            project=proj,
            params=params,
            blender_bridge=_FailingBlenderBridge(),  # type: ignore[arg-type]
            blender_executable="blender.exe",
        )
        out = {"res": None}
        worker.finished_job.connect(lambda r: out.__setitem__("res", r))
        worker.start()
        while out["res"] is None:
            app.processEvents()
            time.sleep(0.02)
        worker.wait(3000)

        res = out["res"]
        assert res.ok is True
        assert len(res.warnings) == 1
        assert "Blender import/checkpoint failed" in res.warnings[0]
        assert len(res.candidates) == 1
        raw_p = Path(res.candidates[0].raw_mesh_path)
        assert raw_p.exists() and raw_p.with_suffix(".meta.json").exists()
        assert len(proj.db.list_generations()) == 1
    finally:
        proj.close()


def test_interrupted_job_and_orphan_candidate_recovery_on_restart(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "proj", "CrashTest")
    proj_dir = proj.root_dir
    try:
        stale_job = JobRecord(id="job_stale123", title="Interrupted Gen", status="running", total_steps=30)
        proj.record_job(stale_job)
        orphan_glb = proj.generated_raw_meshes_dir / "orphan_s42.glb"
        trimesh.creation.box(extents=(0.4, 0.4, 0.4)).export(str(orphan_glb))
        orphan_glb.with_suffix(".meta.json").write_text(
            '{"generation_id": "gen_orphan1", "job_id": "job_stale123", "seed": 42, "model_id": "hunyuan3d-2mv"}',
            encoding="utf-8",
        )
    finally:
        proj.close()

    reopened = ProjectManager.open(proj_dir)
    try:
        rep = scan_project_for_recovery(reopened)
        assert rep.has_recoverable_items is True
        assert len(rep.interrupted_jobs) == 1
        assert len(rep.unregistered_raw_meshes) == 1
        assert rep.active_model_missing is True

        applied = apply_project_recovery(reopened, rep)
        assert len(applied["recovered_candidates"]) == 1
        assert applied["updated_jobs"] == ["job_stale123"]
        assert applied["repaired_active_model"] is True

        jobs = {j.id: j for j in reopened.db.list_jobs()}
        assert jobs["job_stale123"].status == "recovered"
        gens = reopened.db.list_generations()
        assert len(gens) == 1 and gens[0].id == "gen_orphan1"
        assert (reopened.root_dir / reopened.metadata.active_model_rel_path).exists()
    finally:
        reopened.close()


@pytest.mark.blender
def test_clean_blender_startup_removes_only_factory_cube_and_preserves_user_objects(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    assert installs, "Blender installation required."

    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(installs[0].executable, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)
        stats0 = bridge.execute_tool("inspect_mesh")
        assert stats0["object_count"] == 0, f"Factory Cube remained in clean session: {stats0}"

        # Now create a user object explicitly named "Cube" and ensure import_generated_asset preserves it
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "Cube", "size": 0.3, "location": [1.5, 0.0, 0.0]})
        gen_glb = tmp_path / "asset.glb"
        trimesh.creation.icosphere(subdivisions=1, radius=0.25).export(str(gen_glb))
        imp = bridge.execute_tool(
            "import_generated_asset",
            {"path": str(gen_glb), "collection_name": "Forge3D_Generated", "assign_clay_material": True},
        )
        assert imp["stats"]["object_count"] == 2
        assert "Cube" in imp["stats"]["object_names"]
    finally:
        bridge.disconnect(graceful=True)
