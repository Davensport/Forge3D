"""Run the 3 formal Phase 2 Hunyuan3D-2mv GPU benchmarks into H:\\Forge3D\\Projects\\Phase2_Asymmetric_Benchmark."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

from PySide6.QtCore import QCoreApplication

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.config.settings import AppSettings
from forge3d.core.models import (
    AssetCategory,
    BackgroundIsolationMode,
    BlenderMode,
    ExportRecord,
    GenerationQualityPreset,
    ReferenceSlotType,
)
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.generation.job_runner import GenerationJobWorker
from forge3d.generation.schemas import GenerationParams
from forge3d.models.manager import ModelManagerService
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file

PROJECT_PARENT = Path(r"H:\Forge3D\Projects")
PROJECT_NAME = "Phase2_Asymmetric_Benchmark"


def _run_job(app: QCoreApplication, worker: GenerationJobWorker, label: str):
    state = {"done": False, "result": None, "last_step": -1}

    def on_state(st: str, msg: str) -> None:
        if st not in ("running_inference",):
            print(f"  [{label}] {st}: {msg}", flush=True)

    def on_prog(step: int, total: int, indet: bool, elapsed: float, vram: float, peak: float) -> None:
        if not indet and total > 0 and (step in (1, total // 2, total) or step % 10 == 0) and step != state["last_step"]:
            state["last_step"] = step
            print(
                f"  [{label}] step {step}/{total} | elapsed={elapsed:.1f}s | vram={vram:.0f} MiB | peak={peak:.0f} MiB",
                flush=True,
            )

    def on_fin(res) -> None:
        state["result"] = res
        state["done"] = True

    worker.state_changed.connect(on_state)
    worker.progress_updated.connect(on_prog)
    worker.finished_job.connect(on_fin)
    worker.start()
    while not state["done"]:
        app.processEvents()
        time.sleep(0.05)
    worker.wait(10000)
    return state["result"]


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    settings = AppSettings()
    models_dir = Path(settings.models_dir)
    entry = ModelManagerService(models_dir).get_model("hunyuan3d-2mv")
    if entry is None or not entry.installed:
        raise RuntimeError("hunyuan3d-2mv is not installed/verified in H:\\Forge3D\\Models.")

    installs = detect_blender_installations()
    if not installs:
        raise RuntimeError("No Blender installation detected.")
    blender_exe = installs[0].executable
    print(f"Using Blender: {blender_exe} ({installs[0].version})", flush=True)

    project_dir = PROJECT_PARENT / PROJECT_NAME
    if project_dir.exists():
        shutil.rmtree(project_dir)
    proj = ProjectManager.create(PROJECT_PARENT, PROJECT_NAME, asset_category=AssetCategory.PROP)
    print(f"Created benchmark project: {proj.root_dir}", flush=True)

    gt_dir = proj.root_dir / "meshes" / "ground_truth"
    gt_renders = gt_dir / "renders"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_renders.mkdir(parents=True, exist_ok=True)

    bridge = BlenderBridge()
    backend = Hunyuan3DLocalBackend(settings.resolve_ai_worker_python())
    results_payload: dict = {
        "project_dir": str(proj.root_dir),
        "model_id": entry.model_id,
        "model_version": entry.version,
        "blender_version": installs[0].version,
        "benchmarks": [],
    }

    try:
        # 1. Ground truth asymmetric test asset + 4 orthographic renders + Checkpoint #1
        bridge.launch_and_connect(blender_exe, mode=BlenderMode.BACKGROUND)
        gt_info = bridge.execute_tool("create_asymmetric_test_asset", {})
        bridge.execute_tool(
            "render_orthographic_references",
            {"output_dir": str(gt_renders), "resolution": 1024},
        )
        gt_glb = gt_dir / "00_original_test_totem.glb"
        gt_blend = proj.root_dir / "blender" / "00_original_test_totem.blend"
        bridge.execute_tool("export_glb", {"path": str(gt_glb), "apply_modifiers": True})
        bridge.execute_tool("export_blend", {"path": str(gt_blend)})
        gt_chk = bridge.save_checkpoint(proj, label="00_original_ground_truth", step_name="asymmetric_test_asset")
        results_payload["ground_truth"] = {
            "glb_path": str(gt_glb),
            "blend_path": str(gt_blend),
            "checkpoint_id": gt_chk.id,
            "stats": gt_info.get("stats", {}),
        }
        print(f"Saved ground truth: {gt_glb} (chk={gt_chk.label})", flush=True)

        # Import all 4 orthographic references into canonical project slots
        for slot, fname in (
            (ReferenceSlotType.FRONT, "front.png"),
            (ReferenceSlotType.BACK, "back.png"),
            (ReferenceSlotType.LEFT, "left.png"),
            (ReferenceSlotType.RIGHT, "right.png"),
        ):
            import_reference_file(proj, slot, gt_renders / fname)

        # Verify strict offline guard
        env_info = backend.env_info()
        guard_info = backend.test_offline_guard("huggingface.co", 443)
        results_payload["environment"] = env_info
        results_payload["offline_guard"] = guard_info
        assert guard_info.get("blocked") is True, "Strict offline guard did not block external host!"

        # 2. Formal benchmarks (unload before each so every run measures authentic load + peak VRAM)
        specs = [
            {
                "id": "01_single_image_balanced_s42",
                "title": "Single-Image Balanced (s42)",
                "export_name": "01_single_image_balanced_s42.glb",
                "params": GenerationParams(
                    backend_id="hy3dgen_local",
                    model_id=entry.model_id,
                    asset_category=AssetCategory.PROP,
                    input_mode="single",
                    quality_preset=GenerationQualityPreset.BALANCED,
                    seed=42,
                    candidate_count=1,
                    num_inference_steps=30,
                    guidance_scale=5.0,
                    octree_resolution=256,
                    num_chunks=10000,
                    background_mode=BackgroundIsolationMode.AUTO,
                    border_ratio=0.15,
                    low_vram_offload=False,
                    auto_unload_model=False,
                    blender_target="current_blender",
                ),
            },
            {
                "id": "02_four_view_balanced_s42",
                "title": "4-View Balanced (s42)",
                "export_name": "02_four_view_balanced_s42.glb",
                "params": GenerationParams(
                    backend_id="hy3dgen_local",
                    model_id=entry.model_id,
                    asset_category=AssetCategory.PROP,
                    input_mode="multiview",
                    quality_preset=GenerationQualityPreset.BALANCED,
                    seed=42,
                    candidate_count=1,
                    num_inference_steps=30,
                    guidance_scale=5.0,
                    octree_resolution=256,
                    num_chunks=10000,
                    background_mode=BackgroundIsolationMode.AUTO,
                    border_ratio=0.15,
                    low_vram_offload=False,
                    auto_unload_model=False,
                    blender_target="current_blender",
                ),
            },
            {
                "id": "03_four_view_high_s42",
                "title": "4-View High (s42)",
                "export_name": "03_four_view_high_s42.glb",
                "params": GenerationParams(
                    backend_id="hy3dgen_local",
                    model_id=entry.model_id,
                    asset_category=AssetCategory.PROP,
                    input_mode="multiview",
                    quality_preset=GenerationQualityPreset.HIGH,
                    seed=42,
                    candidate_count=1,
                    num_inference_steps=50,
                    guidance_scale=5.5,
                    octree_resolution=380,
                    num_chunks=20000,
                    background_mode=BackgroundIsolationMode.AUTO,
                    border_ratio=0.15,
                    low_vram_offload=False,
                    auto_unload_model=False,
                    blender_target="current_blender",
                ),
            },
        ]

        exported_glbs: list[tuple[str, Path]] = [("Original", gt_glb)]
        for spec in specs:
            print(f"\n=== RUNNING {spec['title']} ===", flush=True)
            backend.unload_model()
            # Reset Blender scene so each candidate gets a clean 1-to-1 checkpoint for A/B compare
            bridge.execute_tool("reset_scene", {})

            worker = GenerationJobWorker(
                backend=backend,
                model_entry=entry,
                models_dir=models_dir,
                project=proj,
                params=spec["params"],
                blender_bridge=bridge,
                blender_executable=blender_exe,
            )
            res = _run_job(app, worker, spec["id"])
            if not res.ok or not res.candidates:
                raise RuntimeError(f"Benchmark {spec['id']} failed: {res.message}")

            c0 = res.candidates[0]
            export_glb = proj.exports_dir / spec["export_name"]
            shutil.copy2(c0.raw_mesh_path, export_glb)
            proj.record_export(
                ExportRecord(
                    export_format="GLB",
                    output_path=str(export_glb),
                    file_size_bytes=export_glb.stat().st_size,
                    vertex_count=c0.validation.vertex_count,
                    face_count=c0.validation.triangle_count,
                )
            )
            exported_glbs.append((spec["title"], export_glb))

            rec = {
                "id": spec["id"],
                "title": spec["title"],
                "views_used": res.used_views,
                "retained_views": res.retained_views,
                "seed": c0.seed,
                "preset": spec["params"].quality_preset.value,
                "num_inference_steps": spec["params"].num_inference_steps,
                "guidance_scale": spec["params"].guidance_scale,
                "octree_resolution": spec["params"].octree_resolution,
                "num_chunks": spec["params"].num_chunks,
                "load_seconds": c0.load_seconds,
                "inference_seconds": c0.inference_seconds,
                "mesh_extraction_seconds": c0.mesh_extraction_seconds,
                "total_generation_seconds": c0.duration_seconds,
                "peak_vram_mb": c0.peak_vram_mb,
                "raw_mesh_path": c0.raw_mesh_path,
                "export_glb_path": str(export_glb),
                "export_size_bytes": export_glb.stat().st_size,
                "validation": c0.validation.model_dump(mode="json"),
            }
            results_payload["benchmarks"].append(rec)
            print(
                f"  DONE {spec['id']}: load={c0.load_seconds:.2f}s infer={c0.inference_seconds:.2f}s "
                f"mc={c0.mesh_extraction_seconds:.2f}s total={c0.duration_seconds:.2f}s "
                f"peak={c0.peak_vram_mb:.0f} MiB verts={c0.validation.vertex_count:,} tris={c0.validation.triangle_count:,}",
                flush=True,
            )

        # 3. Also test non-destructive Forge3D_Generated lineup import into original totem .blend
        bridge.execute_tool("restore_checkpoint", {"path": str(gt_blend)})
        for idx, (lbl, glb_path) in enumerate(exported_glbs[1:], start=1):
            imp_res = bridge.execute_tool(
                "import_generated_asset",
                {
                    "path": str(glb_path),
                    "collection_name": "Forge3D_Generated",
                    "assign_clay_material": True,
                    "location_offset": [idx * 2.5, 0.0, 0.5],
                },
            )
            assert imp_res["preserved_existing_count"] >= 5, "Existing objects must be preserved!"
        lineup_blend = proj.exports_dir / "04_all_four_clay_lineup.blend"
        bridge.execute_tool("export_blend", {"path": str(lineup_blend)})
        results_payload["lineup_blend_path"] = str(lineup_blend)
        print(f"Saved non-destructive clay lineup: {lineup_blend}", flush=True)

        # Set active model to 4-View High so opening the project shows the best mesh immediately
        proj.metadata.active_model_rel_path = str(
            Path(results_payload["benchmarks"][-1]["raw_mesh_path"]).relative_to(proj.root_dir)
        )
        proj.save()

        out_json = proj.root_dir / "benchmark_results.json"
        out_json.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
        print(f"\nALL BENCHMARKS SAVED TO: {out_json}", flush=True)
        return 0
    finally:
        backend.shutdown()
        bridge.disconnect(graceful=True)
        proj.close()


if __name__ == "__main__":
    raise SystemExit(main())
