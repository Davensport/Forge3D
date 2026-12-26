"""Interruptible 13-stage local AI image-to-3D generation QThread worker."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from forge3d.blender.bridge import BlenderBridge
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import (
    BlenderMode,
    CheckpointRecord,
    GenerationJobState,
    GenerationRecord,
    JobRecord,
    OperationRecord,
    new_id,
    utc_now_iso,
)
from forge3d.diagnostics.watchdog import log_stage
from forge3d.generation.backends.base import (
    GenerationBackendAdapter,
    GenerationCancelledError,
    GenerationOOMError,
)
from forge3d.generation.preprocessor import prepare_references_for_generation
from forge3d.generation.schemas import (
    CandidateResult,
    GenerationJobResult,
    GenerationParams,
)
from forge3d.generation.validator import validate_generated_mesh
from forge3d.models.catalog import LocalModelEntry
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


class GenerationJobWorker(QThread):
    """Runs sequential candidate generation off the Qt UI thread with real telemetry & cancellation."""

    state_changed = Signal(str, str)  # GenerationJobState.value, message
    progress_updated = Signal(int, int, bool, float, float, float)  # step, total, indeterminate, elapsed, vram_mb, peak_vram_mb
    candidate_ready = Signal(object)  # CandidateResult
    blender_session_changed = Signal()
    log_line = Signal(str)
    finished_job = Signal(object)  # GenerationJobResult

    def __init__(
        self,
        backend: GenerationBackendAdapter,
        model_entry: LocalModelEntry,
        models_dir: Path,
        project: ProjectManager,
        params: GenerationParams,
        blender_bridge: BlenderBridge | None = None,
        blender_executable: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.backend = backend
        self.model_entry = model_entry
        self.models_dir = models_dir
        self.project = project
        self.params = params
        self.blender_bridge = blender_bridge
        self.blender_executable = blender_executable
        self._cancel_event = threading.Event()
        self._t0 = 0.0
        self._peak_vram_mb = 0.0
        self._cur_vram_mb = 0.0

    def cancel(self) -> None:
        self._cancel_event.set()
        self.backend.request_cancel()
        self._emit_state(GenerationJobState.CANCELLED, "Cancellation requested — stopping at next safe boundary…")

    def _emit_state(self, state: GenerationJobState, msg: str) -> None:
        self.state_changed.emit(state.value, msg)
        self.log_line.emit(f"[{state.value}] {msg}")

    def _elapsed(self) -> float:
        return time.monotonic() - self._t0

    def _check_cancel(self) -> None:
        if self._cancel_event.is_set():
            raise GenerationCancelledError("Generation cancelled by user.")

    def run(self) -> None:
        self._t0 = time.monotonic()
        job = JobRecord(
            title=f"AI Generate: {self.model_entry.display_name} ({self.params.candidate_count}×)",
            status="running",
            total_steps=self.params.num_inference_steps * self.params.candidate_count,
            completed_steps=0,
            current_step=GenerationJobState.QUEUED.value,
        )
        self.project.record_job(job)
        self._emit_state(GenerationJobState.QUEUED, f"Queued job {job.id}")

        candidates: list[CandidateResult] = []
        used_view_names: list[str] = []
        retained_view_names: list[str] = []
        job_warnings: list[str] = []
        threading.current_thread().name = f"GenWorker-{job.id[-6:]}"

        try:
            # 1. Prepare references
            self._check_cancel()
            self._emit_state(GenerationJobState.PREPARING_REFERENCES, "Preparing aspect-preserving reference cutouts…")
            self.progress_updated.emit(0, 0, True, self._elapsed(), self._cur_vram_mb, self._peak_vram_mb)
            prep_dir = self.project.root_dir / "references" / "prepared_gen" / job.id
            with log_stage(logger, "preparing_references", f"job={job.id}"):
                bundle = prepare_references_for_generation(
                    project=self.project,
                    model_entry=self.model_entry,
                    input_mode=self.params.input_mode,
                    bg_mode=self.params.background_mode,
                    border_ratio=self.params.border_ratio,
                    output_dir=prep_dir,
                    target_size=512,
                    require_front=True,
                )
            used_view_names = list(bundle.used_views.keys())
            retained_view_names = [f"{r.source_slot}:{r.source_filename}" for r in bundle.retained_views]
            self.log_line.emit(
                f"Views sent to backend: {used_view_names} | Retained for inspection: {len(retained_view_names)}"
            )

            # 2. Validate AI environment
            self._check_cancel()
            self._emit_state(GenerationJobState.VALIDATING_ENVIRONMENT, "Checking isolated AI worker & CUDA availability…")
            with log_stage(logger, "validating_environment", f"job={job.id}"):
                env = self.backend.env_info()
            if not env.get("cuda_available", False):
                raise RuntimeError("CUDA GPU is not available inside the AI inference environment.")
            free_mb = float(env.get("vram_free_mb", 0.0))
            self.log_line.emit(
                f"Worker ready: {env.get('gpu_name', 'CUDA')} | PyTorch {env.get('torch_version', '')} | "
                f"{free_mb:.0f} MiB free VRAM"
            )

            # 3. Load model (sequentially ensures only 1 model in VRAM)
            self._check_cancel()
            self._emit_state(
                GenerationJobState.LOADING_MODEL,
                f"Loading {self.model_entry.display_name} into VRAM (offload={self.params.low_vram_offload})…",
            )
            self.progress_updated.emit(0, 0, True, self._elapsed(), self._cur_vram_mb, self._peak_vram_mb)
            with log_stage(logger, "loading_model", f"model={self.model_entry.model_id}"):
                load_res = self.backend.load_model(
                    entry=self.model_entry,
                    models_dir=self.models_dir,
                    low_vram_offload=self.params.low_vram_offload,
                )
            load_sec = float(load_res.get("load_seconds", 0.0))
            self._cur_vram_mb = float(load_res.get("vram_allocated_mb", 0.0))
            self._peak_vram_mb = max(self._peak_vram_mb, float(load_res.get("peak_vram_mb", 0.0)))
            self.log_line.emit(
                f"Model loaded in {load_sec:.2f}s (already_loaded={load_res.get('already_loaded', False)}, "
                f"alloc={self._cur_vram_mb:.0f} MiB)"
            )

            # 4. Sequential candidate generation
            ts_tag = time.strftime("%Y%m%d_%H%M%S")
            for idx in range(self.params.candidate_count):
                self._check_cancel()
                cand_seed = (self.params.seed + idx) % 2147483647
                gen_id = new_id("gen")
                raw_glb = (
                    self.project.generated_raw_meshes_dir
                    / f"{ts_tag}_{self.model_entry.model_id}_c{idx + 1}_s{cand_seed}_{gen_id[-6:]}.glb"
                )
                meta_path = raw_glb.with_suffix(".meta.json")

                def _on_ev(ev: dict[str, Any], c_idx: int = idx) -> None:
                    st_name = str(ev.get("stage", "running_inference"))
                    step = int(ev.get("step", 0))
                    tot = int(ev.get("total_steps", self.params.num_inference_steps))
                    indet = bool(ev.get("indeterminate", False))
                    self._cur_vram_mb = float(ev.get("vram_allocated_mb", self._cur_vram_mb))
                    self._peak_vram_mb = max(self._peak_vram_mb, float(ev.get("peak_vram_mb", self._peak_vram_mb)))
                    msg = str(ev.get("message", ""))
                    if st_name == "extracting_geometry":
                        self._emit_state(GenerationJobState.EXTRACTING_GEOMETRY, f"Candidate {c_idx + 1}: {msg}")
                    else:
                        self._emit_state(GenerationJobState.RUNNING_INFERENCE, f"Candidate {c_idx + 1}: {msg}")
                    self.progress_updated.emit(
                        c_idx * self.params.num_inference_steps + step,
                        self.params.candidate_count * self.params.num_inference_steps,
                        indet,
                        self._elapsed(),
                        self._cur_vram_mb,
                        self._peak_vram_mb,
                    )

                with log_stage(logger, "candidate_inference_and_extraction", f"c={idx + 1} seed={cand_seed}"):
                    gen_res = self.backend.generate_candidate(
                        entry=self.model_entry,
                        references=bundle,
                        params=self.params,
                        seed=cand_seed,
                        output_glb_path=raw_glb,
                        event_cb=_on_ev,
                    )
                duration_sec = float(gen_res.get("duration_seconds", 0.0))
                inference_sec = float(gen_res.get("inference_seconds", 0.0))
                extraction_sec = float(gen_res.get("mesh_extraction_seconds", 0.0))
                cand_peak_vram = max(float(gen_res.get("peak_vram_mb", 0.0)), self._peak_vram_mb)
                self._peak_vram_mb = cand_peak_vram

                # 5. Non-destructive mesh validation
                self._emit_state(GenerationJobState.VALIDATING_MESH, f"Validating raw candidate {idx + 1} geometry…")
                with log_stage(logger, "validating_mesh", raw_glb.name):
                    report = validate_generated_mesh(raw_glb)
                if not report.valid:
                    raise RuntimeError(
                        f"Generated mesh failed validation: {'; '.join(report.issues) or 'invalid geometry'}"
                    )

                # Persist sidecar JSON metadata + SQLite record
                with log_stage(logger, "persisting_candidate_records", gen_id):
                    meta_payload = {
                    "generation_id": gen_id,
                    "job_id": job.id,
                    "created_at": utc_now_iso(),
                    "backend_id": self.backend.backend_id,
                    "model_id": self.model_entry.model_id,
                    "model_version": self.model_entry.version,
                    "seed": cand_seed,
                    "candidate_index": idx,
                    "views_used": used_view_names,
                    "retained_views": retained_view_names,
                    "params": self.params.model_dump(mode="json"),
                    "duration_seconds": duration_sec,
                    "inference_seconds": inference_sec,
                    "mesh_extraction_seconds": extraction_sec,
                    "load_seconds": load_sec if idx == 0 else 0.0,
                    "peak_vram_mb": cand_peak_vram,
                    "raw_mesh_path": str(raw_glb),
                    "validation": report.model_dump(mode="json"),
                }
                    atomic_write_text(meta_path, json.dumps(meta_payload, indent=2), keep_backup=False)

                    gen_rec = GenerationRecord(
                        id=gen_id,
                        job_id=job.id,
                        backend_id=self.backend.backend_id,
                        model_id=self.model_entry.model_id,
                        model_version=self.model_entry.version,
                        seed=cand_seed,
                        candidate_index=idx,
                        views_used_json=json.dumps(used_view_names),
                        params_json=json.dumps(self.params.model_dump(mode="json")),
                        raw_mesh_path=str(raw_glb),
                        metadata_json_path=str(meta_path),
                        duration_seconds=duration_sec,
                        inference_seconds=inference_sec,
                        mesh_extraction_seconds=extraction_sec,
                        load_seconds=load_sec if idx == 0 else 0.0,
                        peak_vram_mb=cand_peak_vram,
                        vertex_count=report.vertex_count,
                        triangle_count=report.triangle_count,
                        validation_json=json.dumps(report.model_dump(mode="json")),
                    )
                    self.project.record_generation(gen_rec)
                    self.project.record_operation(
                        OperationRecord(
                            job_id=job.id,
                            tool_name=f"generate:{self.model_entry.model_id}",
                            status="ok",
                            duration_ms=round(duration_sec * 1000.0, 1),
                            summary=(
                                f"Candidate {idx + 1} (seed {cand_seed}, {report.vertex_count:,} verts, "
                                f"{report.triangle_count:,} tris, infer {inference_sec:.1f}s + "
                                f"mc {extraction_sec:.1f}s, peak {cand_peak_vram:.0f} MiB)"
                            ),
                        )
                    )

                cand_result = CandidateResult(
                    generation_id=gen_id,
                    candidate_index=idx,
                    seed=cand_seed,
                    raw_mesh_path=str(raw_glb),
                    metadata_json_path=str(meta_path),
                    duration_seconds=duration_sec,
                    inference_seconds=inference_sec,
                    mesh_extraction_seconds=extraction_sec,
                    load_seconds=load_sec if idx == 0 else 0.0,
                    peak_vram_mb=cand_peak_vram,
                    validation=report,
                )
                candidates.append(cand_result)

                # Update active model path to newest valid candidate BEFORE optional Blender post-import
                with log_stage(logger, "importing_forge3d", raw_glb.name):
                    self._emit_state(GenerationJobState.IMPORTING_FORGE3D, f"Registering candidate {idx + 1} in project…")
                    self.project.metadata.active_model_rel_path = str(raw_glb.relative_to(self.project.root_dir))
                    self.project.save()
                self.candidate_ready.emit(cand_result)

                # Optional Blender import & checkpoint per candidate (errors NEVER discard saved raw mesh)
                if self.params.blender_target != "viewport_only" and self.blender_bridge is not None:
                    self._emit_state(GenerationJobState.IMPORTING_BLENDER, f"Importing candidate {idx + 1} into Blender…")
                    try:
                        self._import_into_blender(raw_glb, cand_seed, idx)
                    except Exception as bl_exc:
                        self.blender_session_changed.emit()
                        warn_msg = (
                            f"Candidate {idx + 1} saved in Forge3D, but Blender import/checkpoint failed: {bl_exc}"
                        )
                        logger.error(warn_msg)
                        job_warnings.append(warn_msg)
                        self.log_line.emit(f"[warning] {warn_msg}")
                        self.project.record_operation(
                            OperationRecord(
                                job_id=job.id,
                                tool_name="blender_post_import",
                                status="error",
                                summary=str(bl_exc),
                            )
                        )

            if self.params.auto_unload_model:
                with log_stage(logger, "auto_unload_model", self.model_entry.model_id):
                    self.backend.unload_model()
                self.log_line.emit("Auto-unloaded AI model weights from GPU memory.")

            elapsed = self._elapsed()
            job.status = "completed"
            job.completed_steps = job.total_steps
            job.elapsed_seconds = elapsed
            job.current_step = "Completed with warnings" if job_warnings else "Completed"
            if job_warnings:
                job.error_message = "; ".join(job_warnings)
            self.project.record_job(job)

            msg = (
                f"Generated {len(candidates)} candidate(s) in {elapsed:.1f}s "
                f"(views={used_view_names}, peak VRAM={self._peak_vram_mb:.0f} MiB)."
            )
            if job_warnings:
                msg += f" Warnings: {'; '.join(job_warnings)}"
            self._emit_state(GenerationJobState.COMPLETED, msg)
            self.finished_job.emit(
                GenerationJobResult(
                    job_id=job.id,
                    ok=True,
                    message=msg,
                    candidates=candidates,
                    used_views=used_view_names,
                    retained_views=retained_view_names,
                    warnings=job_warnings,
                    elapsed_seconds=round(elapsed, 3),
                    peak_vram_mb=round(self._peak_vram_mb, 1),
                )
            )

        except GenerationCancelledError as exc:
            elapsed = self._elapsed()
            job.status = "cancelled"
            job.elapsed_seconds = elapsed
            job.current_step = str(exc)
            self.project.record_job(job)
            self.project.record_operation(
                OperationRecord(job_id=job.id, tool_name="generate", status="cancelled", summary=str(exc))
            )
            self._emit_state(GenerationJobState.CANCELLED, str(exc))
            self.finished_job.emit(
                GenerationJobResult(
                    job_id=job.id,
                    ok=False,
                    cancelled=True,
                    error_code="CANCELLED",
                    message=str(exc),
                    candidates=candidates,
                    used_views=used_view_names,
                    retained_views=retained_view_names,
                    elapsed_seconds=round(elapsed, 3),
                    peak_vram_mb=round(self._peak_vram_mb, 1),
                )
            )

        except GenerationOOMError as exc:
            elapsed = self._elapsed()
            msg = (
                f"CUDA Out of Memory: {exc}. "
                "Try enabling 'Low-VRAM CPU Offload', lowering Octree Resolution (e.g., 192), "
                "or closing GPU-heavy applications. Forge3D will NOT silently switch models."
            )
            job.status = "failed"
            job.elapsed_seconds = elapsed
            job.error_message = msg
            self.project.record_job(job)
            self.project.record_operation(
                OperationRecord(job_id=job.id, tool_name="generate", status="error", summary=msg)
            )
            self._emit_state(GenerationJobState.FAILED, msg)
            self.finished_job.emit(
                GenerationJobResult(
                    job_id=job.id,
                    ok=False,
                    error_code="CUDA_OOM",
                    message=msg,
                    candidates=candidates,
                    used_views=used_view_names,
                    retained_views=retained_view_names,
                    elapsed_seconds=round(elapsed, 3),
                    peak_vram_mb=round(self._peak_vram_mb, 1),
                )
            )

        except Exception as exc:
            logger.exception("Generation job failed")
            elapsed = self._elapsed()
            msg = str(exc)
            job.status = "failed"
            job.elapsed_seconds = elapsed
            job.error_message = msg
            self.project.record_job(job)
            self.project.record_operation(
                OperationRecord(job_id=job.id, tool_name="generate", status="error", summary=msg)
            )
            self._emit_state(GenerationJobState.FAILED, msg)
            self.finished_job.emit(
                GenerationJobResult(
                    job_id=job.id,
                    ok=False,
                    error_code="ERROR",
                    message=msg,
                    candidates=candidates,
                    used_views=used_view_names,
                    retained_views=retained_view_names,
                    elapsed_seconds=round(elapsed, 3),
                    peak_vram_mb=round(self._peak_vram_mb, 1),
                )
            )

    def _import_into_blender(self, raw_glb: Path, seed: int, idx: int) -> None:
        assert self.blender_bridge is not None
        if self.params.blender_target == "live_blender":
            if not self.blender_executable:
                raise RuntimeError("No Blender executable configured for live import.")
            if not self.blender_bridge.is_connected or self.blender_bridge.mode != BlenderMode.LIVE:
                with log_stage(logger, "launching_blender_live"):
                    self.blender_bridge.launch_and_connect(
                        self.blender_executable, mode=BlenderMode.LIVE, startup_timeout=30.0
                    )
                self.blender_session_changed.emit()
        elif not self.blender_bridge.is_connected:
            if not self.blender_executable:
                raise RuntimeError("No Blender executable configured for background import.")
            with log_stage(logger, "launching_blender_background"):
                self.blender_bridge.launch_and_connect(
                    self.blender_executable, mode=BlenderMode.BACKGROUND, startup_timeout=30.0
                )
            self.blender_session_changed.emit()

        with log_stage(logger, "importing_blender", raw_glb.name):
            self.blender_bridge.execute_tool(
                "import_generated_asset",
                {
                    "path": str(raw_glb),
                    "collection_name": "Forge3D_Generated",
                    "assign_clay_material": True,
                },
                timeout=60.0,
            )
        self._emit_state(GenerationJobState.SAVING_CHECKPOINT, f"Saving Blender checkpoint for candidate {idx + 1}…")
        with log_stage(logger, "saving_checkpoint", f"gen_c{idx + 1}_s{seed}"):
            chk: CheckpointRecord = self.blender_bridge.save_checkpoint(
                self.project,
                label=f"gen_c{idx + 1}_s{seed}",
                step_name=self.model_entry.model_id,
            )
        self.log_line.emit(f"Saved checkpoint: {chk.label}")
