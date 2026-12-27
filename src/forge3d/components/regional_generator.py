"""Independent regional component generation reusing installed Hunyuan3D-2mv.

Zero new model downloads. Coordinates GPU VRAM strictly through GpuResourceManager,
preserves raw generated meshes untouched with SHA-256 provenance, runs optional guarded
T0 hygiene on working copies only, and keeps UI responsive via RegionalGenerationWorker.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field
from PySide6.QtCore import QThread, Signal

from forge3d.components.assembly_graph import ComponentWorkspaceManager
from forge3d.components.regional_refs import prepare_component_reference_bundle
from forge3d.components.schemas import AssemblyGraph, ComponentCandidateRecord
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import BackgroundIsolationMode, new_id, utc_now_iso
from forge3d.generation.backends.base import GenerationBackendAdapter, GenerationCancelledError
from forge3d.generation.schemas import GenerationParams
from forge3d.generation.validator import validate_generated_mesh
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.models.catalog import LocalModelEntry
from forge3d.project.exporter import sanitize_filename
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


class ComponentGenerationParams(BaseModel):
    """Per-component generation parameters for sequential candidate generation."""

    input_mode: Literal["single", "multiview"] = "multiview"
    octree_resolution: int = Field(default=380, ge=128, le=512)
    num_inference_steps: int = Field(default=40, ge=10, le=75)
    guidance_scale: float = Field(default=5.5, ge=1.0, le=15.0)
    seed: int = 42
    candidate_count: int = Field(default=1, ge=1, le=4)
    background_mode: BackgroundIsolationMode = BackgroundIsolationMode.AUTO
    border_ratio: float = Field(default=0.14, ge=0.04, le=0.35)
    use_flashvdm_decoder: bool = False
    low_vram_offload: bool = False
    auto_unload_model: bool = True
    num_chunks: int = Field(default=8000, ge=1000, le=32000)


def _rel_or_abs(mgr: ComponentWorkspaceManager, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(mgr.project.root_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def generate_component_candidates(
    mgr: ComponentWorkspaceManager,
    graph: AssemblyGraph,
    component_id: str,
    *,
    backend: GenerationBackendAdapter,
    model_entry: LocalModelEntry,
    models_dir: Path,
    params: ComponentGenerationParams,
    gpu_manager: GpuResourceManager | None = None,
    cancel_event: threading.Event | None = None,
    event_cb: Callable[[dict[str, Any]], None] | None = None,
    candidate_cb: Callable[[ComponentCandidateRecord], None] | None = None,
) -> list[ComponentCandidateRecord]:
    """Generate 1..N sequential independent candidates for a single ComponentNode."""
    node = graph.nodes[component_id]
    dirs = mgr.ensure_component_dirs(component_id)
    run_tag = time.strftime("%Y%m%d_%H%M%S")
    prep_dir = dirs["refs_auto"].parent / f"prepared_{run_tag}"

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Regional generation cancelled by user.")

    def _emit(msg: str, **extra: Any) -> None:
        if event_cb is not None:
            event_cb({"message": msg, **extra})

    _check_cancel()
    _emit("Preparing component references…", stage="preparing_references", indeterminate=True)
    bundle, used_items, prov_summary = prepare_component_reference_bundle(
        mgr=mgr,
        node=node,
        model_entry=model_entry,
        input_mode=params.input_mode,
        bg_mode=params.background_mode,
        border_ratio=params.border_ratio,
        output_dir=prep_dir,
        target_size=512,
        require_front=True,
    )

    # Coordinate exclusive VRAM residency if GpuResourceManager provided.
    # Skip fresh capacity check if the exact target model is ALREADY resident on the worker!
    est_vram_mb = float(getattr(model_entry, "estimated_vram_mb", 6000) or 6000)
    already_loaded = False
    try:
        already_loaded = bool(backend.is_model_loaded(model_entry.model_id))
    except Exception:
        already_loaded = False
    if gpu_manager is not None and not already_loaded:
        cap_ok, cap_msg, _unloaded = gpu_manager.ensure_capacity_for(
            "generation",
            required_vram_mb=est_vram_mb,
            prefer_sequential=True,
            allow_unload_peers=True,
        )
        if not cap_ok:
            raise RuntimeError(cap_msg)

    gen_params = GenerationParams(
        input_mode=params.input_mode,
        background_mode=params.background_mode,
        border_ratio=params.border_ratio,
        seed=params.seed,
        randomize_seed=False,
        candidate_count=params.candidate_count,
        num_inference_steps=params.num_inference_steps,
        guidance_scale=params.guidance_scale,
        octree_resolution=params.octree_resolution,
        num_chunks=params.num_chunks,
        use_flashvdm_decoder=params.use_flashvdm_decoder,
        low_vram_offload=params.low_vram_offload,
        auto_unload_model=params.auto_unload_model,
        blender_target="viewport_only",
    )

    created: list[ComponentCandidateRecord] = []
    try:
        _check_cancel()
        _emit(
            f"Loading {model_entry.display_name} for component '{node.name}'…",
            stage="loading_model",
            indeterminate=True,
        )
        load_res = backend.load_model(
            entry=model_entry,
            models_dir=models_dir,
            low_vram_offload=params.low_vram_offload,
        )
        load_sec = float(load_res.get("load_seconds", 0.0))
        peak_vram = float(load_res.get("peak_vram_mb", 0.0))
        if gpu_manager is not None:
            gpu_manager.mark_loaded(
                "generation",
                model_entry.model_id,
                backend_id=backend.backend_id,
                estimated_vram_mb=est_vram_mb,
                measured_vram_mb=peak_vram,
            )

        existing_gen = sum(1 for c in node.candidates if c.source_type == "generated_regional")
        for idx in range(params.candidate_count):
            _check_cancel()
            cand_num = existing_gen + idx + 1
            cand_seed = (params.seed + idx) % 2147483647
            cand_id = new_id("ccand")
            safe_name = sanitize_filename(node.name)
            raw_glb = (
                dirs["candidates"]
                / f"{run_tag}_{safe_name}_c{cand_num}_s{cand_seed}_r{params.octree_resolution}_{cand_id[-6:]}.glb"
            )
            meta_path = raw_glb.with_suffix(".meta.json")

            def _on_backend_ev(ev: dict[str, Any], c_idx: int = idx) -> None:
                if cancel_event is not None and cancel_event.is_set():
                    backend.request_cancel()
                if event_cb is not None:
                    event_cb({**ev, "candidate_index": c_idx, "candidate_count": params.candidate_count})

            res = backend.generate_candidate(
                entry=model_entry,
                references=bundle,
                params=gen_params,
                seed=cand_seed,
                output_glb_path=raw_glb,
                event_cb=_on_backend_ev,
            )
            duration_sec = float(res.get("duration_seconds", 0.0))
            infer_sec = float(res.get("inference_seconds", 0.0))
            mc_sec = float(res.get("mesh_extraction_seconds", 0.0))
            cand_peak = max(peak_vram, float(res.get("peak_vram_mb", 0.0)))
            peak_vram = cand_peak

            _emit(f"Validating candidate {idx + 1}/{params.candidate_count}…", stage="validating_mesh", indeterminate=True)
            report = validate_generated_mesh(raw_glb)
            if not report.valid:
                raise RuntimeError(f"Generated component failed validation: {'; '.join(report.issues)}")
            raw_sha = compute_file_sha256(raw_glb)

            # Create working copy alongside immutable raw generated file
            work_glb = dirs["candidates"] / f"{raw_glb.stem}_work.glb"
            shutil.copy2(raw_glb, work_glb)
            work_sha = compute_file_sha256(work_glb)

            meta_payload = {
                "candidate_id": cand_id,
                "component_id": component_id,
                "component_name": node.name,
                "created_at": utc_now_iso(),
                "model_id": model_entry.model_id,
                "seed": cand_seed,
                "octree_resolution": params.octree_resolution,
                "num_inference_steps": params.num_inference_steps,
                "guidance_scale": params.guidance_scale,
                "border_ratio": params.border_ratio,
                "use_flashvdm_decoder": params.use_flashvdm_decoder,
                "volume_decoder_used": res.get("volume_decoder_used", "vanilla"),
                "input_mode": params.input_mode,
                "reference_provenance_summary": prov_summary,
                "views_used": list(bundle.used_views.keys()),
                "reference_sources": {
                    k: {
                        "source_filename": v.source_filename,
                        "provenance": v.provenance.value,
                        "native_size": [v.native_width, v.native_height],
                        "upscaled_warning": v.upscaled_warning,
                    }
                    for k, v in used_items.items()
                },
                "duration_seconds": duration_sec,
                "inference_seconds": infer_sec,
                "mesh_extraction_seconds": mc_sec,
                "load_seconds": load_sec if idx == 0 else 0.0,
                "peak_vram_mb": cand_peak,
                "raw_sha256": raw_sha,
                "validation": report.model_dump(mode="json"),
            }
            atomic_write_text(meta_path, json.dumps(meta_payload, indent=2), keep_backup=False)

            cand = ComponentCandidateRecord(
                candidate_id=cand_id,
                component_id=component_id,
                label=f"{node.name} C{cand_num} (s{cand_seed}, {params.octree_resolution}³)",
                source_type="generated_regional",
                raw_mesh_rel_path=_rel_or_abs(mgr, raw_glb),
                raw_sha256=raw_sha,
                working_mesh_rel_path=_rel_or_abs(mgr, work_glb),
                working_sha256=work_sha,
                model_id=model_entry.model_id,
                seed=cand_seed,
                octree_resolution=params.octree_resolution,
                num_inference_steps=params.num_inference_steps,
                guidance_scale=params.guidance_scale,
                reference_provenance_summary=prov_summary,
                views_used=list(bundle.used_views.keys()),
                duration_seconds=duration_sec,
                inference_seconds=infer_sec,
                mesh_extraction_seconds=mc_sec,
                peak_vram_mb=cand_peak,
                vertex_count=report.vertex_count,
                triangle_count=report.triangle_count,
                validation_json=json.dumps(report.model_dump(mode="json")),
            )
            node.candidates.append(cand)
            node.updated_at = utc_now_iso()
            mgr.save_assembly(graph)
            mgr.log_history(
                graph,
                component_id=component_id,
                action="generate",
                before_sha256=node.active_sha256,
                after_sha256=raw_sha,
                metrics={
                    "candidate_id": cand_id,
                    "seed": cand_seed,
                    "octree_resolution": params.octree_resolution,
                    "duration_seconds": duration_sec,
                    "peak_vram_mb": cand_peak,
                    "provenance": prov_summary,
                },
            )
            created.append(cand)
            if candidate_cb is not None:
                candidate_cb(cand)
    finally:
        if params.auto_unload_model:
            try:
                backend.unload_model()
            except Exception as exc:
                logger.warning("Failed unloading model after regional generation: %s", exc)
            if gpu_manager is not None:
                gpu_manager.mark_unloaded("generation")

    return created


class RegionalGenerationWorker(QThread):
    """Non-blocking Qt worker running sequential regional component generation."""

    progress_updated = Signal(str, int, int, bool)  # message, step, total, indeterminate
    candidate_generated = Signal(object)            # ComponentCandidateRecord
    log_line = Signal(str)
    finished_generation = Signal(bool, str, object)  # ok, message, list[ComponentCandidateRecord]

    def __init__(
        self,
        mgr: ComponentWorkspaceManager,
        graph: AssemblyGraph,
        component_id: str,
        backend: GenerationBackendAdapter,
        model_entry: LocalModelEntry,
        models_dir: Path,
        params: ComponentGenerationParams,
        gpu_manager: GpuResourceManager | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.mgr = mgr
        self.graph = graph
        self.component_id = component_id
        self.backend = backend
        self.model_entry = model_entry
        self.models_dir = models_dir
        self.params = params
        self.gpu_manager = gpu_manager
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()
        try:
            self.backend.request_cancel()
        except Exception:
            pass
        self.log_line.emit("Cancellation requested for regional component generation…")

    def run(self) -> None:
        threading.current_thread().name = f"RegGen-{self.component_id[-6:]}"
        try:
            def _on_ev(ev: dict[str, Any]) -> None:
                msg = str(ev.get("message", ""))
                step = int(ev.get("step", 0))
                tot = int(ev.get("total_steps", self.params.num_inference_steps))
                indet = bool(ev.get("indeterminate", False))
                self.progress_updated.emit(msg, step, tot, indet)
                if msg:
                    self.log_line.emit(msg)

            cands = generate_component_candidates(
                mgr=self.mgr,
                graph=self.graph,
                component_id=self.component_id,
                backend=self.backend,
                model_entry=self.model_entry,
                models_dir=self.models_dir,
                params=self.params,
                gpu_manager=self.gpu_manager,
                cancel_event=self._cancel_event,
                event_cb=_on_ev,
                candidate_cb=lambda c: self.candidate_generated.emit(c),
            )
            self.finished_generation.emit(True, f"Generated {len(cands)} candidate(s).", cands)
        except GenerationCancelledError as exc:
            self.finished_generation.emit(False, str(exc), [])
        except Exception as exc:
            logger.exception("Regional component generation failed")
            self.finished_generation.emit(False, str(exc), [])
