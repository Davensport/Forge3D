"""Reusable end-to-end local Forge3D asset generation & inspection workflow service.

Orchestrates existing production services cleanly (never invokes milestone evaluation scripts):
  1. Reference & Functional Coverage Analysis (strictly separating static vs articulated refs)
  2. Base Geometry Generation (or reuse active project mesh)
  3. Safe Conservative Boundary Repair
  4. Optional Biological Anatomy (Facial eyes/eyelids/jaw + Extremity hands/feet/digits)
  5. Regional Optimization & UV Unwrap
  6. High-to-Low Cycles Baking & Multi-View / Optional AI Texturing
  7. Safe Non-Overwriting GLB Export & Manifest Persistence
  8. Optional Headless Godot 4.7.2 Import Verification

Supports stage-by-stage atomic checkpointing, cancellation, safe retry/resume,
sequential GPU VRAM residency via GpuResourceManager, and live memory telemetry.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from forge3d.anatomy.extremity_landmarks import build_extremity_plan
from forge3d.anatomy.landmarks import (
    detect_facial_landmarks_auto,
    extract_local_head_frame,
    select_anatomy_strategy,
)
from forge3d.anatomy.pipeline import repair_working_mesh_safe, run_facial_anatomy_reconstruction
from forge3d.anatomy.topology import (
    compute_full_triangle_accounting,
    compute_regional_protection_zones,
    recommend_triangle_budget,
)
from forge3d.blender.bridge import BlenderBridge
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import (
    AssetCategory,
    BlenderMode,
    GenerationQualityPreset,
    OperationRecord,
    utc_now_iso,
)
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.hardware.memory_telemetry import capture_memory_telemetry
from forge3d.project.manager import ProjectManager
from forge3d.references.functional_refs import (
    analyze_reference_coverage,
    filter_static_geometry_references,
)
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke

logger = logging.getLogger(__name__)

StageStatus = Literal["pending", "running", "done", "skipped", "failed", "cancelled"]

WORKFLOW_STAGE_ORDER: tuple[tuple[str, str], ...] = (
    ("references", "1. References & Coverage"),
    ("base_geometry", "2. Base Geometry"),
    ("safe_repair", "3. Safe Boundary Repair"),
    ("regional_anatomy", "4. Regional Anatomy"),
    ("optimize_uv", "5. Optimize & UVs"),
    ("bake_texture", "6. Bake & Texture"),
    ("export", "7. Export GLB"),
    ("godot_verify", "8. Godot Verification"),
)


class AssetWorkflowConfig(BaseModel):
    """User-facing configuration for one end-to-end Forge3D asset pipeline run."""

    run_id: str = ""
    asset_name: str = "ForgeAsset"
    asset_category: AssetCategory = AssetCategory.CUSTOM
    generation_mode: Literal["standard", "draft_modular", "hybrid", "modular", "autonomous_component_first"] = "standard"
    universal_reconstruction_mode: Literal["fidelity_first_hybrid", "procedural_precision"] = "fidelity_first_hybrid"
    construction_detail: Literal["basic", "functional", "detailed", "maximum"] = "detailed"
    quality_priority: Literal["visual_fidelity", "balanced", "strict_budget"] = "balanced"
    enable_vlm_understanding: bool = True
    enable_semantic_segmentation: bool = True
    enable_material_harmonization: bool = True
    enable_component_reuse: bool = True
    enable_articulation: bool = True
    enable_destruction_readiness: bool = False
    preserve_original_geometry: bool = True
    enable_auto_component_detection: bool = True
    component_overrides: list[dict[str, Any]] = Field(default_factory=list)
    art_style: str = "stylized_realistic"
    species_hint: str = "auto"
    quality_preset: GenerationQualityPreset = GenerationQualityPreset.STANDARD
    seed: int = 42
    # D13 Phase 2 explicit advanced generation settings (None = inherit quality_preset)
    num_inference_steps: int | None = Field(default=None, ge=5, le=120)
    octree_resolution: int | None = Field(default=None, ge=128, le=768)
    guidance_scale: float | None = Field(default=None, ge=1.0, le=15.0)
    input_resolution: int = Field(default=512, ge=256, le=1024)
    candidate_count: int = Field(default=1, ge=1, le=5)
    keep_all_candidates: bool = True
    use_flashvdm_decoder: bool = False
    background_mode: Literal["auto", "preserve_alpha", "grabcut"] = "auto"
    source_triangle_budget: int = Field(default=0, ge=0, le=5000000)  # 0 = keep full raw/repaired high-res source
    mvadapter_steps: int = Field(default=25, ge=10, le=50)
    mvadapter_resolution: int = Field(default=768, ge=512, le=1024)
    reuse_existing_mesh_path: str = ""
    target_triangles: int = Field(default=60000, ge=1000, le=350000)
    texture_resolution: Literal[1024, 2048, 4096] = 2048
    enable_safe_repair: bool = True
    enable_facial_anatomy: bool = False
    enable_extremities: bool = False
    enable_optimize_and_uv: bool = True
    enable_bake_and_texture: bool = True
    enable_ai_texturing: bool = False
    enable_marigold_delight: bool = False
    enable_marigold_appearance: bool = False
    export_source_highres: bool = True
    generate_lods: bool = False
    enable_godot_verify: bool = True
    export_name: str = ""


class AssetWorkflowStageState(BaseModel):
    """Persistent execution state for a single pipeline stage."""

    stage_id: str
    label: str
    status: StageStatus = "pending"
    elapsed_seconds: float = 0.0
    output_path: str = ""
    message: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


class AssetWorkflowManifest(BaseModel):
    """Atomically persisted run state enabling safe retry and stage-level resume."""

    run_id: str
    project_root: str
    config: AssetWorkflowConfig
    stages: list[AssetWorkflowStageState] = Field(default_factory=list)
    active_working_glb: str = ""
    highres_source_glb: str = ""
    final_exported_glb: str = ""
    editable_blend: str = ""
    coverage_summary: dict[str, Any] = Field(default_factory=dict)
    memory_snapshots: list[dict[str, Any]] = Field(default_factory=list)
    triangle_accounting: dict[str, Any] = Field(default_factory=dict)
    texture_maps: dict[str, str] = Field(default_factory=dict)
    texturing_mode: str = ""
    texturing_cache_key: str = ""
    reference_utilization: dict[str, Any] = Field(default_factory=dict)
    texture_quality_report: dict[str, Any] = Field(default_factory=dict)
    modular_detection_report: dict[str, Any] = Field(default_factory=dict)
    modular_assembly_summary: dict[str, Any] = Field(default_factory=dict)
    modular_verification: dict[str, Any] = Field(default_factory=dict)
    fidelity_validation: dict[str, Any] = Field(default_factory=dict)
    understanding_plan: dict[str, Any] = Field(default_factory=dict)
    segmentation_manifest_path: str = ""
    empty_parent_glb_path: str = ""
    mechanical_validation: dict[str, Any] = Field(default_factory=dict)
    companion_metadata_path: str = ""
    godot_verification: dict[str, Any] = Field(default_factory=dict)
    source_highres_export_glb: str = ""
    lod_outputs: list[dict[str, Any]] = Field(default_factory=list)
    d13_validation: dict[str, Any] = Field(default_factory=dict)
    runtime_parameters_log: dict[str, Any] = Field(default_factory=dict)
    candidate_scores: list[dict[str, Any]] = Field(default_factory=list)
    fallbacks_triggered: list[str] = Field(default_factory=list)
    completed: bool = False
    failed_stage: str = ""
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    def stage_map(self) -> dict[str, AssetWorkflowStageState]:
        return {s.stage_id: s for s in self.stages}


ProgressCallback = Callable[[AssetWorkflowManifest, str, float], None]


def _default_stages() -> list[AssetWorkflowStageState]:
    return [AssetWorkflowStageState(stage_id=sid, label=lbl) for sid, lbl in WORKFLOW_STAGE_ORDER]


def save_workflow_manifest(run_dir: Path, manifest: AssetWorkflowManifest) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest.updated_at = utc_now_iso()
    mp = run_dir / "workflow_manifest.json"
    atomic_write_text(mp, json.dumps(manifest.model_dump(mode="json"), indent=2), keep_backup=False)
    return mp


def find_latest_workflow_manifest(project: ProjectManager) -> AssetWorkflowManifest | None:
    root = project.root_dir / "workflow_runs"
    if not root.exists():
        return None
    candidates = sorted(root.glob("*/workflow_manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    try:
        return AssetWorkflowManifest.model_validate_json(candidates[0].read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load latest workflow manifest: %s", exc)
        return None


def _safe_non_overwriting_path(directory: Path, stem: str, suffix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    cand = directory / f"{stem}{suffix}"
    if not cand.exists():
        return cand
    i = 2
    while True:
        cand = directory / f"{stem}_v{i:02d}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def create_project_godot_preview(
    glb_path: str | Path,
    preview_dir: str | Path,
    godot_exe: str | Path | None = None,
    *,
    title: str = "Forge3D Asset Inspector",
    launch: bool = False,
) -> dict[str, Any]:
    """Generate a lightweight auto-imported Godot 4.7.2 inspection project for any exported GLB."""
    from forge3d.evaluation.godot_showcase import (
        import_and_verify_godot_project,
        write_windows_showcase_launcher,
    )

    glb_p = Path(glb_path).resolve()
    if not glb_p.exists():
        raise FileNotFoundError(f"GLB not found for Godot preview: {glb_p}")
    pdir = Path(preview_dir).resolve()
    assets_dir = pdir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    dst_glb = assets_dir / "asset.glb"
    shutil.copy2(glb_p, dst_glb)

    (pdir / "project.godot").write_text(
        f'config_version=5\n\n[application]\nconfig/name="{title}"\nrun/main_scene="res://showcase.tscn"\nconfig/features=PackedStringArray("4.7")\n\n[display]\nwindow/size/viewport_width=1280\nwindow/size/viewport_height=800\n',
        encoding="utf-8",
    )
    (pdir / "showcase.tscn").write_text(
        '[gd_scene load_steps=3 format=3]\n'
        '[ext_resource type="Script" path="res://inspector.gd" id="1"]\n'
        '[ext_resource type="PackedScene" path="res://assets/asset.glb" id="2"]\n'
        '[node name="Inspector" type="Node3D"]\n'
        'script = ExtResource("1")\n'
        '[node name="InspectedAsset" parent="." instance=ExtResource("2")]\n',
        encoding="utf-8",
    )
    (pdir / "inspector.gd").write_text(
        r'''extends Node3D

var cam: Camera3D
var target := Vector3.ZERO
var dist := 2.6
var yaw := 0.35
var pitch := -0.15
var dragging := false
var anim_player: AnimationPlayer = null
var anim_names: PackedStringArray = PackedStringArray()
var anim_idx := 0
var hud: Label

func _ready():
	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.28, 0.31, 0.37)
	sky_mat.sky_horizon_color = Color(0.46, 0.49, 0.54)
	sky_mat.ground_bottom_color = Color(0.18, 0.20, 0.24)
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.15, 0.17, 0.20)
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.55
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var key := DirectionalLight3D.new()
	key.light_energy = 1.65
	key.rotation_degrees = Vector3(-38, 34, 0)
	key.shadow_enabled = true
	add_child(key)
	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.65
	fill.rotation_degrees = Vector3(-24, -46, 0)
	add_child(fill)
	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.85
	rim.rotation_degrees = Vector3(-28, 154, 0)
	add_child(rim)

	var inst = get_node_or_null("InspectedAsset")
	if inst == null:
		var packed = ResourceLoader.load("res://assets/asset.glb")
		if packed != null:
			inst = packed.instantiate()
			add_child(inst)
	if inst != null:
		var first := true
		var aabb := AABB()
		var stk = [inst]
		while stk.size() > 0:
			var n = stk.pop_back()
			if n is AnimationPlayer and anim_player == null:
				anim_player = n
				anim_names = anim_player.get_animation_list()
			if n is MeshInstance3D and n.mesh != null:
				var ba = n.global_transform * n.mesh.get_aabb()
				aabb = ba if first else aabb.merge(ba)
				first = false
			for c in n.get_children():
				stk.append(c)
		if not first:
			target = aabb.position + aabb.size * 0.5
			dist = max(aabb.size.x, max(aabb.size.y, aabb.size.z)) * 1.95

	cam = Camera3D.new()
	cam.fov = 36.0
	add_child(cam)
	cam.make_current()
	_update_cam()

	var canvas := CanvasLayer.new()
	add_child(canvas)
	hud = Label.new()
	hud.position = Vector2(14, 12)
	hud.text = _hud_text()
	canvas.add_child(hud)

func _hud_text() -> String:
	var a := "none"
	if anim_names.size() > 0:
		a = str(anim_names[anim_idx]) + " (" + str(anim_idx + 1) + "/" + str(anim_names.size()) + ")"
	return "Forge3D Asset Inspector | Drag: Orbit | Scroll: Zoom | [R] Reset | [Space] Next Exported Anim: " + a

func _update_cam():
	var pos := target + Vector3(sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)) * dist
	cam.look_at_from_position(pos, target, Vector3.UP)

func _unhandled_input(ev):
	if ev is InputEventMouseButton:
		if ev.button_index == MOUSE_BUTTON_LEFT:
			dragging = ev.pressed
		elif ev.button_index == MOUSE_BUTTON_WHEEL_UP:
			dist = max(0.35, dist * 0.88)
			_update_cam()
		elif ev.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			dist = min(25.0, dist * 1.14)
			_update_cam()
	elif ev is InputEventMouseMotion and dragging:
		yaw -= ev.relative.x * 0.008
		pitch = clamp(pitch - ev.relative.y * 0.008, -1.2, 1.2)
		_update_cam()
	elif ev is InputEventKey and ev.pressed:
		if ev.keycode == KEY_R:
			yaw = 0.35; pitch = -0.15; _update_cam()
		elif ev.keycode == KEY_SPACE and anim_player != null and anim_names.size() > 0:
			anim_idx = (anim_idx + 1) % anim_names.size()
			anim_player.play(anim_names[anim_idx])
			hud.text = _hud_text()
''',
        encoding="utf-8",
    )

    gexe = Path(godot_exe) if godot_exe else None
    result: dict[str, Any] = {"project_dir": str(pdir), "glb_path": str(dst_glb), "imported": False}
    if gexe is not None and gexe.exists():
        write_windows_showcase_launcher(pdir, gexe, base_name="Launch_Asset_Inspector", title=title)
        imp = import_and_verify_godot_project(pdir, gexe, ["assets/asset.glb"])
        result["imported"] = bool(imp.get("ok"))
        result["import_report"] = imp
        if launch and imp.get("ok"):
            subprocess.Popen([str(gexe), "--path", str(pdir)])
            result["launched"] = True
    return result


class AssetWorkflowRunner:
    """Executes the consolidated end-to-end Forge3D pipeline cleanly off the Qt main thread."""

    def __init__(
        self,
        *,
        blender_exe: Path | None = None,
        gpu_manager: GpuResourceManager | None = None,
        godot_exe: Path | None = None,
        ai_worker_python: Path | None = None,
        models_dir: Path | None = None,
        texture_worker_python: Path | None = None,
        ai_backend: Any = None,
    ) -> None:
        self.blender_exe = blender_exe
        self.gpu_manager = gpu_manager or GpuResourceManager()
        self.godot_exe = godot_exe
        self.ai_worker_python = ai_worker_python
        self.models_dir = models_dir
        self.texture_worker_python = texture_worker_python
        self.ai_backend = ai_backend

    def run(
        self,
        project: ProjectManager,
        config: AssetWorkflowConfig,
        *,
        resume_manifest: AssetWorkflowManifest | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: ProgressCallback | None = None,
        job_id: str = "",
    ) -> AssetWorkflowManifest:
        if resume_manifest is not None:
            manifest = resume_manifest
            run_id = manifest.run_id
            config = manifest.config
        else:
            run_id = config.run_id or f"wf_{time.strftime('%Y%m%d_%H%M%S')}"
            config.run_id = run_id
            manifest = AssetWorkflowManifest(
                run_id=run_id,
                project_root=str(project.root_dir),
                config=config,
                stages=_default_stages(),
            )

        run_dir = project.root_dir / "workflow_runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        save_workflow_manifest(run_dir, manifest)
        smap = manifest.stage_map()

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Workflow cancelled by user.")

        def _snap(tag: str) -> None:
            d = capture_memory_telemetry().to_dict()
            d["stage"] = tag
            manifest.memory_snapshots.append(d)

        def _emit(sid: str, frac: float, msg: str) -> None:
            smap[sid].message = msg
            save_workflow_manifest(run_dir, manifest)
            if progress_cb:
                progress_cb(manifest, msg, frac)

        def _record_op(sid: str, status: str, summary: str, elapsed_s: float = 0.0) -> None:
            if not job_id:
                return
            try:
                project.record_operation(
                    OperationRecord(
                        job_id=job_id,
                        tool_name=f"workflow:{sid}",
                        status=status,
                        duration_ms=round(float(elapsed_s) * 1000.0, 1),
                        summary=summary,
                    )
                )
            except Exception as exc:
                logger.debug("Failed to record workflow op: %s", exc)

        bridge: BlenderBridge | None = None

        def _ensure_blender() -> BlenderBridge:
            nonlocal bridge
            if bridge is None:
                if self.blender_exe is None or not Path(self.blender_exe).exists():
                    raise RuntimeError("Blender 5.2 executable not configured or missing.")
                bridge = BlenderBridge()
                bridge.launch_and_connect(Path(self.blender_exe), BlenderMode.BACKGROUND)
            return bridge

        def _release_blender() -> None:
            nonlocal bridge
            if bridge is not None:
                try:
                    bridge.disconnect(graceful=True)
                except Exception:
                    try:
                        bridge.emergency_stop()
                    except Exception:
                        pass
                bridge = None

        try:
            # --- Stage 1: References & Coverage ---
            st = smap["references"]
            if st.status != "done":
                _check_cancel()
                t0 = time.perf_counter()
                st.status = "running"
                _emit("references", 0.05, "Analyzing static & functional reference coverage…")
                cov = analyze_reference_coverage(
                    config.asset_category,
                    project.metadata.references,
                    project.metadata.functional_references,
                )
                safe_static, reg_static, excl_state = filter_static_geometry_references(
                    project.metadata.references,
                    project.metadata.functional_references,
                )
                manifest.coverage_summary = {
                    **cov.model_dump(mode="json"),
                    "safe_static_count": len(safe_static),
                    "regional_static_count": len(reg_static),
                    "excluded_state_count": len(excl_state),
                }
                st.status = "done"
                st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                st.message = (
                    f"{len(safe_static)} static view(s), {len(excl_state)} functional state ref(s) kept separate, "
                    f"{len(cov.inferred_fallbacks)} optional fallback(s)."
                )
                _snap("after_references")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 2: Base Geometry (reuse existing or generate locally via .venv-ai) ---
            st = smap["base_geometry"]
            if st.status != "done":
                _check_cancel()
                t0 = time.perf_counter()
                st.status = "running"
                if config.reuse_existing_mesh_path and Path(config.reuse_existing_mesh_path).exists():
                    _emit("base_geometry", 0.14, "Using selected existing mesh as immutable input…")
                    src_p = Path(config.reuse_existing_mesh_path).resolve()
                    manifest.highres_source_glb = str(src_p)
                    manifest.active_working_glb = str(src_p)
                    st.output_path = str(src_p)
                    st.status = "done"
                    st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                    st.message = f"Reusing existing mesh: {src_p.name}"
                else:
                    # Attempt local Hunyuan3D-2mv generation via isolated .venv-ai
                    safe_static, _, _ = filter_static_geometry_references(
                        project.metadata.references,
                        project.metadata.functional_references,
                    )
                    if not safe_static:
                        raise RuntimeError(
                            "No static neutral reference images present (and no existing mesh selected). "
                            "Add at least a Front reference in References tab first."
                        )
                    if self.ai_backend is None and (self.ai_worker_python is None or not Path(self.ai_worker_python).exists()):
                        raise RuntimeError(
                            "Isolated AI worker (.venv-ai) not found. Configure it or supply an existing mesh."
                        )
                    if self.models_dir is None:
                        raise RuntimeError("Models directory not configured.")

                    from forge3d.core.models import BackgroundIsolationMode
                    from forge3d.generation.backends.base import GenerationCancelledError, GenerationOOMError
                    from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
                    from forge3d.generation.candidate_evaluator import evaluate_and_rank_candidates
                    from forge3d.generation.preprocessor import prepare_references_for_generation
                    from forge3d.generation.schemas import GenerationParams, QUALITY_PRESETS
                    from forge3d.models.manager import ModelManagerService

                    svc = ModelManagerService(Path(self.models_dir))
                    installed = [m for m in svc.list_models() if m.installable_in_phase2 and m.installed]
                    if not installed:
                        raise RuntimeError("No local geometry AI model installed. Install Hunyuan3D-2mv in Model Manager.")
                    entry = installed[0]
                    preset_cfg = QUALITY_PRESETS.get(config.quality_preset) or QUALITY_PRESETS[GenerationQualityPreset.STANDARD]
                    eff_steps = int(config.num_inference_steps) if config.num_inference_steps is not None else int(preset_cfg.get("num_inference_steps", 30))
                    eff_octree = int(config.octree_resolution) if config.octree_resolution is not None else int(preset_cfg.get("octree_resolution", 380))
                    eff_cfg = float(config.guidance_scale) if config.guidance_scale is not None else float(preset_cfg.get("guidance_scale", 5.0))
                    eff_chunks = int(preset_cfg.get("num_chunks", 16000))
                    if eff_octree >= 640:
                        eff_chunks = min(eff_chunks, 6000)
                    elif eff_octree >= 512:
                        eff_chunks = min(eff_chunks, 8000)
                    bg_enum = BackgroundIsolationMode(config.background_mode)
                    n_cands = max(1, min(5, int(config.candidate_count)))
                    gen_params = GenerationParams(
                        model_id=entry.model_id,
                        asset_category=config.asset_category,
                        quality_preset=config.quality_preset,
                        num_inference_steps=eff_steps,
                        guidance_scale=eff_cfg,
                        octree_resolution=eff_octree,
                        num_chunks=eff_chunks,
                        input_resolution=int(config.input_resolution),
                        candidate_count=n_cands,
                        background_mode=bg_enum,
                        use_flashvdm_decoder=bool(config.use_flashvdm_decoder),
                        seed=config.seed,
                        input_mode="multiview" if len(safe_static) > 1 else "single",
                    )
                    manifest.runtime_parameters_log["generation_requested"] = {
                        "model_id": entry.model_id,
                        "checkpoint_rel_path": entry.checkpoint_rel_path,
                        "is_turbo": not entry.supports_guidance_scale,
                        "quality_preset": config.quality_preset.value,
                        "num_inference_steps": eff_steps,
                        "octree_resolution": eff_octree,
                        "guidance_scale": eff_cfg if entry.supports_guidance_scale else None,
                        "num_chunks": eff_chunks,
                        "input_resolution": int(config.input_resolution),
                        "background_mode": config.background_mode,
                        "candidate_count": n_cands,
                        "use_flashvdm_decoder": bool(config.use_flashvdm_decoder),
                        "base_seed": int(config.seed),
                    }
                    prep_dir = run_dir / "prepared_refs"
                    bundle = prepare_references_for_generation(
                        project=project,
                        model_entry=entry,
                        input_mode=gen_params.input_mode,
                        bg_mode=gen_params.background_mode,
                        border_ratio=gen_params.border_ratio,
                        output_dir=prep_dir,
                        target_size=int(config.input_resolution),
                    )
                    ok_vram, msg_vram, _unl = self.gpu_manager.ensure_capacity_for(
                        "generation",
                        float(entry.estimated_vram_gb) * 1024.0,
                    )
                    if not ok_vram:
                        raise RuntimeError(msg_vram)

                    _emit("base_geometry", 0.16, f"Loading {entry.display_name} (sequential VRAM)…")
                    owns_backend = self.ai_backend is None
                    backend = self.ai_backend if not owns_backend else Hunyuan3DLocalBackend(Path(self.ai_worker_python))

                    def _on_gen_event(ev: dict[str, Any]) -> None:
                        if cancel_event is not None and cancel_event.is_set():
                            try:
                                backend.request_cancel()
                            except Exception:
                                pass
                        step = int(ev.get("step") or 0)
                        total = max(1, int(ev.get("total_steps") or ev.get("total") or gen_params.num_inference_steps))
                        stage_txt = str(ev.get("stage") or "running_inference")
                        msg_ev = str(ev.get("message") or f"Diffusion step {step}/{total}")
                        if stage_txt == "extracting_geometry":
                            _emit("base_geometry", 0.34, msg_ev)
                        elif step > 0:
                            frac = 0.22 + 0.11 * min(1.0, step / float(total))
                            _emit("base_geometry", frac, f"Generating geometry… step {step}/{total}")

                    try:
                        # Smart VRAM offload: keep full CUDA speed when plenty of VRAM is free,
                        # and enable memory-saving CPU offload when free VRAM is tighter (<7.5 GiB).
                        pre_snap = capture_memory_telemetry()
                        use_low_vram = bool(pre_snap.gpu_vram_total_mb > 0 and pre_snap.gpu_vram_free_mb < 7500.0)
                        if use_low_vram:
                            manifest.fallbacks_triggered.append(
                                f"low_vram_cpu_offload=True (free_vram={pre_snap.gpu_vram_free_mb:.0f} MiB < 7500 MiB)"
                            )
                        logger.info(
                            "Stage 2 loading %s with low_vram_offload=%s (free_vram=%.0f MiB)",
                            entry.model_id, use_low_vram, pre_snap.gpu_vram_free_mb,
                        )
                        load_res = backend.load_model(entry, Path(self.models_dir), low_vram_offload=use_low_vram)
                        self.gpu_manager.mark_loaded(
                            "generation",
                            entry.model_id,
                            backend_id=getattr(backend, "backend_id", "hy3dgen_local"),
                            estimated_vram_mb=float(entry.estimated_vram_gb) * 1024.0,
                            measured_vram_mb=float((load_res or {}).get("vram_allocated_mb", 0.0)),
                        )
                        _check_cancel()
                        raw_dir = project.root_dir / "meshes" / "generated_raw"
                        raw_dir.mkdir(parents=True, exist_ok=True)
                        cands_dir = run_dir / "candidates"
                        generated_cands: list[tuple[int, int, Path]] = []
                        actual_gen_logs: list[dict[str, Any]] = []
                        for ci in range(n_cands):
                            _check_cancel()
                            cand_seed = int(config.seed) + ci * 101
                            cand_out = (
                                raw_dir / f"{run_id}_raw.glb"
                                if n_cands == 1
                                else (cands_dir / f"{run_id}_cand{ci:02d}_seed{cand_seed}.glb")
                            )
                            cand_out.parent.mkdir(parents=True, exist_ok=True)
                            _emit(
                                "base_geometry",
                                0.18 + 0.14 * (ci / float(n_cands)),
                                f"Generating candidate {ci + 1}/{n_cands} (seed={cand_seed}, {eff_steps} steps, {eff_octree}³)…",
                            )
                            gen_res = backend.generate_candidate(
                                entry,
                                bundle,
                                gen_params,
                                cand_seed,
                                cand_out,
                                event_cb=_on_gen_event,
                            )
                            generated_cands.append((ci, cand_seed, cand_out))
                            if isinstance(gen_res, dict):
                                actual_gen_logs.append(dict(gen_res.get("runtime_params") or gen_res))
                        manifest.runtime_parameters_log["generation_actual"] = actual_gen_logs

                        # Unload AI worker BEFORE launching Blender for multi-candidate silhouette ranking!
                        try:
                            backend.unload_model()
                        except Exception:
                            pass
                        if owns_backend:
                            try:
                                backend.shutdown()
                            except Exception:
                                pass
                        self.gpu_manager.mark_unloaded("generation")

                        if len(generated_cands) > 1:
                            _emit("base_geometry", 0.34, f"Evaluating & ranking {len(generated_cands)} candidates before texturing…")
                            ref_map: dict[str, Path] = {}
                            for r in safe_static:
                                rp = project.root_dir / (r.processed_rel_path or r.original_rel_path)
                                if rp.exists():
                                    ref_map[r.slot.value.lower()] = rp
                            ranked = evaluate_and_rank_candidates(
                                generated_cands,
                                ref_map,
                                cands_dir / "eval",
                                bridge=_ensure_blender(),
                                render_resolution=512,
                            )
                            manifest.candidate_scores = [s.model_dump(mode="json") for s in ranked]
                            best_p = Path(ranked[0].glb_path)
                            raw_out = raw_dir / f"{run_id}_raw.glb"
                            shutil.copy2(best_p, raw_out)
                            if not config.keep_all_candidates:
                                for _, _, cp_item in generated_cands:
                                    if cp_item.exists() and cp_item != best_p:
                                        try:
                                            cp_item.unlink()
                                        except OSError:
                                            pass
                            cand_note = f" (best of {len(ranked)}: seed={ranked[0].seed}, score={ranked[0].composite_score:.3f})"
                        else:
                            raw_out = generated_cands[0][2]
                            cand_note = ""

                        manifest.highres_source_glb = str(raw_out)
                        manifest.active_working_glb = str(raw_out)
                        st.output_path = str(raw_out)
                        st.status = "done"
                        st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                        st.message = f"Generated raw mesh locally: {raw_out.name}{cand_note}"
                        _record_op("base_geometry", "ok", st.message, st.elapsed_seconds)
                    except GenerationOOMError as exc:
                        raise RuntimeError(
                            f"Recoverable CUDA/RAM OOM at {eff_octree}³ / {eff_steps} steps (quality NOT silently lowered): {exc}"
                        ) from exc
                    except GenerationCancelledError as exc:
                        raise InterruptedError("Workflow cancelled by user.") from exc
                    finally:
                        # Always ensure AI worker is unloaded before Blender Cycles / texturing!
                        try:
                            backend.unload_model()
                        except Exception:
                            pass
                        if owns_backend:
                            try:
                                backend.shutdown()
                            except Exception:
                                pass
                        self.gpu_manager.mark_unloaded("generation")
                _snap("after_base_geometry")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 3: Safe Boundary Repair ---
            st = smap["safe_repair"]
            if st.status != "done":
                _check_cancel()
                if not config.enable_safe_repair:
                    st.status = "skipped"
                    st.message = "Disabled by user."
                else:
                    t0 = time.perf_counter()
                    st.status = "running"
                    _emit("safe_repair", 0.36, "Running conservative small-defect boundary repair…")
                    repaired_p = run_dir / "03_repaired.glb"
                    rep = repair_working_mesh_safe(
                        _ensure_blender(),
                        manifest.active_working_glb,
                        repaired_p,
                    )
                    manifest.active_working_glb = str(repaired_p)
                    manifest.highres_source_glb = str(repaired_p)
                    st.output_path = str(repaired_p)
                    st.status = "done"
                    st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                    st.message = f"bd {rep.before_boundary_edges}->{rep.after_boundary_edges}, deg {rep.before_degenerate_triangles}->{rep.after_degenerate_triangles}"
                _snap("after_safe_repair")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 4: Optimize & Regional Budget (BEFORE heavy boolean anatomy!) ---
            st = smap["optimize_uv"]
            if st.status != "done":
                _check_cancel()
                if not config.enable_optimize_and_uv:
                    st.status = "skipped"
                    st.message = "Disabled by user."
                else:
                    t0 = time.perf_counter()
                    st.status = "running"
                    _emit("optimize_uv", 0.50, "Optimizing regional triangle budget & surface reprojection…")
                    bprof = recommend_triangle_budget(config.asset_category, art_style=config.art_style)
                    bprof.target_total_triangles = int(config.target_triangles)
                    zones = compute_regional_protection_zones(manifest.active_working_glb, bprof)
                    opt_p = run_dir / "04_optimized.glb"
                    opt_res = _ensure_blender().execute_tool(
                        "optimize_regional_topology",
                        {
                            "input_glb_path": manifest.active_working_glb,
                            "output_glb_path": str(opt_p),
                            "target_triangles": int(config.target_triangles),
                            "protection_zones": [z.model_dump() for z in zones],
                            "convert_flat_tris_to_quads": False,
                            "reproject_surface": True,
                            "export_normals": True,
                        },
                        timeout=420.0,
                    )
                    manifest.active_working_glb = str(opt_p)
                    st.output_path = str(opt_p)
                    st.status = "done"
                    st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                    st.message = f"{opt_res.get('before_triangles', 0):,} -> {opt_res.get('after_triangles', 0):,} tris"
                _snap("after_optimize_uv")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 5: Optional Regional Biological Anatomy (Facial & Extremities) ---
            st = smap["regional_anatomy"]
            if st.status != "done":
                _check_cancel()
                if not (config.enable_facial_anatomy or config.enable_extremities):
                    st.status = "skipped"
                    st.message = "Not requested (optional)."
                else:
                    t0 = time.perf_counter()
                    st.status = "running"
                    notes: list[str] = []
                    if config.enable_facial_anatomy:
                        strat, why = select_anatomy_strategy(config.asset_category, species_hint=config.species_hint)
                        if strat == "none_bypass":
                            notes.append(f"Facial bypassed: {why}")
                        else:
                            _emit("regional_anatomy", 0.62, "Reconstructing functional eyes, eyelids & facial anatomy…")
                            hf = extract_local_head_frame(manifest.active_working_glb)
                            f_plan = detect_facial_landmarks_auto(
                                manifest.active_working_glb,
                                hf,
                                strat,
                                asset_name=config.asset_name,
                                asset_category=config.asset_category,
                                art_style=config.art_style,
                                functional_refs=project.metadata.functional_references,
                                project_root=project.root_dir,
                            )
                            f_res = run_facial_anatomy_reconstruction(
                                _ensure_blender(),
                                f_plan,
                                manifest.active_working_glb,
                                run_dir / "anatomy_facial",
                            )
                            if f_res.working_rigged_clay_glb:
                                manifest.active_working_glb = f_res.working_rigged_clay_glb
                                manifest.editable_blend = f_res.editable_blend
                                notes.append(f"Facial rig: {len(f_res.bones)} bones, {len(f_res.actions)} clips")
                    if config.enable_extremities:
                        e_plan = build_extremity_plan(
                            manifest.active_working_glb,
                            config.asset_category,
                            asset_name=config.asset_name,
                            species_hint=config.species_hint,
                            functional_refs=project.metadata.functional_references,
                        )
                        if e_plan.strategy_kind == "none_bypass" or not e_plan.extremities:
                            notes.append(f"Extremities bypassed: {e_plan.bypass_reason or 'non-biological'}")
                        else:
                            _emit("regional_anatomy", 0.68, "Reconstructing articulated hands/feet & digits…")
                            e_out_b = run_dir / "anatomy_extremities" / "extremities.blend"
                            e_out_g = run_dir / "anatomy_extremities" / "extremities_rigged.glb"
                            e_res = _ensure_blender().execute_tool(
                                "reconstruct_extremities",
                                {
                                    "input_glb_path": manifest.active_working_glb,
                                    "plan_dict": e_plan.model_dump(mode="json"),
                                    "output_blend_path": str(e_out_b),
                                    "output_rigged_glb_path": str(e_out_g),
                                },
                                timeout=420.0,
                            )
                            if not e_res.get("bypassed"):
                                manifest.active_working_glb = str(e_out_g)
                                if not manifest.editable_blend:
                                    manifest.editable_blend = str(e_out_b)
                                notes.append(f"Extremities: {len(e_res.get('bones') or [])} bones")
                    st.output_path = manifest.active_working_glb
                    st.status = "done"
                    st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                    st.message = "; ".join(notes) or "Done"
                _snap("after_regional_anatomy")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 6: Real UV Unwrap, Cycles Bake, AI/Projection PBR & GLB Export ---
            st = smap["bake_texture"]
            if st.status != "done":
                _check_cancel()
                if not config.enable_bake_and_texture:
                    st.status = "skipped"
                    st.message = "Disabled by user."
                    _record_op("bake_texture", "ok", "Skipped (disabled by user).")
                else:
                    # Fast existing-master modular conversion path:
                    # Preserve embedded 2K/4K PBR textures directly when reusing an already-textured GLB!
                    reuse_p = Path(config.reuse_existing_mesh_path) if config.reuse_existing_mesh_path else None
                    preserve_existing_tex = False
                    existing_audit: dict[str, Any] = {}
                    if (
                        config.preserve_original_geometry
                        and config.generation_mode in ("hybrid", "modular", "draft_modular", "autonomous_component_first")
                        and reuse_p is not None
                        and reuse_p.exists()
                        and reuse_p.suffix.lower() in (".glb", ".gltf")
                    ):
                        from forge3d.components.fidelity_texturing import audit_glb_textures

                        existing_audit = audit_glb_textures(manifest.active_working_glb)
                        if existing_audit.get("images", 0) >= 2 and existing_audit.get("has_uv0"):
                            preserve_existing_tex = True

                    if preserve_existing_tex:
                        st.status = "done"
                        st.output_path = manifest.active_working_glb
                        st.elapsed_seconds = 0.0
                        manifest.texturing_mode = "preserved_existing_master_pbr"
                        st.message = (
                            f"Preserved existing master PBR ({existing_audit.get('images')} img, "
                            f"max {existing_audit.get('max_res')}px) — skipped redundant re-bake."
                        )
                        _record_op("bake_texture", "ok", st.message, 0.0)
                    else:
                        t0 = time.perf_counter()
                        st.status = "running"
                        _emit("bake_texture", 0.72, f"Starting UV unwrap & {config.texture_resolution}px PBR texturing…")
                        from forge3d.texturing.desktop_texturing import run_desktop_texturing_stage

                        safe_static_tex, _, _ = filter_static_geometry_references(
                            project.metadata.references,
                            project.metadata.functional_references,
                        )
                        tex_res = run_desktop_texturing_stage(
                            None,
                            get_bridge=_ensure_blender,
                            release_blender=_release_blender,
                            project=project,
                            asset_name=config.asset_name,
                            asset_category=config.asset_category,
                            art_style=config.art_style,
                            highres_glb_path=manifest.highres_source_glb or manifest.active_working_glb,
                            working_proxy_glb_path=manifest.active_working_glb,
                            output_dir=run_dir / "stage6_texturing",
                            static_refs=safe_static_tex,
                            requested_resolution=int(config.texture_resolution),
                            enable_ai_texturing=bool(config.enable_ai_texturing),
                            enable_marigold_delight=bool(config.enable_marigold_delight),
                            enable_marigold_appearance=bool(config.enable_marigold_appearance),
                            seed=int(config.seed),
                            mvadapter_steps=int(config.mvadapter_steps),
                            mvadapter_resolution=int(config.mvadapter_resolution),
                            texture_worker_python=self.texture_worker_python,
                            models_dir=self.models_dir,
                            gpu_manager=self.gpu_manager,
                            cancel_event=cancel_event,
                            progress_cb=lambda msg, p: _emit("bake_texture", 0.72 + 0.16 * float(p), msg),
                        )
                        manifest.active_working_glb = str(tex_res["textured_glb"])
                        manifest.texture_maps = dict(tex_res["maps"])
                        manifest.texturing_mode = str(tex_res["texturing_mode"])
                        manifest.texturing_cache_key = str(tex_res.get("texturing_cache_key") or "")
                        manifest.reference_utilization = dict(tex_res.get("reference_utilization") or {})
                        manifest.texture_quality_report = dict(tex_res.get("quality_report") or {})
                        st.output_path = str(tex_res["textured_glb"])
                        st.status = "done"
                        st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                        ga = tex_res["glb_audit"]
                        qc_warns = list((manifest.texture_quality_report or {}).get("warnings") or [])
                        qc_fixes = list((manifest.texture_quality_report or {}).get("auto_corrections") or [])
                        qc_tag = ""
                        if qc_warns or qc_fixes:
                            qc_tag = f" | QC: {len(qc_warns)} warn, {len(qc_fixes)} auto-fix"
                        st.message = (
                            f"{tex_res['texturing_mode']} @ {tex_res['effective_resolution']}px "
                            f"({ga['materials']} mat, {ga['images']} img, {tex_res['uv_method']}){qc_tag}{tex_res.get('note', '')}"
                        )
                        _record_op("bake_texture", "ok", st.message, st.elapsed_seconds)
                        for w_item in qc_warns:
                            logger.warning("Texture QC [%s]: %s", w_item.get("code"), w_item.get("message"))
                            _record_op("texture_qc", "warning", f"[{w_item.get('code')}] {w_item.get('message')}")
                        for c_item in qc_fixes:
                            logger.info("Texture QC auto-correction [%s]: %s (%.2f%%)", c_item.get("code"), c_item.get("description"), float(c_item.get("affected_pct", 0.0)))
                            _record_op("texture_qc_fix", "ok", f"[{c_item.get('code')}] {c_item.get('description')}")
                _snap("after_bake_texture")
                save_workflow_manifest(run_dir, manifest)

            # --- Optional Autonomous Component-First OR Hybrid / Draft Modular / Detailed Modular ---
            if config.generation_mode == "autonomous_component_first":
                _check_cancel()
                t_cf = time.perf_counter()
                _emit("export", 0.87, "Running Autonomous Component-First understanding, segmentation & assembly…")
                from forge3d.components.component_first_runner import run_autonomous_component_first

                try:
                    cf_res = run_autonomous_component_first(
                        _ensure_blender(),
                        manifest.active_working_glb,
                        run_dir / "component_first_assembly",
                        asset_name=config.asset_name,
                        asset_category=config.asset_category,
                        construction_detail=config.construction_detail,
                        quality_priority=config.quality_priority,
                        reconstruction_mode=config.universal_reconstruction_mode,
                        target_triangles=int(config.target_triangles),
                        texture_resolution=int(config.texture_resolution),
                        enable_vlm=bool(config.enable_vlm_understanding),
                        enable_segmentation=bool(config.enable_semantic_segmentation),
                        enable_material_harmonization=bool(config.enable_material_harmonization),
                        models_dir=self.models_dir,
                        gpu_manager=self.gpu_manager,
                        project=project,
                        user_overrides=config.component_overrides or None,
                        progress_cb=lambda msg, p: _emit("export", 0.87 + 0.06 * float(p), msg),
                    )
                    manifest.runtime_parameters_log["component_first_flags"] = {
                        "enable_component_reuse": bool(config.enable_component_reuse),
                        "enable_articulation": bool(config.enable_articulation),
                        "enable_destruction_readiness": bool(config.enable_destruction_readiness),
                    }
                    manifest.understanding_plan = dict(cf_res.get("understanding_plan") or {})
                    manifest.modular_detection_report = dict(cf_res.get("detection_report") or {})
                    manifest.fidelity_validation = dict(cf_res.get("fidelity_validation") or {})
                    manifest.mechanical_validation = dict(cf_res.get("mechanical_validation") or {})
                    manifest.segmentation_manifest_path = str(cf_res.get("segmentation_manifest_path") or "")
                    manifest.empty_parent_glb_path = str(cf_res.get("empty_parent_glb_path") or "")
                    manifest.companion_metadata_path = str(cf_res.get("companion_metadata_path") or "")
                    manifest.modular_verification = dict(cf_res.get("spatial_validation") or {})
                    if cf_res.get("modular_glb_path"):
                        manifest.active_working_glb = str(cf_res["modular_glb_path"])
                    if cf_res.get("editable_blend_path"):
                        manifest.editable_blend = str(cf_res["editable_blend_path"])
                    manifest.modular_assembly_summary = {
                        "detected_archetype": cf_res.get("detected_archetype"),
                        "reconstruction_profile": "autonomous_component_first",
                        "construction_detail": config.construction_detail,
                        "assembly_id": cf_res.get("assembly_id"),
                        "blender_report": cf_res.get("blender_report") or {},
                        "elapsed_seconds": round(time.perf_counter() - t_cf, 2),
                    }
                    _record_op(
                        "autonomous_component_first",
                        "ok" if cf_res.get("ok") else "warning",
                        f"{cf_res.get('detected_archetype')} ({config.construction_detail}): "
                        f"{(cf_res.get('blender_report') or {}).get('mesh_object_count', 0)} parts, "
                        f"mech_ok={(cf_res.get('mechanical_validation') or {}).get('passed', True)}",
                        time.perf_counter() - t_cf,
                    )
                except Exception as exc:
                    logger.warning("Autonomous Component-First failed; preserving base mesh: %s", exc)
                    manifest.modular_assembly_summary = {"skipped_modular": True, "error": str(exc)}
                    _record_op("autonomous_component_first", "warning", f"Preserved base mesh after error: {exc}", time.perf_counter() - t_cf)
                _snap("after_component_first")
                save_workflow_manifest(run_dir, manifest)
            elif config.generation_mode in ("draft_modular", "hybrid", "modular"):
                _check_cancel()
                t_mod = time.perf_counter()
                _emit("export", 0.88, f"Running {config.generation_mode} component identification & modular reconstruction…")
                from forge3d.components.modular_reconstructor import run_modular_reconstruction

                try:
                    mod_res = run_modular_reconstruction(
                        _ensure_blender(),
                        manifest.active_working_glb,
                        run_dir / "modular_assembly",
                        asset_name=config.asset_name,
                        asset_category=config.asset_category,
                        generation_mode=config.generation_mode,
                        target_triangles=int(config.target_triangles),
                        texture_resolution=int(config.texture_resolution),
                        project=project,
                        user_overrides=config.component_overrides or None,
                        force_stacked_split=(config.generation_mode == "modular"),
                        progress_cb=lambda msg, p: _emit("export", 0.88 + 0.05 * float(p), msg),
                    )
                    manifest.modular_detection_report = dict(mod_res.get("detection_report") or {})
                    manifest.fidelity_validation = dict(mod_res.get("fidelity_validation") or {})
                    if not mod_res.get("skipped_modular") and mod_res.get("modular_glb_path"):
                        manifest.active_working_glb = str(mod_res["modular_glb_path"])
                        if mod_res.get("editable_blend_path"):
                            manifest.editable_blend = str(mod_res["editable_blend_path"])
                        manifest.companion_metadata_path = str(mod_res.get("companion_metadata_path") or "")
                        manifest.modular_verification = dict(mod_res.get("spatial_validation") or {})
                        manifest.modular_assembly_summary = {
                            "detected_archetype": mod_res.get("detected_archetype"),
                            "reconstruction_profile": mod_res.get("reconstruction_profile"),
                            "assembly_id": mod_res.get("assembly_id"),
                            "blender_report": mod_res.get("blender_report") or {},
                            "elapsed_seconds": round(time.perf_counter() - t_mod, 2),
                        }
                        _record_op(
                            "modular_reconstruct",
                            "ok" if mod_res.get("ok") else "warning",
                            f"{mod_res.get('detected_archetype')}: "
                            f"{(mod_res.get('spatial_validation') or {}).get('mesh_node_count', 0)} nodes, "
                            f"ok={mod_res.get('ok')}",
                            time.perf_counter() - t_mod,
                        )
                    else:
                        manifest.modular_assembly_summary = {
                            "skipped_modular": True,
                            "reason": mod_res.get("reason", ""),
                        }
                        _record_op("modular_reconstruct", "ok", f"Kept Standard: {mod_res.get('reason', '')}", time.perf_counter() - t_mod)
                except Exception as exc:
                    # Non-destructive guarantee: NEVER sacrifice a successful base mesh!
                    logger.warning("Modular reconstruction failed; preserving Standard mesh: %s", exc)
                    manifest.modular_assembly_summary = {"skipped_modular": True, "error": str(exc)}
                    _record_op("modular_reconstruct", "warning", f"Preserved Standard mesh after error: {exc}", time.perf_counter() - t_mod)
                _snap("after_modular_reconstruct")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 7: Safe Non-Overwriting GLB Export ---
            st = smap["export"]
            if st.status != "done":
                _check_cancel()
                t0 = time.perf_counter()
                st.status = "running"
                _emit("export", 0.90, "Exporting versioned GLB & triangle accounting…")
                exp_stem = config.export_name or f"{config.asset_name.replace(' ', '_')}_{run_id}"
                exp_glb = _safe_non_overwriting_path(project.root_dir / "exports", exp_stem, ".glb")
                shutil.copy2(manifest.active_working_glb, exp_glb)
                manifest.final_exported_glb = str(exp_glb)
                # D13 Phase 5: Optional separate high-resolution source export & LOD0/LOD1/LOD2 generation
                if config.export_source_highres and manifest.highres_source_glb and Path(manifest.highres_source_glb).exists():
                    hi_exp = _safe_non_overwriting_path(project.root_dir / "exports", f"{exp_stem}_source_highres", ".glb")
                    shutil.copy2(manifest.highres_source_glb, hi_exp)
                    manifest.source_highres_export_glb = str(hi_exp)
                if config.generate_lods:
                    try:
                        lod_res = _ensure_blender().execute_tool(
                            "generate_mesh_lods",
                            {
                                "input_glb_path": str(exp_glb),
                                "output_dir": str(project.root_dir / "exports" / "lods"),
                                "asset_name": exp_stem,
                                "lod_ratios": [1.0, 0.50, 0.25],
                                "preserve_uv_seams": True,
                            },
                            timeout=180.0,
                        )
                        manifest.lod_outputs = list(lod_res.get("lods") or [])
                        _record_op("generate_lods", "ok", f"Generated {len(manifest.lod_outputs)} LOD levels")
                    except Exception as exc:
                        logger.warning("LOD generation skipped: %s", exc)
                        manifest.fallbacks_triggered.append(f"LOD generation failed: {exc}")
                        _record_op("generate_lods", "warning", f"LOD generation skipped: {exc}")
                # D13 Phase 9: Separate technical export status from visual & functional quality!
                from forge3d.inspection.d13_validator import run_d13_asset_validation

                d13_rep = run_d13_asset_validation(
                    exp_glb,
                    empty_parent_glb_path=manifest.empty_parent_glb_path or None,
                    expected_min_texture_res=min(1024, int(config.texture_resolution)) if config.enable_bake_and_texture else 0,
                )
                manifest.d13_validation = d13_rep.model_dump(mode="json")
                _record_op(
                    "d13_validation",
                    "ok" if d13_rep.overall_status == "passed" else "warning",
                    f"export={d13_rep.technical_export_ok} visual={d13_rep.visual_quality_status} func={d13_rep.functional_quality_status} defects={len(d13_rep.defects)}",
                )
                manifest.triangle_accounting = compute_full_triangle_accounting(exp_glb)
                project.metadata.active_model_rel_path = str(exp_glb.relative_to(project.root_dir))
                if manifest.editable_blend and Path(manifest.editable_blend).exists():
                    try:
                        project.metadata.active_blend_rel_path = str(Path(manifest.editable_blend).resolve().relative_to(project.root_dir.resolve()))
                    except ValueError:
                        project.metadata.active_blend_rel_path = manifest.editable_blend
                project.save()
                st.output_path = str(exp_glb)
                st.status = "done"
                st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                st.message = f"Exported {exp_glb.name} ({manifest.triangle_accounting.get('total_triangles', 0):,} tris)"
                _record_op("export", "ok", st.message, st.elapsed_seconds)
                _snap("after_export")
                save_workflow_manifest(run_dir, manifest)

            # --- Stage 8: Godot Verification ---
            st = smap["godot_verify"]
            if st.status != "done":
                _check_cancel()
                if not config.enable_godot_verify or self.godot_exe is None or not Path(self.godot_exe).exists():
                    st.status = "skipped"
                    st.message = "Godot executable not configured or disabled."
                else:
                    t0 = time.perf_counter()
                    st.status = "running"
                    _emit("godot_verify", 0.96, "Verifying clean Godot 4.7.2 import…")
                    g_ver = run_godot_headless_import_smoke(manifest.final_exported_glb, self.godot_exe)
                    manifest.godot_verification = g_ver.model_dump(mode="json")
                    st.output_path = manifest.final_exported_glb
                    st.status = "done" if g_ver.godot_engine_import_ok else "failed"
                    st.elapsed_seconds = round(time.perf_counter() - t0, 2)
                    st.message = (
                        f"Godot import OK ({g_ver.imported_triangle_count:,} tris, {len(g_ver.godot_errors)} errors)"
                        if g_ver.godot_engine_import_ok
                        else f"Godot import issues: {len(g_ver.godot_errors)}"
                    )
                    _record_op("godot_verify", "ok" if g_ver.godot_engine_import_ok else "error", st.message, st.elapsed_seconds)
                save_workflow_manifest(run_dir, manifest)

            manifest.completed = True
            manifest.failed_stage = ""
            manifest.error_message = ""
            save_workflow_manifest(run_dir, manifest)
            if progress_cb:
                progress_cb(manifest, "Workflow complete.", 1.0)
            return manifest
        except InterruptedError as exc:
            for s in manifest.stages:
                if s.status == "running":
                    s.status = "cancelled"
                    s.message = str(exc)
            manifest.error_message = str(exc)
            save_workflow_manifest(run_dir, manifest)
            raise
        except Exception as exc:
            for s in manifest.stages:
                if s.status == "running":
                    s.status = "failed"
                    s.message = str(exc)
                    manifest.failed_stage = s.stage_id
            manifest.error_message = str(exc)
            save_workflow_manifest(run_dir, manifest)
            raise
        finally:
            _release_blender()
