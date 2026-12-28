"""Production desktop Stage 6 PBR & AI-assisted texturing orchestrator (asset-agnostic).

Connects existing Forge3D production modules directly into AssetWorkflowRunner:
  6A. UV unwrap via xatlas (MIT) with Blender Smart UV fallback
  6B. High-to-low Cycles GPU baking (normal_tangent, ao, curvature, cavity, masks, EXRs)
  6C. Albedo & PBR synthesis:
      - Path 1 (`ai_mvadapter_pbr`): 6-view MV-Adapter IG2MV SDXL via isolated .venv-tex
      - Path 2 (`multiview_projection_pbr`): deterministic multi-view ref projection + delighting
      - Path 3 (`baked_clay_pbr`): mesh-only neutral PBR maps from baked AO/normals
  6D. glTF 2.0 PBR GLB export with embedded Base Color, Normal & shared packed ORM + strict validation.

Zero asset-specific coordinates, colors, prompts, or filenames live inside this module.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import AssetCategory, ReferenceImageItem, ReferenceSlotType
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.hardware.memory_telemetry import check_memory_headroom
from forge3d.project.manager import ProjectManager
from forge3d.texturing.ai_adapters import MvAdapterSdxlAdapter
from forge3d.texturing.ai_fusion import composite_hybrid_v4, project_mvadapter_views_to_uv
from forge3d.texturing.ai_worker_interface import MultiviewSynthRequest
from forge3d.texturing.baking import run_high_to_low_bake
from forge3d.texturing.materials import auto_infer_material_zones, synthesize_pbr_maps
from forge3d.texturing.pipeline import Phase5A2Pipeline
from forge3d.texturing.projection import extract_reference_foreground, project_multiview_references
from forge3d.texturing.quality_control import evaluate_and_correct_textures
from forge3d.texturing.schemas import (
    BakeConfig,
    MaterialZoneConfig,
    ProjectionConfig,
    ReferenceViewSpec,
    StylizedMaterialConfig,
    UvConfig,
    recommended_padding_px,
)
from forge3d.texturing.unseen_fill import complete_unseen_surfaces, dilate_into_gutter
from forge3d.texturing.uv_raster import rasterize_uv_position_normal
from forge3d.texturing.uv_unwrap import unwrap_proxy_with_xatlas

logger = logging.getLogger(__name__)

MV_VIEWS = ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"]

_SLOT_TO_PROJ_VIEW: dict[ReferenceSlotType, str] = {
    ReferenceSlotType.FRONT: "front",
    ReferenceSlotType.BACK: "back",
    ReferenceSlotType.LEFT: "left",
    ReferenceSlotType.RIGHT: "right",
    ReferenceSlotType.TOP: "top",
    ReferenceSlotType.BOTTOM: "bottom",
    ReferenceSlotType.THREE_QUARTER_FRONT: "front_left_3q",
    ReferenceSlotType.THREE_QUARTER_REAR: "rear_right_3q",
}

_HY3D_NATIVE_VIEWS = {"front", "left", "back", "right"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_texturing_cache_key(
    highres_glb: str | Path,
    proxy_glb: str | Path,
    ref_by_view: dict[str, Path],
    *,
    resolution: int,
    enable_ai_texturing: bool,
    art_style: str,
    asset_category: AssetCategory | str,
    pipeline_version: str = "desktop_tex_v2_hybrid_pbr",
) -> str:
    """Compute a deterministic cache key sensitive to ALL supplied reference images (incl. top/bottom)."""
    h = hashlib.sha256()
    h.update(pipeline_version.encode("utf-8"))
    cat_s = asset_category.value if isinstance(asset_category, AssetCategory) else str(asset_category)
    meta = f"|res={int(resolution)}|ai={int(bool(enable_ai_texturing))}|style={art_style}|cat={cat_s}|"
    h.update(meta.encode("utf-8"))
    for tag, mp in (("hi", Path(highres_glb)), ("prx", Path(proxy_glb))):
        if mp.exists():
            st = mp.stat()
            h.update(f"{tag}:{st.st_size}:{_sha256_file(mp)[:24]}|".encode("utf-8"))
        else:
            h.update(f"{tag}:missing|".encode("utf-8"))
    for vn in sorted(ref_by_view.keys()):
        rp = Path(ref_by_view[vn])
        if rp.exists():
            h.update(f"ref:{vn}:{_sha256_file(rp)}|".encode("utf-8"))
        else:
            h.update(f"ref:{vn}:missing|".encode("utf-8"))
    return h.hexdigest()[:32]


def _compute_ref_fg_luma_p90(ref_path: Path | None) -> float | None:
    if ref_path is None or not ref_path.exists():
        return None
    try:
        rgb_u8, fg, _ = extract_reference_foreground(ref_path, erode_px=2, exclude_interior_bg_holes=True)
        if not fg.any():
            return None
        f = rgb_u8[fg].astype(np.float32) / 255.0
        luma = 0.2126 * f[:, 0] + 0.7152 * f[:, 1] + 0.7152 * 0.0 + 0.0722 * f[:, 2]
        return float(np.percentile(luma, 90))
    except Exception:
        return None


def _prepare_clean_mvadapter_front_ref(ref_path: Path, out_path: Path) -> Path:
    """Composite foreground (excluding interior background holes!) onto neutral mid-gray (128,128,128).

    Prevents MV-Adapter SDXL from treating enclosed white spoke/handle openings as white painted surfaces.
    """
    try:
        rgb_u8, fg, _ = extract_reference_foreground(ref_path, erode_px=0, exclude_interior_bg_holes=True)
        canvas = np.full_like(rgb_u8, 128, dtype=np.uint8)
        canvas[fg] = rgb_u8[fg]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas).save(str(out_path))
        return out_path
    except Exception as exc:
        logger.warning("Failed to clean MV-Adapter front reference (%s); using raw ref.", exc)
        return ref_path


def _default_preset_for_category(category: AssetCategory) -> str:
    if category in (AssetCategory.VEHICLE_MECHANICAL, AssetCategory.WEAPON_EQUIPMENT, AssetCategory.PRECISION):
        return "weathered_metal"
    if category in (AssetCategory.ARCHITECTURE, AssetCategory.ENVIRONMENT):
        return "stone_concrete"
    if category in (AssetCategory.FURNITURE_PROP, AssetCategory.PROP):
        return "wood"
    if category == AssetCategory.VEGETATION:
        return "leaves_vegetation"
    if category == AssetCategory.APPAREL_ARMOR:
        return "leather"
    if category == AssetCategory.CREATURE:
        return "reptilian_scales"
    if category == AssetCategory.CHARACTER:
        return "human_skin"
    return "stone_concrete"


def _asset_material_hint(category: AssetCategory) -> str:
    if category == AssetCategory.CHARACTER:
        return "organic_character"
    if category == AssetCategory.CREATURE:
        return "organic_creature"
    if category == AssetCategory.ARCHITECTURE:
        return "architecture"
    if category == AssetCategory.VEGETATION:
        return "vegetation"
    return "hard_surface_prop"


def _build_universal_prompt(asset_name: str, category: AssetCategory, art_style: str) -> tuple[str, str]:
    style_clean = art_style.replace("_", " ").strip() or "stylized realistic"
    cat_clean = category.value.replace("_", " ").strip() or "3d prop"
    label = asset_name.replace("_", " ").strip() or cat_clean
    prompt = (
        f"{style_clean} 3d game asset texture of {label} ({cat_clean}), "
        "clean even diffuse studio lighting, faithful colors and material details matching reference, "
        "crisp surface relief, game-ready PBR albedo"
    )
    neg_prompt = (
        "watermark, text, logo, blurry, noisy, harsh directional shadows, blown-out specular highlights, "
        "deformed, duplicated parts, low contrast, background artifacts"
    )
    return prompt, neg_prompt


def resolve_mvadapter_model_dirs(models_dir: Path | None) -> dict[str, Path] | None:
    """Return local MV-Adapter + SDXL base + FP16 VAE directories if all exist, else None."""
    if models_dir is None:
        return None
    base = Path(models_dir)
    adapter_d = base / "huanngzh" / "mv-adapter"
    sdxl_d = base / "stabilityai" / "stable-diffusion-xl-base-1.0"
    vae_d = base / "madebyollin" / "sdxl-vae-fp16-fix"
    if adapter_d.exists() and sdxl_d.exists() and vae_d.exists():
        if (adapter_d / "mvadapter_ig2mv_sdxl.safetensors").exists() and (sdxl_d / "model_index.json").exists():
            return {"adapter": adapter_d, "sdxl_base": sdxl_d, "vae": vae_d}
    return None


def resolve_marigold_model_dirs(models_dir: Path | None) -> dict[str, Path]:
    """Return available installed local Marigold-IID diffusers directories (`lighting`, `appearance`)."""
    out: dict[str, Path] = {}
    if models_dir is None:
        return out
    base = Path(models_dir)
    lt_d = base / "prs-eth" / "marigold-iid-lighting-v1-1"
    ap_d = base / "prs-eth" / "marigold-iid-appearance-v1-1"
    if lt_d.exists() and (lt_d / "model_index.json").exists():
        out["lighting"] = lt_d
    if ap_d.exists() and (ap_d / "model_index.json").exists():
        out["appearance"] = ap_d
    return out


def is_mvadapter_ready(models_dir: Path | None, texture_worker_python: Path | None) -> tuple[bool, str]:
    """Report whether isolated .venv-tex + MV-Adapter local weights are ready."""
    if texture_worker_python is None or not Path(texture_worker_python).exists():
        return False, ".venv-tex not found"
    dirs = resolve_mvadapter_model_dirs(models_dir)
    if dirs is None:
        return False, "MV-Adapter / SDXL weights not installed"
    return True, "ready"


def _resolve_ref_image_path(project: ProjectManager, ref: ReferenceImageItem) -> Path | None:
    for rel in (ref.processed_rel_path, ref.original_rel_path):
        if rel:
            cand = project.root_dir / rel
            if cand.exists():
                return cand.resolve()
    return None


def _load_gray_float(path_str: str | None, target_hw: tuple[int, int]) -> np.ndarray | None:
    if not path_str or not Path(path_str).exists():
        return None
    with Image.open(path_str) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    out = (arr.astype(np.float32) / 65535.0) if arr.dtype == np.uint16 else (arr.astype(np.float32) / 255.0)
    if out.shape != target_hw:
        import cv2
        out = cv2.resize(out, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    return out


def _save_png(arr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(str(path))
    return str(path)


def _audit_glb_has_pbr_textures(glb_path: Path) -> dict[str, Any]:
    """Verify exported GLB contains valid glTF 2.0 textures, images & PBR materials (no empty clay)."""
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise RuntimeError(f"Exported file is not a valid binary GLB: {glb_path}")
    json_len = struct.unpack_from("<I", raw, 12)[0]
    json_type = struct.unpack_from("<I", raw, 16)[0]
    if json_type != 0x4E4F534A:
        raise RuntimeError(f"Malformed GLB JSON chunk in {glb_path}")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    n_mats = len(gltf.get("materials") or [])
    n_tex = len(gltf.get("textures") or [])
    n_imgs = len(gltf.get("images") or [])
    n_meshes = len(gltf.get("meshes") or [])
    has_uv0 = False
    for m in gltf.get("meshes") or []:
        for prim in m.get("primitives") or []:
            if "TEXCOORD_0" in (prim.get("attributes") or {}):
                has_uv0 = True
                break
    return {
        "file_size_bytes": len(raw),
        "meshes": n_meshes,
        "materials": n_mats,
        "textures": n_tex,
        "images": n_imgs,
        "has_uv0": has_uv0,
    }


def run_desktop_texturing_stage(
    bridge: BlenderBridge | None,
    *,
    get_bridge: Callable[[], BlenderBridge] | None = None,
    release_blender: Callable[[], None] | None = None,
    project: ProjectManager,
    asset_name: str,
    asset_category: AssetCategory,
    art_style: str,
    highres_glb_path: str | Path,
    working_proxy_glb_path: str | Path,
    output_dir: str | Path,
    static_refs: list[ReferenceImageItem],
    requested_resolution: int = 2048,
    enable_ai_texturing: bool = False,
    enable_marigold_delight: bool = False,
    enable_marigold_appearance: bool = False,
    seed: int = 42,
    mvadapter_steps: int = 25,
    mvadapter_resolution: int = 768,
    texture_worker_python: Path | None = None,
    models_dir: Path | None = None,
    gpu_manager: GpuResourceManager | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Execute complete UV unwrap -> Cycles bake -> AI/projection PBR synthesis -> validated GLB export."""
    t0 = time.perf_counter()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    hi_glb = Path(highres_glb_path).resolve()
    proxy_glb = Path(working_proxy_glb_path).resolve()
    gm = gpu_manager or GpuResourceManager()

    def _emit(msg: str, frac: float) -> None:
        if progress_cb:
            progress_cb(msg, frac)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Workflow cancelled by user.")

    # Resolution memory-headroom guard (4K -> 2K safe fallback if low VRAM/commit)
    eff_res = int(requested_resolution)
    if eff_res >= 4096:
        ok_mem, mem_msg, _snap = check_memory_headroom(min_vram_free_mb=2048.0, min_commit_free_mb=5120.0)
        if not ok_mem:
            logger.warning("Stepping bake resolution 4096->2048 due to memory headroom: %s", mem_msg)
            eff_res = 2048
    pad_px = recommended_padding_px(eff_res)

    def _get_br() -> BlenderBridge:
        if get_bridge is not None:
            return get_bridge()
        assert bridge is not None
        return bridge

    # 6A. UV Unwrap (MIT xatlas with Blender Smart UV fallback)
    _check_cancel()
    _emit(f"Unwrapping UVs ({eff_res}px atlas)…", 0.05)
    uv_res = unwrap_proxy_with_xatlas(
        proxy_glb,
        out_root / "uv",
        UvConfig(uv_method="xatlas", resolution=eff_res, padding_px=pad_px, allow_fallback_smart_uv=True, export_uv_layout_png=True),
        output_name="06_uv_proxy",
        fallback_bridge=_get_br(),
    )
    uv_glb = Path(uv_res.output_glb_path).resolve()

    # 6B. High-to-Low Cycles Baking
    _check_cancel()
    _emit(f"Baking high-to-low Cycles maps ({eff_res}px)…", 0.18)
    bake_cfg = BakeConfig(resolution=eff_res, padding_px=pad_px, ao_samples=24, prefer_gpu=True)
    bake_res = run_high_to_low_bake(
        _get_br(),
        hi_glb,
        uv_glb,
        out_root / "bakes",
        bake_cfg,
        cache_key="",
        use_cache=False,
        gpu_manager=gm,
        cancel_event=cancel_event,
        progress_cb=(lambda msg, p: _emit(msg, 0.18 + 0.25 * p)),
    )
    if not bake_res.components:
        raise RuntimeError("High-to-low Cycles bake produced zero component bake outputs.")
    primary_comp = bake_res.components[0]
    baked_maps = dict(primary_comp.maps)
    if not baked_maps.get("normal_tangent") or not Path(baked_maps["normal_tangent"]).exists():
        raise RuntimeError("Baked tangent-space normal map is missing.")

    # Style & zone configuration (universal, zero asset-specific hardcoding)
    style_mode = "realistic" if art_style in ("realistic", "semi_realistic") else "stylized"
    style_cfg = StylizedMaterialConfig(
        style_mode=style_mode,
        ao_policy="reference_projected",
        enable_auto_zone_inference=True,
        asset_hint=_asset_material_hint(asset_category),  # type: ignore[arg-type]
    )
    zcfg_base = MaterialZoneConfig(
        asset_name=asset_name,
        default_preset_id=_default_preset_for_category(asset_category),
        style_config=style_cfg,
        min_region_px=64,
    )

    # Map ALL supported project static canonical reference images (incl. top, bottom, 3/4)
    ref_by_view: dict[str, Path] = {}
    supplied_views: list[str] = []
    unused_views: list[str] = []
    for ref in static_refs:
        slot_name = ref.slot.value
        if float(getattr(ref, "weight", 1.0)) <= 0.0:
            unused_views.append(f"{slot_name} (weight=0)")
            continue
        vname = _SLOT_TO_PROJ_VIEW.get(ref.slot)
        if vname is None:
            unused_views.append(f"{slot_name} (detail/not-orthographic)")
            continue
        rp = _resolve_ref_image_path(project, ref)
        if rp is None:
            unused_views.append(f"{slot_name} (file missing)")
            continue
        supplied_views.append(vname)
        if vname not in ref_by_view:
            ref_by_view[vname] = rp

    geometry_used_views = [v for v in ref_by_view.keys() if v in _HY3D_NATIVE_VIEWS]
    tex_cache_key = compute_texturing_cache_key(
        hi_glb,
        uv_glb,
        ref_by_view,
        resolution=eff_res,
        enable_ai_texturing=bool(enable_ai_texturing),
        art_style=art_style,
        asset_category=asset_category,
    )
    cache_meta_path = out_root / "texturing_cache_meta.json"
    ref_fg_luma_p90 = _compute_ref_fg_luma_p90(
        ref_by_view.get("front") or (next(iter(ref_by_view.values())) if ref_by_view else None)
    )

    pbr_dir = out_root / "pbr_maps"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    texturing_mode = ""
    extra_note = ""
    mv_strip_views: dict[str, str] = {}
    maps_out: dict[str, str] = {}
    per_obj_export: dict[str, dict[str, Any]] = {}
    ai_conditioning_views: list[str] = []
    projected_user_views: list[str] = []
    per_view_coverage_pct: dict[str, float] = {}
    view_rotations_deg: dict[str, int] = {}
    suppressed_white_pct = 0.0
    quality_report_dict: dict[str, Any] = {}
    provenance_shares_pct: dict[str, float] = {}
    marigold_delight_used = False
    marigold_appearance_used = False
    marigold_peak_vram_mb = 0.0
    marigold_scalar_entries: list[dict[str, Any]] = []
    mg_dirs = resolve_marigold_model_dirs(models_dir)
    tex_py_ok = texture_worker_python is not None and Path(texture_worker_python).exists()

    # 6C. Path 1: Local AI MV-Adapter IG2MV SDXL + Direct Multi-View User Reference Fusion
    mv_dirs = resolve_mvadapter_model_dirs(models_dir) if enable_ai_texturing else None
    ai_ok, ai_why = is_mvadapter_ready(models_dir, texture_worker_python) if enable_ai_texturing else (False, "disabled")
    if enable_ai_texturing and ai_ok and mv_dirs is not None and "front" in ref_by_view:
        _check_cancel()
        all_render_views = list(dict.fromkeys(list(MV_VIEWS) + list(ref_by_view.keys())))
        _emit(f"Rendering {len(all_render_views)}-view geometry & projection conditioning…", 0.48)
        cond_dir = out_root / "mvadapter_cond"
        cond_dir.mkdir(parents=True, exist_ok=True)
        _get_br().execute_tool(
            "render_projection_views",
            {
                "glb_path": str(uv_glb),
                "output_dir": str(cond_dir),
                "views": all_render_views,
                "resolution": 768,
                "padding_factor": 1.10,
                "include_pos_normal_maps": True,
            },
            timeout=300.0,
        )
        # Release Cycles/Blender VRAM before launching .venv-tex MV-Adapter SDXL
        if release_blender is not None:
            release_blender()
        mv_cams = json.loads((cond_dir / "cameras.json").read_text(encoding="utf-8"))
        cams = mv_cams["cameras"]

        _check_cancel()
        _emit("Running local MV-Adapter IG2MV SDXL (.venv-tex, offline)…", 0.56)
        mv_out_dir = out_root / "mvadapter_views"
        mv_out_dir.mkdir(parents=True, exist_ok=True)
        prompt, neg_prompt = _build_universal_prompt(asset_name, asset_category, art_style)
        adapter = MvAdapterSdxlAdapter(
            adapter_dir=mv_dirs["adapter"],
            sdxl_base_dir=mv_dirs["sdxl_base"],
            vae_dir=mv_dirs["vae"],
            gpu_manager=gm,
            cpu_offload=True,
            python_exe=Path(texture_worker_python),  # type: ignore[arg-type]
        )
        try:
            adapter.load()
            _check_cancel()
            clean_front_ref = _prepare_clean_mvadapter_front_ref(
                ref_by_view["front"],
                mv_out_dir / "_mvadapter_clean_front.png",
            )
            resp = adapter.synthesize_multiview(
                MultiviewSynthRequest(
                    master_reference_path=str(clean_front_ref),
                    output_dir=str(mv_out_dir),
                    position_condition_paths={v: cams[v]["pos_png_path"] for v in MV_VIEWS},
                    normal_condition_paths={v: cams[v]["normal_png_path"] for v in MV_VIEWS},
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    views=MV_VIEWS,
                    resolution=int(mvadapter_resolution),
                    guidance_scale=3.0,
                    num_inference_steps=int(mvadapter_steps),
                    seed=int(seed),
                ),
                reference_conditioning_scale=1.0,
            )
            if not resp.ok:
                raise RuntimeError(f"MV-Adapter synthesis failed: {resp.error}")
            mv_strip_views = dict(resp.view_image_paths)
            ai_conditioning_views = ["front"]
        finally:
            adapter.unload()

        # Sequential Marigold-IID Lighting (delighting) & Appearance (roughness/metallic) AFTER MV-Adapter unload!
        if enable_marigold_delight and tex_py_ok and "lighting" in mg_dirs and ref_by_view:
            from forge3d.texturing.ai_adapters import MarigoldIidLightingAdapter
            from forge3d.texturing.ai_fusion import fuse_intrinsic_albedo
            from forge3d.texturing.ai_worker_interface import DelightRequest

            _check_cancel()
            _emit("Delighting reference views with local Marigold-IID Lighting…", 0.68)
            mg_lt_dir = out_root / "marigold_delit_refs"
            mg_lt_dir.mkdir(parents=True, exist_ok=True)
            lt_adapter = MarigoldIidLightingAdapter(
                model_dir=mg_dirs["lighting"],
                gpu_manager=gm,
                python_exe=Path(texture_worker_python),  # type: ignore[arg-type]
            )
            try:
                lt_adapter.load()
                delit_refs: dict[str, Path] = {}
                for vn, rp in ref_by_view.items():
                    _check_cancel()
                    alb_p = mg_lt_dir / f"{vn}_raw_albedo.png"
                    shd_p = mg_lt_dir / f"{vn}_shading.png"
                    res_p = mg_lt_dir / f"{vn}_residual.png"
                    dresp = lt_adapter.delight(
                        DelightRequest(
                            input_image_path=str(rp),
                            output_albedo_path=str(alb_p),
                            output_shading_path=str(shd_p),
                            output_residual_path=str(res_p),
                            denoising_steps=4,
                            seed=int(seed),
                        ),
                        ensemble_size=1,
                        processing_resolution=768,
                    )
                    if dresp.ok and alb_p.exists():
                        marigold_peak_vram_mb = max(marigold_peak_vram_mb, float(dresp.peak_vram_mb))
                        orig_u8, fg_m, _ = extract_reference_foreground(rp, erode_px=0, exclude_interior_bg_holes=True)
                        with Image.open(alb_p) as mim:
                            mg_alb_u8 = np.asarray(mim.convert("RGB"), dtype=np.uint8)
                        fused_u8 = fuse_intrinsic_albedo(orig_u8, mg_alb_u8, fg_m)
                        fused_p = mg_lt_dir / f"{vn}_delit_fused.png"
                        Image.fromarray(fused_u8).save(str(fused_p))
                        delit_refs[vn] = fused_p
                        marigold_delight_used = True
                    else:
                        delit_refs[vn] = rp
                if delit_refs:
                    ref_by_view = delit_refs
            except Exception as exc:
                logger.warning("Marigold-IID Lighting delighting skipped: %s", exc)
            finally:
                lt_adapter.unload()

        if enable_marigold_appearance and tex_py_ok and "appearance" in mg_dirs and ref_by_view:
            from forge3d.texturing.ai_adapters import MarigoldIidAppearanceAdapter
            from forge3d.texturing.ai_fusion import calibrate_marigold_scalar_map
            from forge3d.texturing.ai_worker_interface import MaterialEstimateRequest

            _check_cancel()
            _emit("Estimating PBR roughness/metallic with local Marigold-IID Appearance…", 0.74)
            mg_ap_dir = out_root / "marigold_appearance"
            mg_ap_dir.mkdir(parents=True, exist_ok=True)
            ap_adapter = MarigoldIidAppearanceAdapter(
                model_dir=mg_dirs["appearance"],
                gpu_manager=gm,
                python_exe=Path(texture_worker_python),  # type: ignore[arg-type]
            )
            try:
                ap_adapter.load()
                for vn, rp in ref_by_view.items():
                    if vn not in cams:
                        continue
                    _check_cancel()
                    alb_p = mg_ap_dir / f"{vn}_alb.png"
                    rgh_p = mg_ap_dir / f"{vn}_rough_raw.png"
                    met_p = mg_ap_dir / f"{vn}_metal_raw.png"
                    mresp = ap_adapter.estimate_materials(
                        MaterialEstimateRequest(
                            input_image_path=str(rp),
                            output_albedo_path=str(alb_p),
                            output_roughness_path=str(rgh_p),
                            output_metallic_path=str(met_p),
                            denoising_steps=4,
                            seed=int(seed),
                        ),
                        ensemble_size=1,
                        processing_resolution=768,
                    )
                    if mresp.ok and rgh_p.exists() and met_p.exists():
                        marigold_peak_vram_mb = max(marigold_peak_vram_mb, float(mresp.peak_vram_mb))
                        _, fg_m, _ = extract_reference_foreground(rp, erode_px=0, exclude_interior_bg_holes=True)
                        with Image.open(rgh_p) as rim:
                            r_f = np.asarray(rim.convert("L"), dtype=np.float32) / 255.0
                        with Image.open(met_p) as mim:
                            m_f = np.asarray(mim.convert("L"), dtype=np.float32) / 255.0
                        r_cal = calibrate_marigold_scalar_map(r_f, fg_m, kind="roughness")
                        m_cal = calibrate_marigold_scalar_map(m_f, fg_m, kind="metallic")
                        r_cp = mg_ap_dir / f"{vn}_rough_cal.png"
                        m_cp = mg_ap_dir / f"{vn}_metal_cal.png"
                        Image.fromarray(np.clip(np.round(r_cal * 255.0), 0, 255).astype(np.uint8)).save(str(r_cp))
                        Image.fromarray(np.clip(np.round(m_cal * 255.0), 0, 255).astype(np.uint8)).save(str(m_cp))
                        marigold_scalar_entries.append({
                            "domain_id": "global",
                            "view_name": vn,
                            "roughness_path": str(r_cp),
                            "metallic_path": str(m_cp),
                        })
                        marigold_appearance_used = True
            except Exception as exc:
                logger.warning("Marigold-IID Appearance estimation skipped: %s", exc)
            finally:
                ap_adapter.unload()

        _check_cancel()
        _emit("Fusing AI views with user references & synthesizing PBR maps…", 0.78)
        # Loop over ALL baked components (single-mesh assets write directly to pbr_dir;
        # multi-component GLBs get isolated per-component PBR atlases sharing the 1x MV-Adapter pass).
        multi_comp = len(bake_res.components) > 1
        per_obj_export: dict[str, dict[str, Any]] = {}
        agg_isl = 0
        w_direct = w_ai = w_hyb = w_fall = w_unr = w_white = w_r = w_m = w_mhi = w_ao = w_wood_bad = 0.0
        agg_r_std = 0.0
        agg_warnings: list[dict[str, Any]] = []
        agg_fixes: list[dict[str, Any]] = []
        seen_warn_codes: set[str] = set()
        seen_fix_codes: set[str] = set()
        largest_comp_isl = -1
        largest_comp_spec: dict[str, Any] | None = None
        agg_pvc: dict[str, float] = {}
        agg_rots: dict[str, int] = {}
        agg_sup_white: list[float] = []

        for ci, comp in enumerate(bake_res.components):
            _check_cancel()
            c_name = comp.component_name
            c_base = c_name.split(".")[0]
            c_safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in c_name).strip("_") or f"comp_{ci}"
            c_dir = (pbr_dir / c_safe) if multi_comp else pbr_dir
            c_dir.mkdir(parents=True, exist_ok=True)
            c_bakes = dict(comp.maps)
            c_isl_path = c_bakes["uv_island_mask"]
            with Image.open(c_isl_path) as iim:
                c_isl_mask = np.asarray(iim.convert("RGB"))[:, :, 0] > 127
            ch, cw = c_isl_mask.shape
            pos_ws, nrm_ws, anal_mask = rasterize_uv_position_normal(
                uv_glb, eff_res, object_name=c_name, use_smooth_normals=True
            )
            c_isl_mask = anal_mask | c_isl_mask
            c_isl_px = int(np.sum(c_isl_mask))
            ao_map = _load_gray_float(c_bakes.get("ao"), (ch, cw))
            if ao_map is None:
                ao_map = np.ones((ch, cw), dtype=np.float32)
            curv_map = _load_gray_float(c_bakes.get("curvature"), (ch, cw))
            cav_map = _load_gray_float(c_bakes.get("cavity"), (ch, cw))
            gbmin, gbmax = mv_cams["bbox_min"], mv_cams["bbox_max"]
            bbox_diag = float(np.linalg.norm(np.asarray(gbmax) - np.asarray(gbmin)))

            # A) Project 6-view MV-Adapter base (with white-hallucination suppression!)
            proj_mv = project_mvadapter_views_to_uv(
                pos_ws,
                nrm_ws,
                c_isl_mask,
                mv_strip_views,
                mv_cams,
                bbox_diag=bbox_diag,
                suppress_white_bg_hallucination=True,
                ref_fg_luma_p90=ref_fg_luma_p90,
            )
            agg_sup_white.append(float(proj_mv.get("suppressed_white_pct", 0.0)))

            # B) Project ALL supplied user references (incl. front/back/left/right/top/bottom/3Q)
            proj_user_specs = [
                ReferenceViewSpec(
                    view_name=vn,
                    image_path=str(vp),
                    priority="global",
                    domain_id="global",
                    weight_multiplier=(1.15 if vn in ("top", "bottom") else 1.0),
                )
                for vn, vp in ref_by_view.items()
                if vn in cams
            ]
            projected_user_views = [s.view_name for s in proj_user_specs]
            user_proj_cfg = ProjectionConfig(
                views=proj_user_specs,
                render_resolution=768,
                use_analytical_uv_raster=True,
                primary_view_name="front",
                projection_mode="weighted_average",
                use_edge_aware_registration=True,
                min_ndotv=0.14,
                angle_power=3.6,
                silhouette_erode_px=2,
                delight_specular_strength=0.35,
                enable_color_balancing=True,
            )
            proj_user = project_multiview_references(
                pos_ws,
                nrm_ws,
                c_isl_mask,
                user_proj_cfg,
                {"global": mv_cams},
                bbox_diag=bbox_diag,
            )
            for vn_c, cv_c in (proj_user.get("per_view_coverage_pct") or {}).items():
                agg_pvc[vn_c] = max(agg_pvc.get(vn_c, 0.0), float(cv_c))
            for rk, rv in (proj_user.get("registration") or {}).items():
                if rk.startswith("_meta_"):
                    continue
                vshort = rk.split(":", 1)[-1]
                if "rotation_deg" in rv:
                    agg_rots[vshort] = int(rv["rotation_deg"])

            # C) Hybrid fusion: real user refs take precedence over hallucinated AI views
            fused = composite_hybrid_v4(
                proj_user["albedo_f32"],
                proj_user["confidence"],
                proj_user["provenance"],
                proj_user["disagree_mask"],
                proj_mv["albedo_f32"],
                proj_mv["observed_mask"],
                c_isl_mask,
                high_conf_thresh=0.38,
                low_conf_thresh=0.14,
                feather_sigma=2.0,
            )
            if c_isl_px > largest_comp_isl:
                provenance_shares_pct = dict(fused.get("coverage_shares_pct") or {})
            any_obs = proj_user["observed_mask"] | proj_mv["observed_mask"]
            alb_full, prov_full, _ = complete_unseen_surfaces(
                fused["albedo_f32"],
                any_obs,
                fused["provenance_v4"],
                c_isl_mask,
                pos_ws,
                nrm_ws,
                bbox_diag=bbox_diag,
                zone_config=zcfg_base,
                ao_map=ao_map,
                enable_symmetry_fill=False,
                inpaint_radius_px=8,
            )
            zone_idx, eff_zcfg = auto_infer_material_zones(
                alb_full,
                c_isl_mask,
                curvature_map=curv_map,
                provenance=prov_full,
                style_config=style_cfg,
                num_clusters=10,
                min_region_px=64,
            )
            pbr = synthesize_pbr_maps(
                alb_full,
                c_isl_mask,
                zone_idx,
                eff_zcfg,
                ao_map=ao_map,
                curvature_map=curv_map,
                cavity_map=cav_map,
                provenance=prov_full,
            )
            if marigold_scalar_entries:
                try:
                    from forge3d.texturing.ai_fusion import project_scalar_pbr_maps

                    mg_proj = project_scalar_pbr_maps(
                        pos_ws,
                        nrm_ws,
                        c_isl_mask,
                        marigold_scalar_entries,
                        {"global": mv_cams},
                        bbox_diag=bbox_diag,
                    )
                    obs_m = mg_proj.get("observed_mask")
                    if obs_m is not None and np.any(obs_m):
                        r_base = pbr["roughness_u8"].astype(np.float32) / 255.0
                        m_base = pbr["metallic_u8"].astype(np.float32) / 255.0
                        r_mg = np.asarray(mg_proj["roughness_f32"], dtype=np.float32)
                        m_mg = np.asarray(mg_proj["metallic_f32"], dtype=np.float32)
                        r_bl = np.where(obs_m, 0.45 * r_base + 0.55 * r_mg, r_base)
                        m_bl = np.where(obs_m, 0.45 * m_base + 0.55 * m_mg, m_base)
                        pbr["roughness_u8"] = np.clip(np.round(r_bl * 255.0), 0, 255).astype(np.uint8)
                        pbr["metallic_u8"] = np.clip(np.round(m_bl * 255.0), 0, 255).astype(np.uint8)
                        pbr["orm_rgb"][:, :, 1] = pbr["roughness_u8"]
                        pbr["orm_rgb"][:, :, 2] = pbr["metallic_u8"]
                except Exception as exc:
                    logger.warning("Marigold scalar PBR projection blend skipped: %s", exc)
            pbr, qc_rep = evaluate_and_correct_textures(
                pbr,
                c_isl_mask,
                prov_full,
                asset_category=asset_category.value,
                supplied_views=supplied_views,
                geometry_used_views=geometry_used_views,
                ai_conditioning_views=ai_conditioning_views,
                projected_views=projected_user_views,
                unused_views=unused_views,
                per_view_coverage_pct=dict(proj_user.get("per_view_coverage_pct") or {}),
                view_rotations_deg=agg_rots,
                ref_fg_luma_p90=ref_fg_luma_p90,
                enable_auto_corrections=True,
            )
            (c_dir / "quality_report.json").write_text(json.dumps(qc_rep.model_dump(mode="json"), indent=2), encoding="utf-8")

            c_maps = {
                "base_color": _save_png(dilate_into_gutter(pbr["base_color_rgb"], c_isl_mask, pad_px), c_dir / "base_color.png"),
                "normal_tangent": str(c_bakes["normal_tangent"]),
                "ao": _save_png(pbr["ao_u8"], c_dir / "ao.png"),
                "roughness": _save_png(dilate_into_gutter(pbr["roughness_u8"], c_isl_mask, pad_px), c_dir / "roughness.png"),
                "metallic": _save_png(dilate_into_gutter(pbr["metallic_u8"], c_isl_mask, pad_px), c_dir / "metallic.png"),
                "orm": _save_png(dilate_into_gutter(pbr["orm_rgb"], c_isl_mask, pad_px), c_dir / "orm.png"),
                "material_zones": _save_png(dilate_into_gutter(pbr["material_zones_rgb"], c_isl_mask, max(2, pad_px // 2)), c_dir / "material_zones.png"),
                "provenance": _save_png(dilate_into_gutter(pbr["provenance_rgb"], c_isl_mask, max(2, pad_px // 2)), c_dir / "provenance.png"),
            }
            for req_k in ("base_color", "normal_tangent", "orm"):
                mp = Path(c_maps[req_k])
                if not mp.exists() or mp.stat().st_size < 1024:
                    raise RuntimeError(f"Component '{c_name}' missing required map '{req_k}': {mp}")

            exp_spec = {
                "base_color": c_maps["base_color"],
                "normal_tangent": c_maps["normal_tangent"],
                "orm": c_maps["orm"],
                "normal_strength": style_cfg.normal_strength,
            }
            per_obj_export[c_base] = exp_spec
            if c_isl_px > largest_comp_isl:
                largest_comp_isl = c_isl_px
                largest_comp_spec = exp_spec
                maps_out = c_maps
                quality_report_dict = qc_rep.model_dump(mode="json")

            wt = float(max(1, c_isl_px))
            agg_isl += max(1, c_isl_px)
            w_direct += qc_rep.direct_reference_pct * wt
            w_ai += qc_rep.ai_generated_pct * wt
            w_hyb += qc_rep.hybrid_blended_pct * wt
            w_fall += qc_rep.fallback_fill_pct * wt
            w_unr += qc_rep.unresolved_pct * wt
            w_white += qc_rep.white_contamination_pct * wt
            w_r += qc_rep.roughness_mean * wt
            w_m += qc_rep.metallic_mean * wt
            w_mhi += qc_rep.metallic_high_pct * wt
            w_ao += qc_rep.ao_mean * wt
            w_wood_bad += qc_rep.warm_wood_metallic_pct * wt
            agg_r_std = max(agg_r_std, qc_rep.roughness_std)
            for w_it in qc_rep.warnings:
                if w_it.code not in seen_warn_codes:
                    seen_warn_codes.add(w_it.code)
                    agg_warnings.append(w_it.model_dump(mode="json"))
            for c_it in qc_rep.auto_corrections:
                if c_it.code not in seen_fix_codes:
                    seen_fix_codes.add(c_it.code)
                    agg_fixes.append(c_it.model_dump(mode="json"))

        per_view_coverage_pct = agg_pvc
        view_rotations_deg = agg_rots
        suppressed_white_pct = round(sum(agg_sup_white) / max(1, len(agg_sup_white)), 2)
        if multi_comp and agg_isl > 0:
            quality_report_dict.update({
                "direct_reference_pct": round(w_direct / agg_isl, 2),
                "ai_generated_pct": round(w_ai / agg_isl, 2),
                "hybrid_blended_pct": round(w_hyb / agg_isl, 2),
                "fallback_fill_pct": round(w_fall / agg_isl, 2),
                "unresolved_pct": round(w_unr / agg_isl, 3),
                "white_contamination_pct": round(w_white / agg_isl, 2),
                "roughness_mean": round(w_r / agg_isl, 3),
                "roughness_std": round(agg_r_std, 3),
                "metallic_mean": round(w_m / agg_isl, 3),
                "metallic_high_pct": round(w_mhi / agg_isl, 2),
                "ao_mean": round(w_ao / agg_isl, 3),
                "warm_wood_metallic_pct": round(w_wood_bad / agg_isl, 2),
                "per_view_coverage_pct": per_view_coverage_pct,
                "view_rotations_deg": view_rotations_deg,
                "warnings": agg_warnings,
                "auto_corrections": agg_fixes,
            })
            (pbr_dir / "quality_report.json").write_text(json.dumps(quality_report_dict, indent=2), encoding="utf-8")
        if largest_comp_spec is not None:
            per_obj_export["*"] = largest_comp_spec
        texturing_mode = "ai_mvadapter_hybrid_pbr"
    elif ref_by_view:
        # 6C. Path 2: Deterministic multi-view reference projection & delighting (incl. top/bottom/3Q)
        _check_cancel()
        if enable_ai_texturing and not ai_ok:
            extra_note = f" (AI texturing unavailable: {ai_why}; used multi-view projection)"
        _emit(f"Projecting {len(ref_by_view)} multi-view reference(s) & synthesizing PBR maps…", 0.58)
        projected_user_views = list(ref_by_view.keys())
        proj_cfg = ProjectionConfig(
            views=[
                ReferenceViewSpec(
                    view_name=vn,
                    image_path=str(vp),
                    priority="global",
                    domain_id="global",
                    weight_multiplier=(1.15 if vn in ("top", "bottom") else 1.0),
                )
                for vn, vp in ref_by_view.items()
            ],
            render_resolution=1024,
            use_analytical_uv_raster=True,
            use_edge_aware_registration=True,
            primary_view_name="front" if "front" in ref_by_view else next(iter(ref_by_view.keys())),
        )
        pipe_proj = Phase5A2Pipeline(_get_br())
        cams_by_dom, bbox_diag = pipe_proj.render_projection_domains(
            uv_glb,
            out_root / "projection_cache",
            proj_cfg,
        )
        tex_comp = pipe_proj.texture_component(
            component_name=primary_comp.component_name,
            uv_proxy_glb_path=uv_glb,
            baked_maps=baked_maps,
            output_dir=pbr_dir,
            projection_config=proj_cfg,
            zone_config=zcfg_base,
            cameras_by_domain=cams_by_dom,
            bbox_diag=bbox_diag,
            resolution=eff_res,
            padding_px=pad_px,
            shared_f32_cache_dir=out_root / "_f32_cache",
        )
        maps_out = dict(tex_comp.maps)
        if tex_comp.coverage is not None:
            for rk, rv in (tex_comp.coverage.per_view_registration or {}).items():
                if rk.startswith("_meta_"):
                    continue
                vshort = rk.split(":", 1)[-1]
                if "uv_coverage_pct" in rv:
                    per_view_coverage_pct[vshort] = float(rv["uv_coverage_pct"])
                if "rotation_deg" in rv:
                    view_rotations_deg[vshort] = int(rv["rotation_deg"])
        texturing_mode = "multiview_projection_pbr"
        # Run lightweight QC on produced PNG maps
        isl_path = baked_maps["uv_island_mask"]
        with Image.open(isl_path) as iim:
            island_mask_qc = np.asarray(iim.convert("RGB"))[:, :, 0] > 127
        bc_arr = np.asarray(Image.open(maps_out["base_color"]).convert("RGB"))
        r_arr = np.asarray(Image.open(maps_out["roughness"]).convert("L"))
        m_arr = np.asarray(Image.open(maps_out["metallic"]).convert("L"))
        ao_arr = np.asarray(Image.open(maps_out["ao"]).convert("L"))
        orm_arr = np.asarray(Image.open(maps_out["orm"]).convert("RGB"))
        pbr_qc_in = {
            "base_color_rgb": bc_arr,
            "roughness_u8": r_arr,
            "metallic_u8": m_arr,
            "ao_u8": ao_arr,
            "orm_rgb": orm_arr,
        }
        pbr_qc_out, qc_rep = evaluate_and_correct_textures(
            pbr_qc_in,
            island_mask_qc,
            None,
            asset_category=asset_category.value,
            supplied_views=supplied_views,
            geometry_used_views=geometry_used_views,
            ai_conditioning_views=[],
            projected_views=projected_user_views,
            unused_views=unused_views,
            per_view_coverage_pct=per_view_coverage_pct,
            view_rotations_deg=view_rotations_deg,
            ref_fg_luma_p90=ref_fg_luma_p90,
            enable_auto_corrections=True,
        )
        if qc_rep.auto_corrections:
            maps_out["roughness"] = _save_png(dilate_into_gutter(pbr_qc_out["roughness_u8"], island_mask_qc, pad_px), pbr_dir / "roughness.png")
            maps_out["metallic"] = _save_png(dilate_into_gutter(pbr_qc_out["metallic_u8"], island_mask_qc, pad_px), pbr_dir / "metallic.png")
            maps_out["orm"] = _save_png(dilate_into_gutter(pbr_qc_out["orm_rgb"], island_mask_qc, pad_px), pbr_dir / "orm.png")
        quality_report_dict = qc_rep.model_dump(mode="json")
        (pbr_dir / "quality_report.json").write_text(json.dumps(quality_report_dict, indent=2), encoding="utf-8")
    else:
        # 6C. Path 3: Mesh-only neutral PBR synthesis using baked AO/curvature/cavity
        _check_cancel()
        _emit("Synthesizing PBR maps from baked geometry…", 0.65)
        isl_path = baked_maps["uv_island_mask"]
        with Image.open(isl_path) as iim:
            island_mask = np.asarray(iim.convert("RGB"))[:, :, 0] > 127
        h, w = island_mask.shape
        ao_map = _load_gray_float(baked_maps.get("ao"), (h, w))
        if ao_map is None:
            ao_map = np.ones((h, w), dtype=np.float32)
        curv_map = _load_gray_float(baked_maps.get("curvature"), (h, w))
        cav_map = _load_gray_float(baked_maps.get("cavity"), (h, w))
        neutral_alb = np.full((h, w, 3), 0.62, dtype=np.float32)
        zone_idx = np.zeros((h, w), dtype=np.int32)
        prov = np.where(island_mask, 6, 0).astype(np.uint8)
        pbr = synthesize_pbr_maps(
            neutral_alb,
            island_mask,
            zone_idx,
            zcfg_base,
            ao_map=ao_map,
            curvature_map=curv_map,
            cavity_map=cav_map,
            provenance=prov,
        )
        maps_out = {
            "base_color": _save_png(dilate_into_gutter(pbr["base_color_rgb"], island_mask, pad_px), pbr_dir / "base_color.png"),
            "normal_tangent": str(baked_maps["normal_tangent"]),
            "ao": _save_png(pbr["ao_u8"], pbr_dir / "ao.png"),
            "roughness": _save_png(dilate_into_gutter(pbr["roughness_u8"], island_mask, pad_px), pbr_dir / "roughness.png"),
            "metallic": _save_png(dilate_into_gutter(pbr["metallic_u8"], island_mask, pad_px), pbr_dir / "metallic.png"),
            "orm": _save_png(dilate_into_gutter(pbr["orm_rgb"], island_mask, pad_px), pbr_dir / "orm.png"),
        }
        texturing_mode = "baked_clay_pbr"

    # Strict validation: textures must genuinely exist on disk (> 1 KB)
    for req_k in ("base_color", "normal_tangent", "orm"):
        mp = Path(maps_out.get(req_k, ""))
        if not mp.exists() or mp.stat().st_size < 1024:
            raise RuntimeError(f"Texturing stage failed validation: '{req_k}' missing or empty ({mp}).")

    if len(bake_res.components) > 1 and texturing_mode in ("multiview_projection_pbr", "baked_clay_pbr"):
        # For non-AI paths on multi-component meshes, ensure valid primary texture fallback
        logger.info("Multi-component mesh (%d parts) used '%s' primary atlas.", len(bake_res.components), texturing_mode)

    # 6D. Export textured PBR GLB with embedded Base Color, Normal & shared packed ORM
    _check_cancel()
    _emit("Exporting textured PBR GLB…", 0.90)
    out_glb = out_root / "06_textured_pbr.glb"
    export_tex_map = (
        per_obj_export
        if (texturing_mode == "ai_mvadapter_hybrid_pbr" and per_obj_export)
        else {
            "*": {
                "base_color": maps_out["base_color"],
                "normal_tangent": maps_out["normal_tangent"],
                "orm": maps_out["orm"],
                "normal_strength": style_cfg.normal_strength,
            }
        }
    )
    exp_res = Phase5A2Pipeline(_get_br()).export_pbr_glb(
        uv_glb,
        out_glb,
        export_tex_map,
        run_godot_verify=False,
    )
    if not out_glb.exists() or out_glb.stat().st_size < 1024:
        raise RuntimeError(f"Exported textured GLB missing or empty: {out_glb}")
    audit = _audit_glb_has_pbr_textures(out_glb)
    if not audit["has_uv0"] or audit["materials"] < 1 or audit["textures"] < 1 or audit["images"] < 1:
        raise RuntimeError(
            f"Exported textured GLB failed material/texture validation: {audit}"
        )

    reference_utilization = {
        "supplied_views": supplied_views,
        "geometry_used_views": geometry_used_views,
        "ai_conditioning_views": ai_conditioning_views,
        "projected_user_views": projected_user_views,
        "unused_views": unused_views,
        "per_view_coverage_pct": per_view_coverage_pct,
        "view_rotations_deg": view_rotations_deg,
        "suppressed_white_pct": round(suppressed_white_pct, 2),
        "provenance_shares_pct": provenance_shares_pct,
    }
    cache_meta = {
        "cache_key": tex_cache_key,
        "texturing_mode": texturing_mode,
        "effective_resolution": eff_res,
        "reference_paths": {k: str(v) for k, v in ref_by_view.items()},
        "reference_utilization": reference_utilization,
    }
    cache_meta_path.write_text(json.dumps(cache_meta, indent=2), encoding="utf-8")

    _emit("Texturing complete.", 1.0)
    return {
        "ok": True,
        "texturing_mode": texturing_mode,
        "texturing_cache_key": tex_cache_key,
        "note": extra_note,
        "effective_resolution": eff_res,
        "native_ai_resolution": int(mvadapter_resolution) if texturing_mode == "ai_mvadapter_hybrid_pbr" else 0,
        "output_texture_resolution": int(eff_res),
        "is_upscaled_from_native": bool(texturing_mode == "ai_mvadapter_hybrid_pbr" and eff_res > int(mvadapter_resolution)),
        "marigold_delight_used": bool(marigold_delight_used),
        "marigold_appearance_used": bool(marigold_appearance_used),
        "marigold_peak_vram_mb": round(float(marigold_peak_vram_mb), 1),
        "uv_method": uv_res.uv_method_used,
        "uv_proxy_glb": str(uv_glb),
        "textured_glb": str(out_glb),
        "maps": maps_out,
        "mvadapter_views": mv_strip_views,
        "bake_device": bake_res.device_used,
        "glb_audit": audit,
        "reference_utilization": reference_utilization,
        "quality_report": quality_report_dict,
        "export_report": exp_res.get("export"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
