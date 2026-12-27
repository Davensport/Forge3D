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
from forge3d.texturing.ai_fusion import project_mvadapter_views_to_uv
from forge3d.texturing.ai_worker_interface import MultiviewSynthRequest
from forge3d.texturing.baking import run_high_to_low_bake
from forge3d.texturing.materials import auto_infer_material_zones, synthesize_pbr_maps
from forge3d.texturing.pipeline import Phase5A2Pipeline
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
}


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

    # Map project static canonical reference images
    ref_by_view: dict[str, Path] = {}
    for ref in static_refs:
        vname = _SLOT_TO_PROJ_VIEW.get(ref.slot)
        if vname and vname not in ref_by_view:
            rp = _resolve_ref_image_path(project, ref)
            if rp is not None:
                ref_by_view[vname] = rp

    pbr_dir = out_root / "pbr_maps"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    texturing_mode = ""
    extra_note = ""
    mv_strip_views: dict[str, str] = {}
    maps_out: dict[str, str] = {}

    # 6C. Path 1: Local AI MV-Adapter IG2MV SDXL (when enabled + installed + Front ref available)
    mv_dirs = resolve_mvadapter_model_dirs(models_dir) if enable_ai_texturing else None
    ai_ok, ai_why = is_mvadapter_ready(models_dir, texture_worker_python) if enable_ai_texturing else (False, "disabled")
    if enable_ai_texturing and ai_ok and mv_dirs is not None and "front" in ref_by_view:
        _check_cancel()
        _emit("Rendering 6-view MV-Adapter position & normal conditioning…", 0.48)
        cond_dir = out_root / "mvadapter_cond"
        cond_dir.mkdir(parents=True, exist_ok=True)
        _get_br().execute_tool(
            "render_projection_views",
            {
                "glb_path": str(uv_glb),
                "output_dir": str(cond_dir),
                "views": MV_VIEWS,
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
            resp = adapter.synthesize_multiview(
                MultiviewSynthRequest(
                    master_reference_path=str(ref_by_view["front"]),
                    output_dir=str(mv_out_dir),
                    position_condition_paths={v: cams[v]["pos_png_path"] for v in MV_VIEWS},
                    normal_condition_paths={v: cams[v]["normal_png_path"] for v in MV_VIEWS},
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    views=MV_VIEWS,
                    resolution=768,
                    guidance_scale=3.0,
                    num_inference_steps=25,
                    seed=42,
                ),
                reference_conditioning_scale=1.0,
            )
            if not resp.ok:
                raise RuntimeError(f"MV-Adapter synthesis failed: {resp.error}")
            mv_strip_views = dict(resp.view_image_paths)
        finally:
            adapter.unload()

        _check_cancel()
        _emit("Projecting 6 AI views & synthesizing PBR maps…", 0.78)
        isl_path = baked_maps["uv_island_mask"]
        with Image.open(isl_path) as iim:
            island_mask = np.asarray(iim.convert("RGB"))[:, :, 0] > 127
        h, w = island_mask.shape
        pos_ws, nrm_ws, anal_mask = rasterize_uv_position_normal(
            uv_glb, eff_res, object_name=primary_comp.component_name, use_smooth_normals=True
        )
        island_mask = anal_mask | island_mask
        ao_map = _load_gray_float(baked_maps.get("ao"), (h, w))
        if ao_map is None:
            ao_map = np.ones((h, w), dtype=np.float32)
        curv_map = _load_gray_float(baked_maps.get("curvature"), (h, w))
        cav_map = _load_gray_float(baked_maps.get("cavity"), (h, w))
        gbmin, gbmax = mv_cams["bbox_min"], mv_cams["bbox_max"]
        bbox_diag = float(np.linalg.norm(np.asarray(gbmax) - np.asarray(gbmin)))

        proj_mv = project_mvadapter_views_to_uv(
            pos_ws, nrm_ws, island_mask, mv_strip_views, mv_cams, bbox_diag=bbox_diag
        )
        alb_obs = proj_mv["albedo_f32"]
        obs_mask = proj_mv["observed_mask"]
        prov = np.where(obs_mask, 2, 0).astype(np.uint8)
        alb_full, prov_full, _ = complete_unseen_surfaces(
            alb_obs,
            obs_mask,
            prov,
            island_mask,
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
            island_mask,
            curvature_map=curv_map,
            provenance=prov_full,
            style_config=style_cfg,
            min_region_px=64,
        )
        pbr = synthesize_pbr_maps(
            alb_full,
            island_mask,
            zone_idx,
            eff_zcfg,
            ao_map=ao_map,
            curvature_map=curv_map,
            cavity_map=cav_map,
            provenance=prov_full,
        )
        maps_out = {
            "base_color": _save_png(dilate_into_gutter(pbr["base_color_rgb"], island_mask, pad_px), pbr_dir / "base_color.png"),
            "normal_tangent": str(baked_maps["normal_tangent"]),
            "ao": _save_png(pbr["ao_u8"], pbr_dir / "ao.png"),
            "roughness": _save_png(dilate_into_gutter(pbr["roughness_u8"], island_mask, pad_px), pbr_dir / "roughness.png"),
            "metallic": _save_png(dilate_into_gutter(pbr["metallic_u8"], island_mask, pad_px), pbr_dir / "metallic.png"),
            "orm": _save_png(dilate_into_gutter(pbr["orm_rgb"], island_mask, pad_px), pbr_dir / "orm.png"),
            "material_zones": _save_png(dilate_into_gutter(pbr["material_zones_rgb"], island_mask, max(2, pad_px // 2)), pbr_dir / "material_zones.png"),
            "provenance": _save_png(dilate_into_gutter(pbr["provenance_rgb"], island_mask, max(2, pad_px // 2)), pbr_dir / "provenance.png"),
        }
        texturing_mode = "ai_mvadapter_pbr"
    elif ref_by_view:
        # 6C. Path 2: Deterministic multi-view reference projection & delighting
        _check_cancel()
        if enable_ai_texturing and not ai_ok:
            extra_note = f" (AI texturing unavailable: {ai_why}; used multi-view projection)"
        _emit("Projecting multi-view references & synthesizing PBR maps…", 0.58)
        proj_cfg = ProjectionConfig(
            views=[
                ReferenceViewSpec(view_name=vn, image_path=str(vp), priority="global", domain_id="global")
                for vn, vp in ref_by_view.items()
            ],
            render_resolution=1024,
            use_analytical_uv_raster=True,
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
        texturing_mode = "multiview_projection_pbr"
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

    # 6D. Export textured PBR GLB with embedded Base Color, Normal & shared packed ORM
    _check_cancel()
    _emit("Exporting textured PBR GLB…", 0.90)
    out_glb = out_root / "06_textured_pbr.glb"
    exp_res = Phase5A2Pipeline(_get_br()).export_pbr_glb(
        uv_glb,
        out_glb,
        {
            "*": {
                "base_color": maps_out["base_color"],
                "normal_tangent": maps_out["normal_tangent"],
                "orm": maps_out["orm"],
                "normal_strength": style_cfg.normal_strength,
            }
        },
        run_godot_verify=False,
    )
    if not out_glb.exists() or out_glb.stat().st_size < 1024:
        raise RuntimeError(f"Exported textured GLB missing or empty: {out_glb}")
    audit = _audit_glb_has_pbr_textures(out_glb)
    if not audit["has_uv0"] or audit["materials"] < 1 or audit["textures"] < 1 or audit["images"] < 1:
        raise RuntimeError(
            f"Exported textured GLB failed material/texture validation: {audit}"
        )

    _emit("Texturing complete.", 1.0)
    return {
        "ok": True,
        "texturing_mode": texturing_mode,
        "note": extra_note,
        "effective_resolution": eff_res,
        "uv_method": uv_res.uv_method_used,
        "uv_proxy_glb": str(uv_glb),
        "textured_glb": str(out_glb),
        "maps": maps_out,
        "mvadapter_views": mv_strip_views,
        "bake_device": bake_res.device_used,
        "glb_audit": audit,
        "export_report": exp_res.get("export"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
