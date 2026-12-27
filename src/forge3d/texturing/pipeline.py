"""Cancellable, checkpointed Phase 5A.1 pipeline chaining Proxy -> UV -> Bake -> Godot Verify."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

from forge3d.blender.bridge import BlenderBridge
from forge3d.config.settings import atomic_write_text
from forge3d.core.database import ProjectDatabase
from forge3d.core.models import new_id, utc_now_iso
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.baking import compute_stage_cache_key, run_high_to_low_bake
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke
from forge3d.texturing.mesh_prep import generate_versioned_proxy
from forge3d.texturing.schemas import BakeConfig, Phase5A1AssetManifest, ProxyConfig, UvConfig
from forge3d.texturing.uv_unwrap import unwrap_proxy_with_xatlas


class Phase5A1Pipeline:
    """Runs non-destructive Phase 5A.1 preparation on immutable high-poly masters."""

    def __init__(
        self,
        bridge: BlenderBridge,
        *,
        gpu_manager: GpuResourceManager | None = None,
        godot_exe: Path | None = None,
    ) -> None:
        self.bridge = bridge
        self.gpu_manager = gpu_manager
        self.godot_exe = godot_exe

    def run(
        self,
        *,
        asset_name: str,
        master_glb_path: str | Path,
        output_dir: str | Path,
        proxy_config: ProxyConfig,
        uv_config: UvConfig,
        bake_config: BakeConfig,
        assembly_mode: str = "single_or_merged",
        component_hashes: dict[str, str] | None = None,
        expected_sockets: list[str] | None = None,
        expected_components: list[str] | None = None,
        render_silhouette_check: bool = True,
        project_db: ProjectDatabase | None = None,
        target_id: str = "",
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> Phase5A1AssetManifest:
        src = Path(master_glb_path).resolve()
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        master_sha = compute_file_sha256(src)
        key = compute_stage_cache_key(master_sha, proxy_config, uv_config, bake_config)

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Phase 5A.1 pipeline cancelled.")

        _check_cancel()
        if progress_cb:
            progress_cb("Generating optimized baking proxy", 0.1)
        proxy_res = generate_versioned_proxy(
            self.bridge,
            src,
            out_root / "proxy",
            proxy_config,
            proxy_name="proxy",
            verify_immutable_sha=True,
            render_silhouette_check=render_silhouette_check,
        )

        _check_cancel()
        if progress_cb:
            progress_cb("Unwrapping proxy UVs", 0.35)
        uv_res = unwrap_proxy_with_xatlas(
            proxy_res.output_glb_path,
            out_root / "uv",
            uv_config,
            output_name="proxy_uv",
            fallback_bridge=self.bridge,
        )

        _check_cancel()
        if progress_cb:
            progress_cb("Baking high-to-low Cycles maps", 0.55)
        bake_res = run_high_to_low_bake(
            self.bridge,
            src,
            uv_res.output_glb_path,
            out_root / "bakes",
            bake_config,
            exported_baked_glb_path=out_root / "export" / f"{asset_name}_baked_proxy.glb",
            cache_key=key.combined_key,
            use_cache=True,
            gpu_manager=self.gpu_manager,
            cancel_event=cancel_event,
            progress_cb=(lambda msg, p: progress_cb(msg, 0.55 + 0.30 * p)) if progress_cb else None,
        )

        _check_cancel()
        if progress_cb:
            progress_cb("Verifying glTF / Godot compatibility", 0.90)
        godot_res = None
        if bake_res.exported_baked_glb_path:
            godot_res = run_godot_headless_import_smoke(
                bake_res.exported_baked_glb_path,
                self.godot_exe,
                expected_sockets=expected_sockets,
                expected_components=expected_components,
            )

        manifest = Phase5A1AssetManifest(
            asset_name=asset_name,
            master_glb_path=str(src),
            master_sha256=master_sha,
            assembly_mode="modular_rigid" if assembly_mode == "modular_rigid" else "single_or_merged",
            component_hashes=dict(component_hashes or {"root": master_sha}),
            cache_key=key.combined_key,
            proxy=proxy_res,
            uv=uv_res,
            bake=bake_res,
            godot_verification=godot_res,
        )
        atomic_write_text(
            out_root / "phase5a1_manifest.json",
            json.dumps(manifest.model_dump(mode="json"), indent=2),
            keep_backup=False,
        )

        if project_db is not None:
            now = utc_now_iso()
            maps_flat = {c.component_name: c.maps for c in bake_res.components}
            project_db.upsert_texture_set(
                {
                    "id": new_id("tex"),
                    "target_id": target_id or asset_name,
                    "uv_method": uv_res.uv_method_used,
                    "proxy_mesh_path": bake_res.exported_baked_glb_path or uv_res.output_glb_path,
                    "high_poly_sha256": master_sha,
                    "resolution": bake_res.resolution,
                    "maps_json": json.dumps(maps_flat),
                    "generation_source": "procedural",
                    "material_zones_json": "{}",
                    "created_at": now,
                    "updated_at": now,
                }
            )

        if progress_cb:
            progress_cb("Phase 5A.1 complete", 1.0)
        return manifest


# ---------------------------------------------------------------------------
# Phase 5A.2 Universal Multi-View Projection, Delighting & PBR Material Pipeline
# ---------------------------------------------------------------------------

def _load_gray_float(path_str: str | None, target_hw: tuple[int, int]) -> np.ndarray | None:
    import numpy as np
    from PIL import Image

    if not path_str or not Path(path_str).exists():
        return None
    with Image.open(path_str) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    else:
        out = arr.astype(np.float32) / 255.0
    if out.shape != target_hw:
        import cv2
        out = cv2.resize(out, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    return out


def _save_png(arr: "np.ndarray", path: Path) -> str:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(str(path))
    return str(path)


def _ensure_raw_f32_from_exr(bridge: BlenderBridge, exr_path: str | Path, out_f32_path: Path) -> Path:
    exr_p = Path(exr_path).resolve()
    if out_f32_path.exists() and out_f32_path.stat().st_size > 1000:
        return out_f32_path
    out_f32_path.parent.mkdir(parents=True, exist_ok=True)
    bridge.execute_tool(
        "export_exr_to_raw_f32",
        {"exr_path": str(exr_p), "out_f32_path": str(out_f32_path)},
        timeout=180.0,
    )
    return out_f32_path


class Phase5A2Pipeline:
    """Reuses immutable masters & cached 5A.1 bakes to produce textured PBR assets & Godot exports."""

    def __init__(self, bridge: BlenderBridge, *, godot_exe: Path | None = None) -> None:
        self.bridge = bridge
        self.godot_exe = godot_exe

    def texture_component(
        self,
        *,
        component_name: str,
        uv_proxy_glb_path: str | Path,
        baked_maps: dict[str, str],
        output_dir: str | Path,
        projection_config: "ProjectionConfig",
        zone_config: "MaterialZoneConfig",
        cameras_by_domain: dict[str, dict],
        bbox_diag: float,
        resolution: int | None = None,
        padding_px: int | None = None,
        return_stage_albedos: bool = False,
        shared_f32_cache_dir: str | Path | None = None,
    ) -> "ComponentTexturingResult":
        import time
        import numpy as np
        from PIL import Image

        from forge3d.texturing.delighting import delight_uv_albedo
        from forge3d.texturing.materials import classify_material_zones, synthesize_pbr_maps
        from forge3d.texturing.projection import load_raw_f32_buffer, project_multiview_references
        from forge3d.texturing.schemas import (
            ComponentTexturingResult,
            recommended_padding_px,
        )
        from forge3d.texturing.unseen_fill import (
            complete_unseen_surfaces,
            compute_texturing_coverage_metrics,
            dilate_into_gutter,
        )

        t0 = time.perf_counter()
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = Path(shared_f32_cache_dir).resolve() if shared_f32_cache_dir else (out_dir / "_f32_cache")

        isl_path = baked_maps["uv_island_mask"]
        with Image.open(isl_path) as iim:
            isl_rgb = np.asarray(iim.convert("RGB"))
            island_mask = isl_rgb[:, :, 0] > 127
        h, w = island_mask.shape
        res = int(resolution or w)
        pad_px = int(padding_px if padding_px is not None else (projection_config.gutter_dilation_px or recommended_padding_px(res)))

        # Prefer analytical pure-NumPy UV rasterization (0.0000 mm position error, zero cage self-hits!)
        # Fall back to Blender-exported EXR buffers if disabled.
        if getattr(projection_config, "use_analytical_uv_raster", False):
            from forge3d.texturing.uv_raster import rasterize_uv_position_normal

            pos_ws, nrm_ws, anal_mask = rasterize_uv_position_normal(
                uv_proxy_glb_path, res, object_name=component_name, use_smooth_normals=True
            )
            # Combine with baked island mask where available to match exact Cycles padding domain
            island_mask = anal_mask | island_mask
            # Fill any 1px rasterized border pixel missing analytical sample from baked EXR if needed
            missing_pos = island_mask & (~anal_mask)
            if missing_pos.any() and "position_ws_exr" in baked_maps:
                pos_f32 = _ensure_raw_f32_from_exr(self.bridge, baked_maps["position_ws_exr"], cache_dir / "position_ws.f32")
                nrm_f32 = _ensure_raw_f32_from_exr(self.bridge, baked_maps["normal_ws_exr"], cache_dir / "normal_ws.f32")
                p_exr = load_raw_f32_buffer(pos_f32, w, h, flip_y=True)[:, :, :3]
                n_exr = load_raw_f32_buffer(nrm_f32, w, h, flip_y=True)[:, :, :3]
                pos_ws[missing_pos] = p_exr[missing_pos]
                nrm_ws[missing_pos] = n_exr[missing_pos]
        else:
            pos_f32 = _ensure_raw_f32_from_exr(self.bridge, baked_maps["position_ws_exr"], cache_dir / "position_ws.f32")
            nrm_f32 = _ensure_raw_f32_from_exr(self.bridge, baked_maps["normal_ws_exr"], cache_dir / "normal_ws.f32")
            pos_ws = load_raw_f32_buffer(pos_f32, w, h, flip_y=True)[:, :, :3]
            nrm_ws = load_raw_f32_buffer(nrm_f32, w, h, flip_y=True)[:, :, :3]

        cov_mask = None
        if "coverage_mask" in baked_maps and Path(baked_maps["coverage_mask"]).exists():
            with Image.open(baked_maps["coverage_mask"]) as cim:
                cov_mask = np.asarray(cim.convert("RGB"))[:, :, 0] > 127

        ao_map = _load_gray_float(baked_maps.get("ao"), (h, w))
        if ao_map is None:
            ao_map = np.ones((h, w), dtype=np.float32)
        curv_map = _load_gray_float(baked_maps.get("curvature"), (h, w))
        cav_map = _load_gray_float(baked_maps.get("cavity"), (h, w))

        # 1. Depth-buffered multi-view reference projection (global + dedicated component domains)
        proj = project_multiview_references(
            pos_ws,
            nrm_ws,
            island_mask,
            projection_config,
            cameras_by_domain,
            bbox_diag=bbox_diag,
        )
        albedo_raw = proj["albedo_f32"]
        obs_mask = proj["observed_mask"]
        prov = proj["provenance"]
        conf = proj["confidence"]
        dis_mask = proj["disagree_mask"]

        # 2. Initial zone pass on observed texels so per-zone delighting never bleeds dorsal<->ventral
        zone_idx_pre, _ = classify_material_zones(
            albedo_raw,
            island_mask,
            pos_ws,
            nrm_ws,
            zone_config,
            component_name=component_name,
            ao_map=ao_map,
            provenance=prov,
        )
        albedo_delit = delight_uv_albedo(
            albedo_raw,
            obs_mask,
            ao_map=ao_map if projection_config.apply_ao_crevice_lift else None,
            normal_ws=nrm_ws,
            zone_ids=zone_idx_pre,
            ao_strength=projection_config.delight_ao_strength,
            directional_strength=projection_config.delight_directional_strength,
        )

        # 3. Layered unseen-surface completion (procedural interior -> symmetry w/ guard -> pull-push/inpaint)
        albedo_full, prov_full, blocked_asym = complete_unseen_surfaces(
            albedo_delit,
            obs_mask,
            prov,
            island_mask,
            pos_ws,
            nrm_ws,
            bbox_diag=bbox_diag,
            zone_config=zone_config,
            ao_map=ao_map,
            enable_symmetry_fill=projection_config.enable_symmetry_fill,
            symmetry_max_lab_de=projection_config.symmetry_max_lab_de,
            inpaint_radius_px=projection_config.inpaint_radius_px,
        )

        # 4. Final material-zone classification & PBR texture synthesis
        from forge3d.texturing.materials import auto_infer_material_zones

        sc = zone_config.style_config
        eff_zone_cfg = zone_config
        has_color_zones = any(bool(z.color_prototypes_rgb) or bool(z.spatial_bounds) or bool(z.plane_domains) for z in zone_config.zones)
        if sc is not None and sc.enable_auto_zone_inference and not has_color_zones:
            zone_idx_final, eff_zone_cfg = auto_infer_material_zones(
                albedo_full,
                island_mask,
                curvature_map=curv_map,
                provenance=prov_full,
                style_config=sc,
                min_region_px=max(24, int(zone_config.min_region_px)),
            )
        else:
            zone_idx_final, _ = classify_material_zones(
                albedo_full,
                island_mask,
                pos_ws,
                nrm_ws,
                zone_config,
                component_name=component_name,
                ao_map=ao_map,
                provenance=prov_full,
            )
        pbr = synthesize_pbr_maps(
            albedo_full,
            island_mask,
            zone_idx_final,
            eff_zone_cfg,
            ao_map=ao_map,
            curvature_map=curv_map,
            cavity_map=cav_map,
            provenance=prov_full,
        )

        # 5. UV gutter dilation (prevents black mipmap seams)
        base_dil = dilate_into_gutter(pbr["base_color_rgb"], island_mask, pad_px)
        rough_dil = dilate_into_gutter(pbr["roughness_u8"], island_mask, pad_px)
        metal_dil = dilate_into_gutter(pbr["metallic_u8"], island_mask, pad_px)
        orm_dil = dilate_into_gutter(pbr["orm_rgb"], island_mask, pad_px)
        zones_dil = dilate_into_gutter(pbr["material_zones_rgb"], island_mask, max(2, pad_px // 2))
        prov_dil = dilate_into_gutter(pbr["provenance_rgb"], island_mask, max(2, pad_px // 2))
        cov_ov_dil = dilate_into_gutter(pbr["coverage_overlay_rgb"], island_mask, max(2, pad_px // 2))
        conf_u8 = np.clip(np.round(conf * 255.0), 0, 255).astype(np.uint8)
        conf_dil = dilate_into_gutter(conf_u8, island_mask, max(2, pad_px // 2))

        maps_out = {
            "base_color": _save_png(base_dil, out_dir / "base_color.png"),
            "normal_tangent": str(baked_maps["normal_tangent"]),
            "ao": _save_png(pbr["ao_u8"], out_dir / "ao.png"),
            "roughness": _save_png(rough_dil, out_dir / "roughness.png"),
            "metallic": _save_png(metal_dil, out_dir / "metallic.png"),
            "orm": _save_png(orm_dil, out_dir / "orm.png"),
            "material_zones": _save_png(zones_dil, out_dir / "material_zones.png"),
            "provenance": _save_png(prov_dil, out_dir / "provenance.png"),
            "coverage_overlay": _save_png(cov_ov_dil, out_dir / "coverage_overlay.png"),
            "confidence": _save_png(conf_dil, out_dir / "confidence.png"),
        }
        zone_cfg_path = out_dir / "zone_config.json"
        atomic_write_text(zone_cfg_path, json.dumps(eff_zone_cfg.model_dump(mode="json"), indent=2), keep_backup=False)

        excl_meta = proj["registration"].pop("_meta_excluded_behind_attachment_px", {"count": 0})
        cov_metrics = compute_texturing_coverage_metrics(
            island_mask,
            cov_mask,
            prov_full,
            conf,
            dis_mask,
            blocked_asym_voxels=blocked_asym,
            per_view_registration=proj["registration"],
        )
        cov_metrics.excluded_behind_attachment_pct = round(
            100.0 * float(excl_meta.get("count", 0)) / max(1, int(np.sum(island_mask))), 2
        )
        if return_stage_albedos:
            stage_dir = out_dir / "_stages"
            stage_dir.mkdir(parents=True, exist_ok=True)
            maps_out["stage_raw_multiview"] = _save_png(
                dilate_into_gutter(np.clip(np.round(albedo_raw * 255.0), 0, 255).astype(np.uint8), obs_mask, pad_px),
                stage_dir / "raw_multiview.png",
            )
            maps_out["stage_delighted"] = _save_png(
                dilate_into_gutter(np.clip(np.round(albedo_delit * 255.0), 0, 255).astype(np.uint8), obs_mask, pad_px),
                stage_dir / "delighted.png",
            )
            maps_out["stage_unseen_filled"] = _save_png(
                dilate_into_gutter(np.clip(np.round(albedo_full * 255.0), 0, 255).astype(np.uint8), island_mask, pad_px),
                stage_dir / "unseen_filled.png",
            )
        return ComponentTexturingResult(
            component_name=component_name,
            output_dir=str(out_dir),
            resolution=res,
            padding_px=pad_px,
            maps=maps_out,
            coverage=cov_metrics,
            zone_pixel_shares_pct=pbr["zone_pixel_shares_pct"],
            zone_config_path=str(zone_cfg_path),
            normal_strength_used=float(sc.normal_strength) if sc is not None else 1.0,
            ao_policy_used=str(sc.ao_policy) if sc is not None else "full_baked",
            style_mode_used=str(sc.style_mode) if sc is not None else "realistic",
            elapsed_seconds=round(time.perf_counter() - t0, 3),
        )

    def render_projection_domains(
        self,
        uv_proxy_glb_path: str | Path,
        proj_cache_dir: str | Path,
        projection_config: "ProjectionConfig",
        *,
        object_filter: list[str] | None = None,
        occluder_objects: list[str] | None = None,
    ) -> tuple[dict[str, dict], float]:
        """Render orthographic View-Z depth (.f32) & silhouette views for global + dedicated domains."""
        pdir = Path(proj_cache_dir).resolve()
        pdir.mkdir(parents=True, exist_ok=True)
        cameras_by_domain: dict[str, dict] = {}
        bbox_diag = 1.0

        # Group views by domain_id
        groups: dict[str, list] = {}
        for v in projection_config.views:
            groups.setdefault(v.domain_id, []).append(v)

        for dom_id, vlist in groups.items():
            d_out = pdir / dom_id
            cam_json = d_out / "cameras.json"
            view_names = [v.view_name for v in vlist]
            if cam_json.exists():
                payload = json.loads(cam_json.read_text(encoding="utf-8"))
                cams = payload.get("cameras") or {}
                if all(vn in cams and Path(cams[vn]["depth_f32_path"]).exists() for vn in view_names):
                    cameras_by_domain[dom_id] = payload
                    if dom_id == "global":
                        bmin, bmax = payload["bbox_min"], payload["bbox_max"]
                        bbox_diag = float(
                            ((bmax[0] - bmin[0]) ** 2 + (bmax[1] - bmin[1]) ** 2 + (bmax[2] - bmin[2]) ** 2) ** 0.5
                        )
                    continue

            dom_spec = vlist[0].component_domain
            clip_plane = None
            exclude_aabbs = None
            keep_primary = False
            if dom_spec is not None and dom_spec.kind == "plane":
                clip_plane = {
                    "origin": dom_spec.origin,
                    "normal": dom_spec.normal,
                    "keep_side": dom_spec.keep_side,
                    "margin": dom_spec.collar_width,
                }
                exclude_aabbs = dom_spec.exclude_aabbs or None
                keep_primary = bool(dom_spec.keep_primary_island_only)
            eff_occ = occluder_objects if (occluder_objects and dom_id == "global") else (projection_config.occluder_objects if (projection_config.occluder_objects and dom_id == "global") else None)
            self.bridge.execute_tool(
                "render_projection_views",
                {
                    "glb_path": str(Path(uv_proxy_glb_path).resolve()),
                    "output_dir": str(d_out),
                    "views": view_names,
                    "resolution": int(projection_config.render_resolution),
                    "clip_plane": clip_plane,
                    "object_filter": object_filter,
                    "exclude_aabbs": exclude_aabbs,
                    "keep_primary_island_only": keep_primary,
                    "occluder_objects": eff_occ,
                },
                timeout=300.0,
            )
            payload = json.loads(cam_json.read_text(encoding="utf-8"))
            cameras_by_domain[dom_id] = payload
            if dom_id == "global":
                bmin, bmax = payload["bbox_min"], payload["bbox_max"]
                bbox_diag = float(
                    ((bmax[0] - bmin[0]) ** 2 + (bmax[1] - bmin[1]) ** 2 + (bmax[2] - bmin[2]) ** 2) ** 0.5
                )

        return cameras_by_domain, bbox_diag

    def export_pbr_glb(
        self,
        uv_proxy_glb_path: str | Path,
        output_glb_path: str | Path,
        per_object_textures: dict[str, dict[str, str]],
        *,
        expected_sockets: list[str] | None = None,
        expected_components: list[str] | None = None,
        export_format: str = "GLB",
        run_godot_verify: bool = True,
    ) -> dict:
        exp = self.bridge.execute_tool(
            "export_textured_pbr_glb",
            {
                "uv_proxy_glb_path": str(Path(uv_proxy_glb_path).resolve()),
                "output_glb_path": str(Path(output_glb_path).resolve()),
                "per_object_textures": per_object_textures,
                "export_format": export_format,
            },
            timeout=300.0,
        )
        godot_res = None
        if run_godot_verify:
            godot_res = run_godot_headless_import_smoke(
                output_glb_path,
                self.godot_exe,
                expected_sockets=expected_sockets,
                expected_components=expected_components,
            )
        return {"export": exp, "godot": godot_res}
