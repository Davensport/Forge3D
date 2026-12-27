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
