"""Tier 2 Blender 5.2 + Godot 4.7.2 integration tests for Phase 5A.1 proxy, UV, bake & smoke import."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.texturing.baking import run_high_to_low_bake
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke
from forge3d.texturing.mesh_prep import generate_versioned_proxy
from forge3d.texturing.schemas import BakeConfig, FeatureProtectionZone, ProxyConfig, UvConfig
from forge3d.texturing.uv_unwrap import unwrap_proxy_with_xatlas


def _make_bridge() -> tuple[BlenderBridge, str]:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed.")
    return BlenderBridge(), installs[0].executable


@pytest.mark.blender
def test_proxy_smart_uv_cycles_bake_and_godot_smoke(tmp_path: Path) -> None:
    bridge, exe = _make_bridge()
    bridge.launch_and_connect(exe, BlenderMode.BACKGROUND)
    try:
        # Build synthetic high-poly beveled-like organic sphere (smoothly perturbed for real normal detail)
        hi = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        v = np.asarray(hi.vertices, dtype=np.float64)
        bump = 1.0 + 0.04 * np.sin(v[:, 0] * 10.0) * np.cos(v[:, 1] * 10.0) * np.sin(v[:, 2] * 10.0)
        hi.vertices = v * bump[:, None]
        master_glb = tmp_path / "synth_master.glb"
        hi.export(str(master_glb))

        # 1. Feature-weighted proxy (protect top +Z zone)
        p_cfg = ProxyConfig(
            target_triangles=1000,
            vg_factor=0.35,
            feature_protection_zones=[
                FeatureProtectionZone(label="top_zone", bounds_min=[-1.2, -1.2, 0.3], bounds_max=[1.2, 1.2, 1.2], weight=0.45)
            ],
            export_distance_diag=True,
        )
        p_res = generate_versioned_proxy(bridge, master_glb, tmp_path / "proxy", p_cfg, render_silhouette_check=False)
        assert p_res.total_proxy_tris < p_res.total_high_tris
        assert p_res.dist_p95 >= 0.0
        assert p_res.objects[0].new_open_boundary_edges == 0
        assert p_res.objects[0].new_non_manifold_edges == 0
        # Verify protected zone received measurable boost > 1.0
        zr = p_res.objects[0].zone_retention.get("top_zone")
        assert zr is not None and zr["density_boost_vs_global"] > 1.0

        # 2. xatlas UV unwrap + Smart UV fallback smoke
        uv_res = unwrap_proxy_with_xatlas(p_res.output_glb_path, tmp_path / "uv_xatlas", UvConfig(resolution=512, padding_px=4, overlap_raster_size=256))
        assert uv_res.roundtrip_verified is True
        assert uv_res.any_overlaps is False
        assert uv_res.total_degenerate_uv_triangles == 0

        fb_res = unwrap_proxy_with_xatlas(
            p_res.output_glb_path,
            tmp_path / "uv_smart",
            UvConfig(uv_method="blender_smart_uv", resolution=512, padding_px=4, overlap_raster_size=256),
            fallback_bridge=bridge,
        )
        assert fb_res.uv_method_used == "blender_smart_uv"
        assert fb_res.roundtrip_verified is True

        # 3. High-to-low Cycles OPTIX/CUDA/CPU bake (all 7 outputs!)
        b_res = run_high_to_low_bake(
            bridge,
            master_glb,
            uv_res.output_glb_path,
            tmp_path / "bakes",
            BakeConfig(resolution=512, padding_px=4, ao_samples=8, prefer_gpu=True),
            exported_baked_glb_path=tmp_path / "baked_synth.glb",
            cache_key="synth_key_1",
        )
        assert b_res.device_used in ("OPTIX", "CUDA", "CPU")
        assert len(b_res.components) == 1
        comp = b_res.components[0]
        assert comp.coverage_pct > 95.0
        for req_key in ("normal_tangent", "ao", "curvature", "cavity", "component_id", "position_ws_exr", "normal_ws_exr"):
            assert req_key in comp.maps and Path(comp.maps[req_key]).exists()
            assert comp.invalid_pixel_counts.get(req_key, -1) == 0

        # Verify OpenGL Y+ tangent-space normal blue channel predominates (> 0.5 normalized)
        with Image.open(comp.maps["normal_tangent"]) as nim:
            arr = np.asarray(nim, dtype=np.float32)
            scale = 65535.0 if arr.max() > 256 else 255.0
            if arr.ndim == 3 and arr.shape[2] >= 3:
                assert float(arr[:, :, 2].mean() / scale) > 0.6

        # 4. Godot structural + real headless import smoke (if installed on Desktop)
        godot_exe = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")
        gv = run_godot_headless_import_smoke(
            b_res.exported_baked_glb_path,
            godot_exe if godot_exe.exists() else None,
        )
        assert gv.structural_glb_ok is True
        if godot_exe.exists():
            assert gv.godot_engine_import_tested is True
            assert gv.godot_engine_import_ok is True, f"Godot errors: {gv.godot_errors}\n{gv.godot_stdout_tail}"
            assert gv.imported_has_uvs is True
            assert gv.imported_has_normals is True
            assert gv.imported_materials_with_normal >= 1
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_rigid_two_part_isolated_bake_preserves_hierarchy(tmp_path: Path) -> None:
    bridge, exe = _make_bridge()
    bridge.launch_and_connect(exe, BlenderMode.BACKGROUND)
    try:
        base = trimesh.creation.box(extents=[1.0, 0.5, 0.8]).subdivide()
        lid = trimesh.creation.box(extents=[1.0, 0.3, 0.8]).subdivide()
        scene = trimesh.Scene()
        scene.add_geometry(base, node_name="BoxBase", geom_name="BoxBase")
        tf = np.eye(4)
        tf[:3, 3] = [0.0, 0.42, 0.0]
        scene.add_geometry(lid, node_name="BoxLid", geom_name="BoxLid", transform=tf)
        src = tmp_path / "rigid2.glb"
        scene.export(str(src), file_type="glb")

        p_res = generate_versioned_proxy(
            bridge,
            src,
            tmp_path / "proxy",
            ProxyConfig(per_object_targets={"BoxBase": 24, "BoxLid": 24}, min_object_triangles=20, export_distance_diag=False),
        )
        assert p_res.object_count == 2
        uv_res = unwrap_proxy_with_xatlas(p_res.output_glb_path, tmp_path / "uv", UvConfig(resolution=256, padding_px=2, overlap_raster_size=256))
        assert len(uv_res.objects) == 2
        b_res = run_high_to_low_bake(
            bridge,
            src,
            uv_res.output_glb_path,
            tmp_path / "bakes",
            BakeConfig(resolution=256, padding_px=2, ao_samples=4, prefer_gpu=True),
            exported_baked_glb_path=tmp_path / "rigid2_baked.glb",
        )
        assert len(b_res.components) == 2
        for c in b_res.components:
            assert Path(c.maps["normal_tangent"]).exists()
            assert c.coverage_pct > 90.0
    finally:
        bridge.disconnect(graceful=True)
