"""Milestone R2-B runner: build Drake V5 via AI-first regional texture fusion (zero MV-Adapter rerun!).

Reuses cached:
  - V3 MV-Adapter base (`textures\\r2_v01\\V3_mvadapter`)
  - V1 R1 detail source (`textures\\r1_v01\\drake_70k_4k`)
  - Fixed 70k UV proxy (`textures\\phase5a1_v01\\uv_4k\\drake_70k_uv.glb`)
  - Clean 4K normal/island bakes (`textures\\phase5a2_1_v01\\bakes_clean_4k`)
  - Cached head projection cameras (`textures\\phase5a2_1_v01\\drake_70k_4k\\_proj_cams\\head\\cameras.json`)
  - AssemblyGraph metadata (`assemblies\\asm_4c9feac5cf8d.json`)
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("FORGE3D_CONFIG_DIR", tempfile.mkdtemp(prefix="forge3d_r2b_cfg_"))

import numpy as np
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke
from forge3d.texturing.pipeline import Phase5A2Pipeline
from forge3d.texturing.regional_fusion import fuse_regional_detail, regional_specs_from_assembly_graph
from forge3d.texturing.schemas import RegionalFusionConfig
from forge3d.texturing.uv_raster import rasterize_uv_position_normal

DRAKE_PROJ = Path(r"H:\Forge3D\Projects\Drake_C2_Master")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

UV_GLB = DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"
BAKE_MANIFEST = DRAKE_PROJ / r"textures\phase5a2_1_v01\bakes_clean_4k\bake_clean_manifest.json"
ASM_JSON = DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d.json"
HEAD_CAMS_JSON = DRAKE_PROJ / r"textures\phase5a2_1_v01\drake_70k_4k\_proj_cams\head\cameras.json"
GLOBAL_CAMS_JSON = DRAKE_PROJ / r"textures\phase5a2_1_v01\drake_70k_4k\_proj_cams\global\cameras.json"

V1_DIR = DRAKE_PROJ / r"textures\r1_v01\drake_70k_4k"
V3_DIR = DRAKE_PROJ / r"textures\r2_v01\V3_mvadapter"
V5_OUT_DIR = DRAKE_PROJ / r"textures\r2b_v01\V5_regional_fusion"
V5_EXP_GLB = DRAKE_PROJ / r"exports\r2b_v01\Drake_C2_70k_PBR_4K_r2b_V5.glb"


def build_drake_v5(
    *,
    hf_sigma_px: float = 4.5,
    hf_strength: float = 0.72,
    core_replace_max_weight: float = 0.92,
    match_luma_strength: float = 0.90,
    match_chroma_strength: float = 0.72,
    color_match_clusters: int = 4,
    protect_metallic_above: float = 0.35,
    core_ndotv_min: float = 0.22,
    core_ndotv_full: float = 0.46,
) -> dict:
    t0 = time.perf_counter()
    bm = json.loads(BAKE_MANIFEST.read_text(encoding="utf-8"))
    comp_bake = bm["components"][0]
    island_path = comp_bake["maps"]["uv_island_mask"]
    nrm_path = comp_bake["maps"]["normal_tangent"]

    v3_bc_p = V3_DIR / "base_color.png"
    v3_orm_p = V3_DIR / "orm.png"
    v1_bc_p = V1_DIR / "base_color.png"
    v1_orm_p = V1_DIR / "orm.png"
    v1_conf_p = V1_DIR / "confidence.png"

    with Image.open(island_path) as im:
        island_mask = np.asarray(im.convert("RGB"))[:, :, 0] > 127
    res = island_mask.shape[0]
    pos_ws, nrm_ws, anal_mask = rasterize_uv_position_normal(
        UV_GLB, res, object_name=comp_bake["component_name"], use_smooth_normals=True
    )
    island_mask = anal_mask | island_mask

    with Image.open(v3_bc_p) as im:
        v3_bc = np.asarray(im.convert("RGB"))
    with Image.open(v3_orm_p) as im:
        v3_orm = np.asarray(im.convert("RGB"))
    with Image.open(v1_bc_p) as im:
        v1_bc = np.asarray(im.convert("RGB"))
    with Image.open(v1_orm_p) as im:
        v1_orm = np.asarray(im.convert("RGB"))
    v1_conf = np.asarray(Image.open(v1_conf_p).convert("L"), dtype=np.float32) / 255.0 if v1_conf_p.exists() else None

    # Auto-derive regional detail spec straight from existing AssemblyGraph metadata!
    specs = regional_specs_from_assembly_graph(
        ASM_JSON,
        default_hf_sigma_px=hf_sigma_px,
        default_hf_strength=hf_strength,
        default_core_replace_max_weight=core_replace_max_weight,
    )
    for sp in specs:
        sp.protect_metallic_above = protect_metallic_above
        sp.core_ndotv_min = core_ndotv_min
        sp.core_ndotv_full = core_ndotv_full

    cams_global = json.loads(GLOBAL_CAMS_JSON.read_text(encoding="utf-8"))
    cams_head = json.loads(HEAD_CAMS_JSON.read_text(encoding="utf-8"))
    bbox_diag = float(np.linalg.norm(np.asarray(cams_global["bbox_max"]) - np.asarray(cams_global["bbox_min"])))

    cfg = RegionalFusionConfig(
        regions=specs,
        enable_local_color_match=True,
        color_match_clusters=color_match_clusters,
        match_luma_strength=match_luma_strength,
        match_chroma_strength=match_chroma_strength,
        enable_focal_orm_recovery=True,
        use_marigold_delight=False,
    )

    _, _, fres = fuse_regional_detail(
        uv_proxy_glb_path=UV_GLB,
        pos_ws=pos_ws,
        nrm_ws=nrm_ws,
        island_mask=island_mask,
        base_albedo_rgb=v3_bc,
        base_orm_rgb=v3_orm,
        detail_albedo_rgb=v1_bc,
        detail_orm_rgb=v1_orm,
        config=cfg,
        cameras_by_domain={"head": cams_head, "global": cams_global},
        detail_confidence_map=v1_conf,
        bbox_diag=bbox_diag,
        output_dir=V5_OUT_DIR,
        padding_px=16,
        base_map_path_for_check=v3_bc_p,
        detail_map_path_for_check=v1_bc_p,
        island_mask_path_for_check=island_path,
    )
    fres.maps["normal_tangent"] = str(nrm_path)

    # Export V5 GLB (identical geometry, UVs, normal strength & specular IOR to V3!)
    V5_EXP_GLB.parent.mkdir(parents=True, exist_ok=True)
    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        pipe = Phase5A2Pipeline(bridge, godot_exe=GODOT_EXE)
        pipe.export_pbr_glb(
            UV_GLB, V5_EXP_GLB,
            {"*": {
                "base_color": fres.maps["base_color"],
                "normal_tangent": nrm_path,
                "orm": fres.maps["orm"],
                "normal_strength": 0.82,
                "specular_ior_level": 0.44,
                "material_name": "Mat_Drake_R2B_V5_PBR",
            }},
            expected_components=["Assembled_head"], run_godot_verify=False,
        )
    finally:
        bridge.disconnect(graceful=True)

    gv = run_godot_headless_import_smoke(V5_EXP_GLB, GODOT_EXE, expected_components=["Assembled_head"])
    meta = {
        "variant": "V5",
        "exported_glb": str(V5_EXP_GLB),
        "exported_glb_bytes": int(V5_EXP_GLB.stat().st_size),
        "config": cfg.model_dump(mode="json"),
        "fusion_result": fres.model_dump(mode="json"),
        "godot_import": gv.model_dump(mode="json"),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (V5_OUT_DIR / "v5_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"V5 DONE: {V5_EXP_GLB} ({meta['exported_glb_bytes'] / (1024**2):.2f} MiB) | "
        f"shares={fres.shares_pct} | godot_ok={gv.godot_engine_import_ok} | {meta['total_elapsed_seconds']}s",
        flush=True,
    )
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-sigma", type=float, default=4.5)
    ap.add_argument("--hf-strength", type=float, default=0.72)
    ap.add_argument("--core-weight", type=float, default=0.92)
    ap.add_argument("--luma-match", type=float, default=0.90)
    ap.add_argument("--chroma-match", type=float, default=0.72)
    ap.add_argument("--clusters", type=int, default=4)
    ap.add_argument("--metal-thresh", type=float, default=0.35)
    ap.add_argument("--ndotv-min", type=float, default=0.22)
    ap.add_argument("--ndotv-full", type=float, default=0.46)
    args = ap.parse_args()
    build_drake_v5(
        hf_sigma_px=args.hf_sigma,
        hf_strength=args.hf_strength,
        core_replace_max_weight=args.core_weight,
        match_luma_strength=args.luma_match,
        match_chroma_strength=args.chroma_match,
        color_match_clusters=args.clusters,
        protect_metallic_above=args.metal_thresh,
        core_ndotv_min=args.ndotv_min,
        core_ndotv_full=args.ndotv_full,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
