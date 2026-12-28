"""Live Wave 2B Smoke Check:
  1. `generate_mesh_lods` on Wave 2A universal assembly GLB (LOD0, LOD1 @ 50%, LOD2 @ 25%)
  2. `MarigoldIidLightingAdapter` delighting on neutral `view_front.png` in `.venv-tex`
  3. `run_d13_asset_validation` on Wave 2A assembled GLB + clean empty parent GLB
Saves artifacts under H:\\Forge3D\\Evaluation\\d13_production\\wave2b_smoke\\.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")
ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_production")
WAVE2A_GLB = EVAL_ROOT / "wave2a_universal_test" / "build" / "UniversalAsset_component_first.glb"
WAVE2A_EMPTY = EVAL_ROOT / "wave2a_universal_test" / "build" / "UniversalAsset_empty_parent.glb"
FRONT_REF = EVAL_ROOT / "neutral_test_u02_refs" / "view_front.png"
OUT_DIR = EVAL_ROOT / "wave2b_smoke"
MODELS_DIR = Path(r"H:\Forge3D\Models")
TEX_PY = ROOT / ".venv-tex" / "Scripts" / "python.exe"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lods_dir = OUT_DIR / "lods"
    mg_dir = OUT_DIR / "marigold_lighting"
    mg_dir.mkdir(parents=True, exist_ok=True)

    # 1. D13 Asset Validation on Wave 2A GLB
    from forge3d.inspection.d13_validator import run_d13_asset_validation

    d13_rep = run_d13_asset_validation(
        WAVE2A_GLB,
        empty_parent_glb_path=WAVE2A_EMPTY if WAVE2A_EMPTY.exists() else None,
        expected_min_components=6,
        expected_min_texture_res=1024,
    )
    print(f"[Wave2B] D13 Validation: export={d13_rep.technical_export_ok} visual={d13_rep.visual_quality_status} func={d13_rep.functional_quality_status} unique={d13_rep.unique_triangles} rendered={d13_rep.rendered_triangles} geom_nm={d13_rep.geom_non_manifold_edges} raw_nm={d13_rep.raw_non_manifold_edges} defects={len(d13_rep.defects)}")

    # 2. Generate LOD0/LOD1/LOD2 via real Blender 5.2
    from forge3d.blender.bridge import BlenderBridge
    from forge3d.blender.detector import detect_blender_installations
    from forge3d.core.models import BlenderMode

    bl_exe = str(detect_blender_installations()[0].executable)
    br = BlenderBridge()
    br.launch_and_connect(bl_exe, BlenderMode.BACKGROUND)
    try:
        lod_res = br.execute_tool(
            "generate_mesh_lods",
            {
                "input_glb_path": str(WAVE2A_GLB),
                "output_dir": str(lods_dir),
                "asset_name": "UniversalAsset",
                "lod_ratios": [1.0, 0.50, 0.25],
                "preserve_uv_seams": True,
            },
            timeout=180.0,
        )
    finally:
        br.disconnect()
    print("[Wave2B] LODs:", [(x["lod"], x["triangle_count"]) for x in lod_res.get("lods", [])])

    # 3. Live Marigold-IID Lighting delighting smoke test in isolated .venv-tex
    from forge3d.hardware.gpu_manager import GpuResourceManager
    from forge3d.texturing.ai_adapters import MarigoldIidLightingAdapter
    from forge3d.texturing.ai_fusion import fuse_intrinsic_albedo
    from forge3d.texturing.ai_worker_interface import DelightRequest
    from forge3d.texturing.desktop_texturing import resolve_marigold_model_dirs
    from forge3d.texturing.projection import extract_reference_foreground
    import numpy as np
    from PIL import Image, ImageDraw

    mg_dirs = resolve_marigold_model_dirs(MODELS_DIR)
    gm = GpuResourceManager()
    mg_report: dict[str, object] = {"ok": False}
    if "lighting" in mg_dirs and TEX_PY.exists():
        lt = MarigoldIidLightingAdapter(model_dir=mg_dirs["lighting"], gpu_manager=gm, python_exe=TEX_PY)
        try:
            lt.load()
            alb_p = mg_dir / "front_raw_albedo.png"
            shd_p = mg_dir / "front_shading.png"
            res_p = mg_dir / "front_residual.png"
            dresp = lt.delight(
                DelightRequest(
                    input_image_path=str(FRONT_REF),
                    output_albedo_path=str(alb_p),
                    output_shading_path=str(shd_p),
                    output_residual_path=str(res_p),
                    denoising_steps=4,
                    seed=42,
                ),
                ensemble_size=1,
                processing_resolution=768,
            )
            if dresp.ok and alb_p.exists():
                orig_u8, fg_m, _ = extract_reference_foreground(FRONT_REF, erode_px=0, exclude_interior_bg_holes=True)
                with Image.open(alb_p) as mim:
                    mg_alb_u8 = np.asarray(mim.convert("RGB"), dtype=np.uint8)
                fused_u8 = fuse_intrinsic_albedo(orig_u8, mg_alb_u8, fg_m)
                fused_p = mg_dir / "front_delit_fused.png"
                Image.fromarray(fused_u8).save(str(fused_p))
                # Build side-by-side comparison sheet
                sheet = Image.new("RGB", (1536, 540), (22, 24, 28))
                dr = ImageDraw.Draw(sheet)
                for i, (im_p, lbl) in enumerate([(FRONT_REF, "Original Ref"), (alb_p, "Marigold Raw Albedo"), (fused_p, "Fused Delit Albedo")]):
                    im = Image.open(im_p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                    sheet.paste(im, (i * 512, 28))
                    dr.text((i * 512 + 12, 8), lbl, fill=(235, 240, 245))
                sheet.save(str(OUT_DIR / "marigold_delight_comparison.png"))
                mg_report = {
                    "ok": True,
                    "elapsed_s": dresp.elapsed_seconds,
                    "peak_vram_mb": dresp.peak_vram_mb,
                    "comparison_sheet": str(OUT_DIR / "marigold_delight_comparison.png"),
                }
            else:
                mg_report = {"ok": False, "error": dresp.error}
        finally:
            lt.unload()
    print("[Wave2B] Marigold Lighting:", mg_report)

    out_rep = {
        "d13_validation": d13_rep.model_dump(mode="json"),
        "lods": lod_res,
        "marigold_lighting": mg_report,
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "wave2b_smoke_report.json").write_text(json.dumps(out_rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
