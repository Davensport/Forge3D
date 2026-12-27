"""Bounded R2-B MV-Adapter GPU optimization benchmark vs cached R2-A baseline.

Saves strictly to `textures\\r2b_v01\\_opt_bench` (never overwrites `r2_v01\\mvadapter_run1`).
Reports measured load breakdown, inference time, peak PyTorch VRAM (allocated & reserved),
peak nvidia-smi dedicated VRAM, peak RSS, PSNR, SSIM, mean abs RGB diff, and parity strip.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("FORGE3D_CONFIG_DIR", tempfile.mkdtemp(prefix="forge3d_r2b_bench_"))

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw

from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.texturing.ai_adapters import DEFAULT_TEX_PYTHON, TextureWorkerClient

DRAKE_PROJ = Path(r"H:\Forge3D\Projects\Drake_C2_Master")
MODELS_DIR = Path(r"H:\Forge3D\Models")
BASELINE_DIR = DRAKE_PROJ / r"textures\r2_v01\_ai_cache\mvadapter_run1"
COND_DIR = DRAKE_PROJ / r"textures\r2_v01\_ai_cache\mvadapter_cond"
OUT_DIR = DRAKE_PROJ / r"textures\r2b_v01\_opt_bench"
MV_VIEWS = ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"]


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    ag = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    bg = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a, mu_b = ag.mean(), bg.mean()
    va, vb = ag.var(), bg.var()
    cab = ((ag - mu_a) * (bg - mu_b)).mean()
    return float(((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2)))


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse < 1e-9:
        return 99.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_meta = json.loads((BASELINE_DIR / "mvadapter_meta.json").read_text(encoding="utf-8"))
    cams = json.loads((COND_DIR / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    primary_ref = str(sorted((DRAKE_PROJ / "references/originals").glob("*_Drake_Front.png"))[0])

    client = TextureWorkerClient(python_exe=DEFAULT_TEX_PYTHON, strict_offline=True)
    t_total0 = time.perf_counter()
    try:
        client.start()
        load_res = client.call(
            "load_model",
            {
                "backend_id": "mvadapter_ig2mv_sdxl",
                "adapter_dir": str(MODELS_DIR / "huanngzh" / "mv-adapter"),
                "sdxl_base_dir": str(MODELS_DIR / "stabilityai" / "stable-diffusion-xl-base-1.0"),
                "vae_dir": str(MODELS_DIR / "madebyollin" / "sdxl-vae-fp16-fix"),
                "num_views": 6,
                "cpu_offload": True,
            },
            timeout=300.0,
        )
        print(f"[OptBench] load={load_res.get('load_seconds')}s breakdown={load_res.get('load_breakdown')} alloc={load_res.get('vram_allocated_mb')} MiB", flush=True)

        synth_res = client.call(
            "mvadapter_synth",
            {
                "master_reference_path": primary_ref,
                "output_dir": str(OUT_DIR),
                "position_condition_paths": {v: cams[v]["pos_png_path"] for v in MV_VIEWS},
                "normal_condition_paths": {v: cams[v]["normal_png_path"] for v in MV_VIEWS},
                "prompt": base_meta["prompt"],
                "negative_prompt": base_meta["negative_prompt"],
                "views": MV_VIEWS,
                "resolution": 768,
                "guidance_scale": float(base_meta["guidance_scale"]),
                "num_inference_steps": int(base_meta["steps"]),
                "reference_conditioning_scale": float(base_meta["reference_conditioning_scale"]),
                "seed": int(base_meta["seed"]),
                "split_cfg": True,
            },
            timeout=900.0,
        )
        print(
            f"[OptBench] infer={synth_res.get('elapsed_seconds')}s "
            f"peak_alloc={synth_res.get('peak_vram_mb')} MiB "
            f"stage_peaks={synth_res.get('stage_peak_vram_mb')} "
            f"peak_reserved={synth_res.get('vram_reserved_mb')} MiB "
            f"peak_smi={synth_res.get('peak_nvidia_smi_used_mb')} MiB "
            f"rss={synth_res.get('rss_mb')} MiB",
            flush=True,
        )
    finally:
        client.stop()

    # Parity comparison vs cached R2-A baseline (6 views)
    per_view: dict[str, dict[str, float]] = {}
    tile = 256
    strip = Image.new("RGB", (tile * 6 + 7 * 6, tile * 2 + 74), (20, 23, 29))
    draw = ImageDraw.Draw(strip)
    draw.text((10, 8), "MV-Adapter IG2MV SDXL Parity — Top: R2-A Baseline (19,412 MiB peak)  |  Bottom: R2-B Staged Split-CFG", fill=(238, 243, 250))

    for i, vn in enumerate(MV_VIEWS):
        bp = Path(base_meta["view_image_paths"][vn])
        op = Path(synth_res["view_image_paths"][vn])
        ba = np.asarray(Image.open(bp).convert("RGB"))
        oa = np.asarray(Image.open(op).convert("RGB"))
        per_view[vn] = {
            "ssim": round(_ssim_gray(ba, oa), 4),
            "psnr_db": round(_psnr(ba, oa), 2),
            "mean_abs_rgb_diff": round(float(np.mean(np.abs(ba.astype(np.float32) - oa.astype(np.float32)))), 3),
        }
        x = 6 + i * (tile + 6)
        strip.paste(Image.fromarray(ba).resize((tile, tile), Image.Resampling.LANCZOS), (x, 36))
        strip.paste(Image.fromarray(oa).resize((tile, tile), Image.Resampling.LANCZOS), (x, 42 + tile + 14))
        draw.text((x + 4, 42 + tile - 1), f"{vn} (SSIM={per_view[vn]['ssim']:.3f})", fill=(210, 222, 236))

    strip_path = OUT_DIR / "opt_parity_strip.png"
    strip.save(str(strip_path))

    mean_ssim = round(float(np.mean([v["ssim"] for v in per_view.values()])), 4)
    mean_psnr = round(float(np.mean([v["psnr_db"] for v in per_view.values()])), 2)
    mean_mae = round(float(np.mean([v["mean_abs_rgb_diff"] for v in per_view.values()])), 3)

    report = {
        "baseline": {
            "load_seconds": base_meta["load_seconds"],
            "inference_seconds": base_meta["inference_seconds"],
            "peak_vram_mb": base_meta["peak_vram_mb"],
            "rss_mb": base_meta["peak_rss_mb"],
        },
        "optimized": {
            "load_seconds": load_res.get("load_seconds"),
            "load_breakdown": load_res.get("load_breakdown"),
            "vram_allocated_after_load_mb": load_res.get("vram_allocated_mb"),
            "inference_seconds": synth_res.get("elapsed_seconds"),
            "peak_torch_allocated_mb": synth_res.get("peak_vram_mb"),
            "stage_peak_vram_mb": synth_res.get("stage_peak_vram_mb"),
            "vram_reserved_mb": synth_res.get("vram_reserved_mb"),
            "peak_nvidia_smi_used_mb": synth_res.get("peak_nvidia_smi_used_mb"),
            "worker_rss_mb": synth_res.get("rss_mb"),
            "fits_16gb_physical_vram": float(synth_res.get("peak_vram_mb", 99999)) < 16376.0,
            "total_bench_seconds": round(time.perf_counter() - t_total0, 2),
        },
        "quality_parity": {
            "mean_ssim": mean_ssim,
            "mean_psnr_db": mean_psnr,
            "mean_abs_rgb_diff": mean_mae,
            "per_view": per_view,
            "parity_strip": str(strip_path),
        },
    }
    out_json = OUT_DIR / "opt_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OptBench] DONE mean_ssim={mean_ssim} mean_psnr={mean_psnr}dB mean_mae={mean_mae} report={out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
