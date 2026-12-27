"""Bounded MV-Adapter Stage 7 memory & parity benchmark (R3-A).

Compares `keep_per_view_vae` vs `release_before_vae` against the cached R2-A baseline,
measuring dedicated GPU VRAM, Windows PDH shared GPU memory, PyTorch allocated/reserved,
worker RSS, Windows commit charge/limit, post-shutdown cleanup, and 6-view SSIM/PSNR/MAE.

Writes strictly to `textures\\r3a_v01\\_mvadapter_stage7_bench\\` (never overwrites prior runs).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("FORGE3D_CONFIG_DIR", tempfile.mkdtemp(prefix="forge3d_r3a_mvbench_"))

import cv2
import numpy as np
from PIL import Image, ImageDraw

from forge3d.hardware.memory_telemetry import MemoryPeakTracker, capture_system_memory_snapshot
from forge3d.texturing.ai_adapters import DEFAULT_TEX_PYTHON, TextureWorkerClient

DRAKE_PROJ = Path(r"H:\Forge3D\Projects\Drake_C2_Master")
MODELS_DIR = Path(r"H:\Forge3D\Models")
BASELINE_DIR = DRAKE_PROJ / r"textures\r2_v01\_ai_cache\mvadapter_run1"
COND_DIR = DRAKE_PROJ / r"textures\r2_v01\_ai_cache\mvadapter_cond"
OUT_ROOT = DRAKE_PROJ / r"textures\r3a_v01\_mvadapter_stage7_bench"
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
    return float(10.0 * math.log10((255.0**2) / mse))


def run_one_policy(policy: str, base_meta: dict[str, Any], cams: dict[str, Any], primary_ref: str) -> dict[str, Any]:
    out_dir = OUT_ROOT / policy
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_snap = capture_system_memory_snapshot(include_pdh=True)
    client = TextureWorkerClient(python_exe=DEFAULT_TEX_PYTHON, strict_offline=True)
    tracker: MemoryPeakTracker | None = None
    t0 = time.perf_counter()
    try:
        start_info = client.start()
        worker_pid = int(start_info.get("pid") or 0) or None
        tracker = MemoryPeakTracker(target_pid=worker_pid, poll_interval_s=0.4, pdh_every_n=4)
        tracker.start()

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
        print(
            f"[Stage7Bench:{policy}] load={load_res.get('load_seconds')}s "
            f"alloc={load_res.get('vram_allocated_mb')} MiB",
            flush=True,
        )

        synth_res = client.call(
            "mvadapter_synth",
            {
                "master_reference_path": primary_ref,
                "output_dir": str(out_dir),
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
                "stage7_unet_policy": policy,
            },
            timeout=900.0,
        )
        mem_stats = tracker.stop()
        tracker = None
    finally:
        if tracker is not None:
            tracker.stop()
        client.stop()

    time.sleep(1.5)
    gc.collect()
    post_snap = capture_system_memory_snapshot(include_pdh=True)

    # Parity vs R2-A baseline
    per_view: dict[str, dict[str, float]] = {}
    tile = 256
    strip = Image.new("RGB", (tile * 6 + 7 * 6, tile * 2 + 74), (20, 23, 29))
    draw = ImageDraw.Draw(strip)
    draw.text(
        (10, 8),
        f"MV-Adapter Stage 7 ({policy}) — Top: R2-A Baseline  |  Bottom: R3-A Optimized",
        fill=(238, 243, 250),
    )
    for i, vn in enumerate(MV_VIEWS):
        ba = np.asarray(Image.open(base_meta["view_image_paths"][vn]).convert("RGB"))
        oa = np.asarray(Image.open(synth_res["view_image_paths"][vn]).convert("RGB"))
        per_view[vn] = {
            "ssim": round(_ssim_gray(ba, oa), 4),
            "psnr_db": round(_psnr(ba, oa), 2),
            "mean_abs_rgb_diff": round(float(np.mean(np.abs(ba.astype(np.float32) - oa.astype(np.float32)))), 3),
        }
        x = 6 + i * (tile + 6)
        strip.paste(Image.fromarray(ba).resize((tile, tile), Image.Resampling.LANCZOS), (x, 36))
        strip.paste(Image.fromarray(oa).resize((tile, tile), Image.Resampling.LANCZOS), (x, 56 + tile))
        draw.text((x + 4, 41 + tile), f"{vn} (SSIM={per_view[vn]['ssim']:.4f})", fill=(210, 222, 236))

    strip_path = out_dir / "opt_parity_strip.png"
    strip.save(str(strip_path))

    mean_ssim = round(float(np.mean([v["ssim"] for v in per_view.values()])), 4)
    mean_psnr = round(float(np.mean([v["psnr_db"] for v in per_view.values()])), 2)
    mean_mae = round(float(np.mean([v["mean_abs_rgb_diff"] for v in per_view.values()])), 3)

    peaks = mem_stats["peaks"]
    result = {
        "policy": policy,
        "load_seconds": load_res.get("load_seconds"),
        "load_breakdown": load_res.get("load_breakdown"),
        "inference_seconds": synth_res.get("elapsed_seconds"),
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "peak_torch_allocated_mb": synth_res.get("peak_vram_mb"),
        "torch_reserved_end_mb": synth_res.get("vram_reserved_mb"),
        "stage_peak_vram_mb": synth_res.get("stage_peak_vram_mb"),
        "peak_nvidia_smi_used_mb": synth_res.get("peak_nvidia_smi_used_mb"),
        "pre_snapshot": pre_snap,
        "system_peaks": peaks,
        "post_shutdown_snapshot": post_snap,
        "delta_commit_peak_mb": round(peaks["peak_commit_used_mb"] - pre_snap["commit_used_mb"], 1),
        "delta_gpu_post_shutdown_mb": round(post_snap["gpu_dedicated_used_mb"] - pre_snap["gpu_dedicated_used_mb"], 1),
        "delta_commit_post_shutdown_mb": round(post_snap["commit_used_mb"] - pre_snap["commit_used_mb"], 1),
        "quality_parity": {
            "mean_ssim": mean_ssim,
            "mean_psnr_db": mean_psnr,
            "mean_abs_rgb_diff": mean_mae,
            "per_view": per_view,
            "parity_strip": str(strip_path),
        },
    }
    print(
        f"[Stage7Bench:{policy}] DONE infer={result['inference_seconds']}s "
        f"torch_peak={result['peak_torch_allocated_mb']} MiB "
        f"stages={result['stage_peak_vram_mb']} "
        f"pdh_ded={peaks['peak_pdh_dedicated_mb']} pdh_shared={peaks['peak_pdh_shared_mb']} "
        f"commit_peak={peaks['peak_commit_used_mb']}/{peaks['commit_limit_mb']} MiB "
        f"rss_peak={peaks['peak_process_rss_mb']} MiB "
        f"post_gpu_delta={result['delta_gpu_post_shutdown_mb']} MiB "
        f"SSIM={mean_ssim} PSNR={mean_psnr}dB",
        flush=True,
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["keep_per_view_vae", "release_before_vae", "both"], default="both")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_meta = json.loads((BASELINE_DIR / "mvadapter_meta.json").read_text(encoding="utf-8"))
    cams = json.loads((COND_DIR / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    primary_ref = str(sorted((DRAKE_PROJ / "references/originals").glob("*_Drake_Front.png"))[0])

    policies = ["keep_per_view_vae", "release_before_vae"] if args.policy == "both" else [args.policy]
    results = {}
    for pol in policies:
        results[pol] = run_one_policy(pol, base_meta, cams, primary_ref)

    report = {
        "r2a_baseline": {
            "load_seconds": base_meta["load_seconds"],
            "inference_seconds": base_meta["inference_seconds"],
            "peak_vram_mb": base_meta["peak_vram_mb"],
        },
        "r2b_prior_opt": {
            "load_seconds": 62.491,
            "inference_seconds": 249.048,
            "peak_torch_allocated_mb": 13663.5,
            "stage6_denoise_mb": 7616.1,
            "stage7_vae_decode_mb": 13663.5,
            "peak_nvidia_smi_used_mb": 15986.0,
            "mean_ssim": 0.9998,
        },
        "r3a_stage7_results": results,
    }
    out_json = OUT_ROOT / "stage7_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Stage7Bench] SAVED {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
