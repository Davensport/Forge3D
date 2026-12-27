"""Reusable R2-A approved model downloader with SHA-256 verification and Marigold file deduplication."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from forge3d.models.catalog import get_model_entry
from forge3d.models.downloader import download_model_files, verify_model_installation

MODELS_DIR = Path(r"H:\Forge3D\Models")
ORDERED_IDS = [
    "marigold-iid-lighting-v1-1",
    "marigold-iid-appearance-v1-1",
    "sdxl-vae-fp16-fix",
    "mv-adapter-ig2mv-sdxl",
    "sdxl-base-1-0",
]


def _copy_shared_marigold_weights(models_dir: Path) -> int:
    """Reuse identical-SHA text_encoder & vae fp16 safetensors from Lighting to Appearance."""
    src_root = models_dir / "prs-eth" / "marigold-iid-lighting-v1-1"
    dst_root = models_dir / "prs-eth" / "marigold-iid-appearance-v1-1"
    copied = 0
    for rel in (
        "text_encoder/model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
    ):
        src = src_root / rel
        dst = dst_root / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            print(f"  [dedup] Copying shared identical-SHA weight locally: {rel} ({src.stat().st_size:,} bytes)", flush=True)
            shutil.copy2(src, dst)
            copied += src.stat().st_size
    return copied


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"models_dir": str(MODELS_DIR), "models": {}, "total_downloaded_bytes": 0, "total_dedup_bytes": 0, "total_installed_bytes": 0}
    t_all = time.perf_counter()

    for mid in ORDERED_IDS:
        entry = get_model_entry(mid, models_dir=MODELS_DIR)
        if entry is None:
            raise RuntimeError(f"Model entry not found in catalog: {mid}")
        print(f"\n=== [{mid}] {entry.display_name} ({entry.license_name}) ===", flush=True)
        dedup_bytes = 0
        if mid == "marigold-iid-appearance-v1-1":
            dedup_bytes = _copy_shared_marigold_weights(MODELS_DIR)
            report["total_dedup_bytes"] += dedup_bytes

        target_dir = entry.model_dir(MODELS_DIR)
        already = sum((target_dir / f.rel_path).stat().st_size for f in entry.files if (target_dir / f.rel_path).exists())
        t0 = time.perf_counter()
        last_pct = [-10]

        def _prog(msg: str, done: int, total: int) -> None:
            pct = int(100 * done / max(1, total))
            if pct >= last_pct[0] + 15 or pct == 100:
                last_pct[0] = pct
                print(f"  {msg}: {pct}% ({done / (1024**3):.2f} / {total / (1024**3):.2f} GiB)", flush=True)

        res = download_model_files(entry, MODELS_DIR, progress_cb=_prog, verify_after=True)
        elapsed = round(time.perf_counter() - t0, 2)
        if not res.ok:
            print(f"  FAILED: {res.message}", flush=True)
            raise RuntimeError(f"Verification failed for {mid}: {res.message}")

        installed_bytes = sum(f.stat().st_size for f in target_dir.rglob("*") if f.is_file())
        net_downloaded = max(0, installed_bytes - already)
        report["total_downloaded_bytes"] += net_downloaded
        report["total_installed_bytes"] += installed_bytes
        report["models"][mid] = {
            "display_name": entry.display_name,
            "version": entry.version,
            "license_name": entry.license_name,
            "hf_repo_url": entry.hf_repo_url,
            "path": str(target_dir),
            "verified": res.ok,
            "installed_bytes": installed_bytes,
            "installed_gib": round(installed_bytes / (1024**3), 3),
            "net_downloaded_bytes": net_downloaded,
            "dedup_copied_bytes": dedup_bytes,
            "elapsed_seconds": elapsed,
            "checked_files": len(res.checked_files),
        }
        print(f"  VERIFIED OK: {installed_bytes / (1024**3):.3f} GiB installed in {elapsed}s", flush=True)

    report["total_elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    report["total_downloaded_gib"] = round(report["total_downloaded_bytes"] / (1024**3), 3)
    report["total_installed_gib"] = round(report["total_installed_bytes"] / (1024**3), 3)
    out_json = MODELS_DIR / "r2a_install_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL 5 R2-A MODELS VERIFIED! Installed={report['total_installed_gib']} GiB, NetDownloaded={report['total_downloaded_gib']} GiB, Report={out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
