"""High-to-low Cycles baking orchestrator with caching, invalidation, coverage diagnostics & GPU mgmt."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.config.settings import atomic_write_text
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.schemas import (
    BakeConfig,
    BakeResult,
    ComponentBakeMetrics,
    InvalidationReport,
    Phase5A1AssetManifest,
    ProxyConfig,
    TextureCacheKey,
    UvConfig,
)

logger = logging.getLogger(__name__)

TOOL_PIPELINE_VERSION = "phase5a1_v1"


def _hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_stage_cache_key(
    master_sha256: str,
    proxy_config: ProxyConfig,
    uv_config: UvConfig,
    bake_config: BakeConfig,
    *,
    tool_version: str = TOOL_PIPELINE_VERSION,
) -> TextureCacheKey:
    """Compute a deterministic content-addressed cache key covering all upstream dependencies."""
    p_h = _hash_payload(proxy_config.model_dump(mode="json"))
    u_h = _hash_payload(uv_config.model_dump(mode="json"))
    b_h = _hash_payload(bake_config.model_dump(mode="json"))
    combined = _hash_payload(
        {
            "master_sha256": master_sha256,
            "proxy_config_hash": p_h,
            "uv_config_hash": u_h,
            "bake_config_hash": b_h,
            "tool_version": tool_version,
        }
    )
    return TextureCacheKey(
        master_sha256=master_sha256,
        proxy_config_hash=p_h,
        uv_config_hash=u_h,
        bake_config_hash=b_h,
        tool_version=tool_version,
        combined_key=combined,
    )


def analyze_invalidation(
    previous_manifest: Phase5A1AssetManifest | None,
    *,
    current_master_sha256: str,
    current_component_hashes: dict[str, str],
    current_assembly_mode: str = "single_or_merged",
) -> InvalidationReport:
    """Honestly distinguish rigid per-component invalidation vs full organic atlas invalidation."""
    if previous_manifest is None:
        return InvalidationReport(
            cache_valid=False,
            invalidated_components=list(current_component_hashes.keys()),
            full_atlas_invalidation=True,
            reasons=["no_previous_manifest"],
        )

    changed: list[str] = []
    preserved: list[str] = []
    all_keys = sorted(set(previous_manifest.component_hashes) | set(current_component_hashes))
    for k in all_keys:
        prev_h = previous_manifest.component_hashes.get(k, "")
        cur_h = current_component_hashes.get(k, "")
        if prev_h != cur_h:
            changed.append(k)
        else:
            preserved.append(k)

    master_changed = previous_manifest.master_sha256 != current_master_sha256
    if not changed and not master_changed:
        return InvalidationReport(
            cache_valid=True,
            invalidated_components=[],
            preserved_components=preserved,
            full_atlas_invalidation=False,
            reasons=[],
        )

    # Honest reporting: merged organic assets share one UV atlas so any geometry change invalidates the whole atlas.
    if current_assembly_mode != "modular_rigid":
        return InvalidationReport(
            cache_valid=False,
            invalidated_components=all_keys or ["merged_asset"],
            preserved_components=[],
            full_atlas_invalidation=True,
            reasons=["merged_topology_or_master_changed:full_atlas_rebake_required"],
        )

    # Rigid modular components keep independent UV spaces & bake caches!
    return InvalidationReport(
        cache_valid=False,
        invalidated_components=changed,
        preserved_components=preserved,
        full_atlas_invalidation=False,
        reasons=[f"rigid_components_changed:{','.join(changed)}"],
    )


def _generate_coverage_diag_png(cov_path: Path, isl_path: Path, out_path: Path) -> None:
    """Create a high-contrast visual diagnostic: dark=gutter, green=hit, red=missed ray (RGB-only)."""
    if not cov_path.exists() or not isl_path.exists():
        return
    with Image.open(cov_path) as cim, Image.open(isl_path) as iim:
        cov = np.asarray(cim.convert("RGB"))
        isl = np.asarray(iim.convert("RGB"))
    # Never test alpha (Blender sets alpha=1.0 on cleared black gutter pixels)
    isl_mask = isl[:, :, 0] > 127
    hit_mask = cov[:, :, 0] > 127
    out = np.zeros((cov.shape[0], cov.shape[1], 3), dtype=np.uint8)
    out[:, :] = (20, 24, 30)  # empty UV gutter
    out[isl_mask & hit_mask] = (46, 196, 118)  # valid ray hit
    out[isl_mask & (~hit_mask)] = (238, 66, 74)  # missed ray!
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(str(out_path))


def _scan_map_invalid_pixels(maps: dict[str, str]) -> dict[str, int]:
    """Check PNG/EXR outputs for unexpected invalid pixel counts."""
    counts: dict[str, int] = {}
    for key, p_str in maps.items():
        if key in ("coverage_mask", "uv_island_mask"):
            continue
        p = Path(p_str)
        if not p.exists():
            counts[key] = -1
            continue
        if p.suffix.lower() == ".png":
            try:
                with Image.open(p) as im:
                    arr = np.asarray(im)
                counts[key] = int(np.sum(~np.isfinite(arr.astype(np.float32))))
            except Exception:
                counts[key] = -1
        elif p.suffix.lower() == ".exr":
            # Verify non-empty valid EXR header without requiring OpenEXR pip wheel
            with p.open("rb") as fh:
                magic = fh.read(4)
            counts[key] = 0 if magic == b"\x76\x2f\x31\x01" and p.stat().st_size > 100 else -1
    return counts


def run_high_to_low_bake(
    bridge: BlenderBridge,
    master_glb_path: str | Path,
    uv_proxy_glb_path: str | Path,
    output_dir: str | Path,
    config: BakeConfig,
    *,
    exported_baked_glb_path: str | Path | None = None,
    cache_key: str = "",
    use_cache: bool = True,
    gpu_manager: GpuResourceManager | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
    timeout: float = 900.0,
) -> BakeResult:
    """Execute isolated high-to-low Cycles baking with VRAM coordination, cache & diagnostics."""
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Bake cancelled before start.")

    hi = Path(master_glb_path).resolve()
    lo = Path(uv_proxy_glb_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    baked_glb = Path(exported_baked_glb_path).resolve() if exported_baked_glb_path else (out_dir / "baked_proxy.glb")

    master_sha = compute_file_sha256(hi)
    uv_sha = compute_file_sha256(lo)
    pad_px = config.resolved_padding_px()

    manifest_path = out_dir / "bake_manifest.json"
    if use_cache and cache_key and manifest_path.exists():
        try:
            prev = BakeResult.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
            if (
                prev.cache_key == cache_key
                and prev.master_sha256 == master_sha
                and prev.uv_proxy_sha256 == uv_sha
                and prev.exported_baked_glb_path
                and Path(prev.exported_baked_glb_path).exists()
                and all(Path(mp).exists() for c in prev.components for mp in c.maps.values())
            ):
                prev.cache_hit = True
                if progress_cb:
                    progress_cb("Cache hit — reused verified bake outputs", 1.0)
                return prev
        except Exception as exc:
            logger.warning("Bake cache unusable (%s); re-baking.", exc)

    if progress_cb:
        progress_cb("Checking GPU VRAM residency", 0.05)

    peak_vram_mb = 0.0
    if gpu_manager is not None:
        ok, msg, _unloaded = gpu_manager.ensure_capacity_for(
            "blender_render",
            required_vram_mb=4500.0 if config.resolution >= 4096 else 2500.0,
            prefer_sequential=True,
        )
        if not ok:
            logger.warning("VRAM tight (%s); falling back to Cycles CPU bake.", msg)
        snap = gpu_manager.query_vram()
        if snap.available:
            peak_vram_mb = max(peak_vram_mb, snap.used_mb)

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Bake cancelled prior to Cycles execution.")

    if progress_cb:
        progress_cb(f"Baking {config.resolution}px Cycles maps", 0.2)

    raw = bridge.execute_tool(
        "bake_high_to_low_maps",
        {
            "high_glb_path": str(hi),
            "low_uv_glb_path": str(lo),
            "output_dir": str(out_dir),
            "exported_baked_glb_path": str(baked_glb),
            "resolution": int(config.resolution),
            "padding_px": int(pad_px),
            "cage_extrusion_ratio": float(config.cage_extrusion_ratio),
            "max_ray_distance_ratio": float(config.max_ray_distance_ratio),
            "ao_distance_ratio": float(config.ao_distance_ratio),
            "cavity_distance_ratio": float(config.cavity_distance_ratio),
            "ao_samples": int(config.ao_samples),
            "prefer_gpu": bool(config.prefer_gpu),
            "retry_miss_threshold": float(config.retry_miss_threshold),
            "component_id_prefix": config.component_id_prefix,
        },
        timeout=timeout,
    )

    if gpu_manager is not None:
        snap_after = gpu_manager.query_vram()
        if snap_after.available:
            peak_vram_mb = max(peak_vram_mb, snap_after.used_mb)

    # Immutable master verification
    if compute_file_sha256(hi) != master_sha:
        raise RuntimeError(f"IMMUTABLE MASTER MUTATED during bake: {hi}")

    if progress_cb:
        progress_cb("Auditing coverage & invalid pixels", 0.88)

    comp_metrics: list[ComponentBakeMetrics] = []
    for c in raw.get("components") or []:
        c_dir = Path(c["component_dir"])
        maps = dict(c.get("maps") or {})
        cov_diag = c_dir / "coverage_diag.png"
        if "coverage_mask" in maps and "uv_island_mask" in maps:
            _generate_coverage_diag_png(Path(maps["coverage_mask"]), Path(maps["uv_island_mask"]), cov_diag)
        invalid_counts = _scan_map_invalid_pixels(maps)
        comp_metrics.append(
            ComponentBakeMetrics(
                component_name=str(c.get("component_name", "")),
                high_object_name=str(c.get("high_object_name", "")),
                component_dir=str(c_dir),
                resolution=int(c.get("resolution", config.resolution)),
                padding_px=int(c.get("padding_px", pad_px)),
                cage_extrusion=float(c.get("cage_extrusion", 0.0)),
                max_ray_distance=float(c.get("max_ray_distance", 0.0)),
                ao_distance=float(c.get("ao_distance", 0.0)),
                cavity_distance=float(c.get("cavity_distance", 0.0)),
                uv_island_pixels=int(c.get("uv_island_pixels", 0)),
                hit_pixels=int(c.get("hit_pixels", 0)),
                missed_ray_pixels=int(c.get("missed_ray_pixels", 0)),
                coverage_pct=float(c.get("coverage_pct", 0.0)),
                missed_ray_pct=float(c.get("missed_ray_pct", 0.0)),
                retry_count=int(c.get("retry_count", 0)),
                component_id_color_rgba=list(c.get("component_id_color_rgba") or []),
                maps=maps,
                coverage_diag_png_path=str(cov_diag) if cov_diag.exists() else "",
                invalid_pixel_counts=invalid_counts,
            )
        )

    out_glb_str = str(raw.get("exported_baked_glb", ""))
    out_glb_sha = compute_file_sha256(Path(out_glb_str)) if (out_glb_str and Path(out_glb_str).exists()) else ""
    rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)

    res = BakeResult(
        master_glb_path=str(hi),
        master_sha256=master_sha,
        uv_proxy_glb_path=str(lo),
        uv_proxy_sha256=uv_sha,
        exported_baked_glb_path=out_glb_str,
        exported_baked_sha256=out_glb_sha,
        device_used=str(raw.get("device_used", "CPU")),
        gpu_to_cpu_fallback=bool(raw.get("gpu_to_cpu_fallback", False)),
        resolution=int(raw.get("resolution", config.resolution)),
        padding_px=int(raw.get("padding_px", pad_px)),
        ao_samples=int(raw.get("ao_samples", config.ao_samples)),
        cache_key=cache_key,
        cache_hit=False,
        components=comp_metrics,
        elapsed_seconds=float(raw.get("elapsed_seconds", 0.0)),
        peak_vram_mb=round(peak_vram_mb, 1),
        peak_rss_mb=round(rss_mb, 2),
    )
    atomic_write_text(manifest_path, json.dumps(res.model_dump(mode="json"), indent=2), keep_backup=False)
    if progress_cb:
        progress_cb("Bake complete", 1.0)
    return res


def audit_missed_ray_pixels(
    coverage_mask_path: str | Path,
    uv_island_mask_path: str | Path,
    *,
    normal_map_path: str | Path | None = None,
    dilation_px: int = 8,
) -> dict[str, Any]:
    """Classify missed bake pixels into 1px UV island boundary quantization vs true interior misses."""
    import cv2

    cov_p = Path(coverage_mask_path)
    isl_p = Path(uv_island_mask_path)
    with Image.open(cov_p) as cim, Image.open(isl_p) as iim:
        cov = np.asarray(cim.convert("RGB"))[:, :, 0] > 127
        isl = np.asarray(iim.convert("RGB"))[:, :, 0] > 127

    miss = isl & (~cov)
    isl_u8 = isl.astype(np.uint8)
    eroded = cv2.erode(isl_u8, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
    boundary_1px = isl & (~eroded)
    miss_boundary = miss & boundary_1px
    miss_interior = miss & eroded

    n_isl = int(np.sum(isl))
    n_miss = int(np.sum(miss))
    n_bound = int(np.sum(miss_boundary))
    n_inter = int(np.sum(miss_interior))
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(miss.astype(np.uint8), connectivity=8)
    max_cc_px = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0

    normal_non_black_at_miss = 0
    if normal_map_path and Path(normal_map_path).exists() and n_miss > 0:
        with Image.open(normal_map_path) as nim:
            narr = np.asarray(nim)
        if narr.ndim == 3:
            mag = np.max(narr[:, :, :3], axis=2)
            # 16-bit PNGs use 0..65535; non-zero means dilation filled the missed pixel cleanly
            normal_non_black_at_miss = int(np.sum(mag[miss] > 0))

    return {
        "uv_island_pixels": n_isl,
        "missed_pixels_total": n_miss,
        "missed_pct": round(100.0 * n_miss / max(1, n_isl), 5),
        "boundary_1px_misses": n_bound,
        "boundary_1px_share_pct": round(100.0 * n_bound / max(1, n_miss), 2) if n_miss > 0 else 0.0,
        "interior_misses": n_inter,
        "interior_miss_pct_of_island": round(100.0 * n_inter / max(1, n_isl), 6),
        "connected_components": max(0, int(n_cc - 1)),
        "max_component_pixels": max_cc_px,
        "dilation_px": int(dilation_px),
        "missed_pixels_filled_in_normal": normal_non_black_at_miss,
        "visible_defect_risk": (
            "negligible"
            if (n_inter <= 25 and max_cc_px <= 32)
            else ("low" if n_inter <= 200 else "inspect")
        ),
    }
