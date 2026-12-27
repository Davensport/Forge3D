"""Content-addressed stage-level caching for reusable R1 texturing & evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from forge3d.config.settings import atomic_write_text


def _stable_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def compute_r1_stage_cache_key(
    *,
    stage_name: str,
    inputs_sha256: dict[str, str],
    config_dict: dict[str, Any],
    algo_version: str,
    camera_config: dict[str, Any] | None = None,
    transforms: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 cache key across inputs, params, version, cameras & transforms."""
    payload = {
        "stage_name": stage_name,
        "algo_version": algo_version,
        "inputs_sha256": inputs_sha256,
        "config": config_dict,
        "camera_config": camera_config or {},
        "transforms": transforms or {},
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def load_cached_stage_result(
    manifest_path: str | Path,
    expected_key: str,
    *,
    required_files_keys: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    """Return cached stage payload ONLY if cache key and all referenced artifact files still exist."""
    mp = Path(manifest_path)
    if not mp.exists():
        return None
    try:
        payload = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None
    if payload.get("cache_key") != expected_key:
        return None
    for fk in required_files_keys:
        val = payload.get(fk)
        if isinstance(val, str):
            if not val or not Path(val).exists():
                return None
        elif isinstance(val, dict):
            for p_str in val.values():
                if not p_str or not Path(str(p_str)).exists():
                    return None
        elif isinstance(val, list):
            for p_str in val:
                if not p_str or not Path(str(p_str)).exists():
                    return None
    return payload


def save_stage_cache_manifest(
    manifest_path: str | Path,
    cache_key: str,
    payload: dict[str, Any],
) -> Path:
    """Atomically persist a stage cache manifest carrying its exact cache_key."""
    mp = Path(manifest_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["cache_key"] = cache_key
    atomic_write_text(mp, json.dumps(record, indent=2), keep_backup=False)
    return mp
