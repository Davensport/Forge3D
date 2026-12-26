"""Safe, non-overwriting asset export utilities."""

from __future__ import annotations

import re
from pathlib import Path


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = cleaned.strip(". ")
    return cleaned or "forge3d_asset"


def resolve_safe_export_path(
    output_dir: Path,
    base_name: str,
    extension: str,
    allow_overwrite: bool = False,
) -> Path:
    """Return a destination path that never silently overwrites an existing user file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = extension if extension.startswith(".") else f".{extension}"
    stem = sanitize_filename(base_name)
    candidate = output_dir / f"{stem}{ext}"
    if allow_overwrite or not candidate.exists():
        return candidate
    idx = 2
    while True:
        versioned = output_dir / f"{stem}_v{idx:02d}{ext}"
        if not versioned.exists():
            return versioned
        idx += 1
