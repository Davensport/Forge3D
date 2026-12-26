"""Regional reference attachment (with provenance tracking) and high-res close-up rendering."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

from PIL import Image

from forge3d.inspection.renderer import render_region_closeup_for_mesh
from forge3d.inspection.schemas import AssetRegion, ReferenceProvenance, RegionalReferenceItem


def attach_regional_reference(
    region: AssetRegion,
    source_image_path: str | Path,
    provenance: ReferenceProvenance,
    storage_dir: str | Path,
    label: str = "",
    notes: str = "",
) -> RegionalReferenceItem:
    """Copy a regional reference image at full original resolution with explicit provenance metadata."""
    src = Path(source_image_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Regional reference image not found: {src}")

    dst_dir = Path(storage_dir) / region.region_id
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.resolve() != src:
        shutil.copy2(src, dst)

    with Image.open(dst) as im:
        w, h = im.size

    item = RegionalReferenceItem(
        region_id=region.region_id,
        image_path=str(dst),
        provenance=provenance,
        label=label or src.stem,
        original_width=int(w),
        original_height=int(h),
        notes=notes,
    )
    region.regional_references.append(item)
    return item


def crop_reference_for_region(
    region: AssetRegion,
    full_reference_path: str | Path,
    bbox_2d_norm: list[float],
    storage_dir: str | Path,
    label: str = "",
) -> RegionalReferenceItem:
    """Create a cropped inspection copy labeled honestly as CROPPED_ORIGINAL_REFERENCE."""
    src = Path(full_reference_path).resolve()
    with Image.open(src) as im:
        w, h = im.size
        x0 = max(0, min(w - 1, int(round(bbox_2d_norm[0] * w))))
        y0 = max(0, min(h - 1, int(round(bbox_2d_norm[1] * h))))
        x1 = max(x0 + 1, min(w, int(round(bbox_2d_norm[2] * w))))
        y1 = max(y0 + 1, min(h, int(round(bbox_2d_norm[3] * h))))
        crop = im.crop((x0, y0, x1, y1))

        dst_dir = Path(storage_dir) / region.region_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        out_path = dst_dir / f"crop_{region.region_id}_{src.stem}.png"
        crop.save(out_path, format="PNG")
        cw, ch = crop.size

    item = RegionalReferenceItem(
        region_id=region.region_id,
        image_path=str(out_path),
        provenance=ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE,
        label=label or f"Crop of {src.name}",
        original_width=int(cw),
        original_height=int(ch),
        notes="Cropped from full-object reference — does NOT contain additional native resolution detail.",
    )
    region.regional_references.append(item)
    return item


def render_closeup_for_region(
    region: AssetRegion,
    mesh_path: str | Path,
    blender_executable: str,
    cache_root: str | Path,
    views: list[str] | None = None,
    resolution: int = 1024,
    margin: float = 1.35,
    cancel_event: threading.Event | None = None,
) -> dict[str, str]:
    """Render tight high-resolution close-up views for a region using its 3D Blender bounds."""
    if not region.bounds_3d_blender or len(region.bounds_3d_blender) != 2:
        raise ValueError(f"Region '{region.label}' does not have valid 3D Blender bounds yet.")
    bmin, bmax = region.bounds_3d_blender
    res = render_region_closeup_for_mesh(
        mesh_path=mesh_path,
        blender_executable=blender_executable,
        cache_root=cache_root,
        region_id=region.region_id,
        bbox_min_blender=bmin,
        bbox_max_blender=bmax,
        views=views or ["front", "front_left_3q", "front_right_3q"],
        passes=["clay", "depth", "normal"],
        resolution=resolution,
        margin=margin,
        cancel_event=cancel_event,
    )
    saved: dict[str, str] = {}
    for v, pmap in res.files.items():
        if "clay" in pmap:
            saved[v] = pmap["clay"]
            region.closeup_render_paths[v] = pmap["clay"]
    return saved
