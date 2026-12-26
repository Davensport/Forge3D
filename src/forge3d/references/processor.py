"""Non-destructive OpenCV/Pillow reference image processing and consistency checks."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from forge3d.core.models import (
    ConsistencyWarning,
    ReferenceImageItem,
    ReferenceSlotType,
    ReferenceTransform,
)
from forge3d.project.exporter import sanitize_filename
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


def _load_rgba(path: Path) -> np.ndarray:
    """Load an image as uint8 RGBA numpy array using Pillow."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        return np.array(rgba, dtype=np.uint8)


def _save_rgba(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG")


def _detect_foreground_bbox(rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) bounding box of visible foreground pixels."""
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    if np.any(alpha < 245):
        mask = alpha > 24
    else:
        # Compare against median border color to estimate subject bounds
        top = rgba[0, :, :3]
        bottom = rgba[-1, :, :3]
        left = rgba[:, 0, :3]
        right = rgba[:, -1, :3]
        border = np.concatenate([top, bottom, left, right], axis=0).astype(np.float32)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(rgba[:, :, :3].astype(np.float32) - bg, axis=2)
        mask = dist > 26.0

    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if x1 <= x0 or y1 <= y0 or (x1 - x0) < 2 or (y1 - y0) < 2:
        return None
    return (x0, y0, x1, y1)


def _apply_crop(rgba: np.ndarray, t: ReferenceTransform) -> np.ndarray:
    h, w = rgba.shape[:2]
    x0 = int(round(max(0.0, min(0.99, t.crop_x)) * w))
    y0 = int(round(max(0.0, min(0.99, t.crop_y)) * h))
    x1 = int(round(min(1.0, t.crop_x + t.crop_w) * w))
    y1 = int(round(min(1.0, t.crop_y + t.crop_h) * h))
    x1 = max(x0 + 1, min(w, x1))
    y1 = max(y0 + 1, min(h, y1))
    return rgba[y0:y1, x0:x1].copy()


def _apply_rotation(rgba: np.ndarray, deg: float) -> np.ndarray:
    norm = deg % 360.0
    if abs(norm) < 0.01:
        return rgba
    # Fast exact path for 90-degree multiples
    if abs(norm - 90.0) < 0.01:
        return np.rot90(rgba, k=-1)
    if abs(norm - 180.0) < 0.01:
        return np.rot90(rgba, k=2)
    if abs(norm - 270.0) < 0.01:
        return np.rot90(rgba, k=1)

    h, w = rgba.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, -deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        rgba,
        mat,
        (max(1, new_w), max(1, new_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _remove_background_grabcut(rgba: np.ndarray) -> np.ndarray:
    """Remove solid/studio background locally using OpenCV GrabCut while preserving existing alpha."""
    alpha = rgba[:, :, 3]
    if float(np.mean(alpha < 200)) > 0.08:
        # Image already contains meaningful transparency
        return rgba

    h, w = rgba.shape[:2]
    if h < 16 or w < 16:
        return rgba

    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), np.uint8)
    margin_x = max(2, int(w * 0.05))
    margin_y = max(2, int(h * 0.05))
    rect = (margin_x, margin_y, max(4, w - 2 * margin_x), max(4, h - 2 * margin_y))
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # Fallback if GrabCut eliminated virtually everything
        if float(np.mean(fg_mask > 0)) < 0.02:
            raise ValueError("GrabCut produced empty foreground")
        fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0)
        out = rgba.copy()
        out[:, :, 3] = fg_mask
        return out
    except Exception as exc:
        logger.debug("GrabCut fallback triggered (%s); using border color distance.", exc)
        border = np.concatenate(
            [rgba[0, :, :3], rgba[-1, :, :3], rgba[:, 0, :3], rgba[:, -1, :3]], axis=0
        ).astype(np.float32)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(rgba[:, :, :3].astype(np.float32) - bg, axis=2)
        fg_mask = np.where(dist > 28.0, 255, 0).astype(np.uint8)
        out = rgba.copy()
        out[:, :, 3] = cv2.GaussianBlur(fg_mask, (3, 3), 0)
        return out


def _normalize_scale(rgba: np.ndarray, target_size: int = 1024, fill_ratio: float = 0.80) -> np.ndarray:
    """Center subject foreground and normalize its height to fill_ratio of a square RGBA canvas."""
    bbox = _detect_foreground_bbox(rgba)
    if bbox is None:
        return rgba
    x0, y0, x1, y1 = bbox
    crop = rgba[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop.shape[:2]
    max_dim = max(ch, cw)
    if max_dim <= 0:
        return rgba
    scale = (target_size * fill_ratio) / float(max_dim)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((target_size, target_size, 4), dtype=np.uint8)
    ox = (target_size - new_w) // 2
    oy = (target_size - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    return canvas


def process_reference(
    original_path: Path,
    output_path: Path,
    transform: ReferenceTransform,
) -> tuple[int, int, float | None, bool]:
    """Process an original reference image non-destructively and return metrics."""
    rgba = _load_rgba(original_path)
    rgba = _apply_crop(rgba, transform)
    if transform.mirror_horizontal:
        rgba = np.ascontiguousarray(rgba[:, ::-1, :])
    if transform.mirror_vertical:
        rgba = np.ascontiguousarray(rgba[::-1, :, :])
    if abs(transform.rotation_deg) > 0.01:
        rgba = _apply_rotation(rgba, transform.rotation_deg)
    if transform.remove_background:
        rgba = _remove_background_grabcut(rgba)
    if transform.normalize_scale:
        rgba = _normalize_scale(rgba)
    if abs(transform.zoom - 1.0) > 0.01:
        h, w = rgba.shape[:2]
        if transform.zoom > 1.0:
            cw = max(1, int(round(w / transform.zoom)))
            ch = max(1, int(round(h / transform.zoom)))
            x0 = (w - cw) // 2
            y0 = (h - ch) // 2
            rgba = cv2.resize(rgba[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            nw = max(1, int(round(w * transform.zoom)))
            nh = max(1, int(round(h * transform.zoom)))
            small = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas = np.zeros_like(rgba)
            ox = (w - nw) // 2
            oy = (h - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = small
            rgba = canvas

    _save_rgba(rgba, output_path)
    h, w = rgba.shape[:2]
    has_alpha = bool(np.any(rgba[:, :, 3] < 245))
    bbox = _detect_foreground_bbox(rgba)
    fg_ratio = round((bbox[3] - bbox[1]) / float(h), 4) if (bbox and h > 0) else None
    return w, h, fg_ratio, has_alpha


def import_reference_file(
    project: ProjectManager,
    slot: ReferenceSlotType,
    source_path: Path,
    transform: ReferenceTransform | None = None,
) -> ReferenceImageItem:
    """Copy an untouched original into the project and generate its processed PNG."""
    if not source_path.exists():
        raise FileNotFoundError(f"Reference image not found: {source_path}")
    uid = uuid4().hex[:8]
    safe_name = sanitize_filename(source_path.stem) + source_path.suffix.lower()
    orig_dest = project.references_originals_dir / f"{uid}_{safe_name}"
    orig_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, orig_dest)

    proc_dest = project.references_processed_dir / f"{uid}.png"
    t = transform or ReferenceTransform()
    w, h, fg_ratio, has_alpha = process_reference(orig_dest, proc_dest, t)

    item = ReferenceImageItem(
        slot=slot,
        original_rel_path=str(orig_dest.relative_to(project.root_dir)),
        processed_rel_path=str(proc_dest.relative_to(project.root_dir)),
        source_filename=source_path.name,
        width=w,
        height=h,
        foreground_height_ratio=fg_ratio,
        has_alpha=has_alpha,
        transform=t,
    )
    # Single-slot views replace existing slot entry; detail allows multiple.
    if slot != ReferenceSlotType.DETAIL:
        project.metadata.references = [r for r in project.metadata.references if r.slot != slot]
    project.metadata.references.append(item)
    project.save()
    return item


def update_reference_transform(
    project: ProjectManager,
    ref_id: str,
    transform: ReferenceTransform,
    weight: float | None = None,
    annotation: str | None = None,
) -> ReferenceImageItem:
    """Re-render processed PNG from untouched original with updated transform."""
    target = next((r for r in project.metadata.references if r.id == ref_id), None)
    if target is None:
        raise KeyError(f"Reference id not found: {ref_id}")
    orig = project.root_dir / target.original_rel_path
    proc = project.root_dir / target.processed_rel_path
    w, h, fg_ratio, has_alpha = process_reference(orig, proc, transform)
    target.transform = transform
    target.width = w
    target.height = h
    target.foreground_height_ratio = fg_ratio
    target.has_alpha = has_alpha
    if weight is not None:
        target.weight = weight
    if annotation is not None:
        target.annotation = annotation
    project.save()
    return target


def remove_reference(project: ProjectManager, ref_id: str, delete_files: bool = False) -> bool:
    """Remove reference metadata entry (optionally deleting derived processed PNG)."""
    target = next((r for r in project.metadata.references if r.id == ref_id), None)
    if target is None:
        return False
    project.metadata.references = [r for r in project.metadata.references if r.id != ref_id]
    if delete_files:
        proc = project.root_dir / target.processed_rel_path
        if proc.exists():
            try:
                proc.unlink()
            except OSError:
                pass
    project.save()
    return True


def check_reference_consistency(references: list[ReferenceImageItem]) -> list[ConsistencyWarning]:
    """Detect potential proportion, scale, or resolution inconsistencies across orthogonal views."""
    warnings: list[ConsistencyWarning] = []
    ortho_slots = {
        ReferenceSlotType.FRONT,
        ReferenceSlotType.BACK,
        ReferenceSlotType.LEFT,
        ReferenceSlotType.RIGHT,
    }
    orthos = [r for r in references if r.slot in ortho_slots and r.width > 0 and r.height > 0]
    if len(orthos) < 2:
        return warnings

    # 1. Foreground vertical-span mismatch (> 15% difference)
    with_fg = [r for r in orthos if r.foreground_height_ratio is not None and r.foreground_height_ratio > 0.05]
    if len(with_fg) >= 2:
        ratios = [r.foreground_height_ratio or 0.0 for r in with_fg]
        min_r, max_r = min(ratios), max(ratios)
        if max_r > 0 and (max_r - min_r) / max_r > 0.15:
            warnings.append(
                ConsistencyWarning(
                    code="foreground_scale_mismatch",
                    severity="warning",
                    slots=[r.slot for r in with_fg],
                    message=(
                        f"Subject height spans differ by {((max_r - min_r) / max_r) * 100:.0f}% "
                        f"across orthogonal views ({min_r:.2f} vs {max_r:.2f}). "
                        "Consider enabling 'Normalize Scale' on these references."
                    ),
                )
            )

    # 2. Resolution disparity (> 2.5x difference on longest edge)
    max_dims = [max(r.width, r.height) for r in orthos]
    if max(max_dims) > 2.5 * min(max_dims):
        warnings.append(
            ConsistencyWarning(
                code="resolution_disparity",
                severity="info",
                slots=[r.slot for r in orthos],
                message=(
                    f"Large resolution difference between orthogonal views "
                    f"({min(max_dims)}px vs {max(max_dims)}px)."
                ),
            )
        )

    # 3. Front vs Back aspect ratio mismatch (> 20%)
    by_slot = {r.slot: r for r in orthos}
    for a_slot, b_slot in (
        (ReferenceSlotType.FRONT, ReferenceSlotType.BACK),
        (ReferenceSlotType.LEFT, ReferenceSlotType.RIGHT),
    ):
        a = by_slot.get(a_slot)
        b = by_slot.get(b_slot)
        if a and b:
            ar_a = a.width / float(a.height)
            ar_b = b.width / float(b.height)
            diff = abs(ar_a - ar_b) / max(ar_a, ar_b)
            if diff > 0.20:
                warnings.append(
                    ConsistencyWarning(
                        code="aspect_ratio_mismatch",
                        severity="warning",
                        slots=[a_slot, b_slot],
                        message=(
                            f"Aspect ratio mismatch between {a_slot.value.title()} ({ar_a:.2f}) "
                            f"and {b_slot.value.title()} ({ar_b:.2f})."
                        ),
                    )
                )

    return warnings
