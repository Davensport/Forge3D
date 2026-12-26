"""Non-destructive multiview reference preprocessing matching Hunyuan3D-2mv conventions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from forge3d.core.models import (
    BackgroundIsolationMode,
    ReferenceImageItem,
    ReferenceSlotType,
)
from forge3d.generation.schemas import (
    PreparedReferenceBundle,
    PreparedViewImage,
    RetainedReferenceInfo,
)
from forge3d.models.catalog import LocalModelEntry
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import _detect_foreground_bbox, _remove_background_grabcut

logger = logging.getLogger(__name__)

# Canonical mapping verified mathematically against MVImageProcessorV2 and
# all 14 official Tencent-Hunyuan/Hunyuan3D-2 example_mv_images sets.
# Forge3D uses anatomical Left/Right consistently — NO horizontal mirroring is applied.
SLOT_TO_MV_KEY: dict[ReferenceSlotType, str] = {
    ReferenceSlotType.FRONT: "front",
    ReferenceSlotType.LEFT: "left",
    ReferenceSlotType.BACK: "back",
    ReferenceSlotType.RIGHT: "right",
}

MV_ORDER = ("front", "left", "back", "right")


class ReferenceValidationError(ValueError):
    """Raised when references do not satisfy the selected backend/model input requirements."""


def _has_meaningful_alpha(rgba: np.ndarray) -> bool:
    alpha = rgba[:, :, 3]
    return float(np.mean(alpha < 240)) > 0.02


def _center_and_pad_square(
    rgba: np.ndarray,
    target_size: int = 512,
    border_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Center foreground on a square RGBA canvas preserving aspect ratio (never stretches).

    Returns (rgba_cutout, white_bg_preview_rgb).
    """
    bbox = _detect_foreground_bbox(rgba)
    if bbox is None:
        raise ReferenceValidationError("Reference image appears empty after background isolation.")

    x0, y0, x1, y1 = bbox
    crop = rgba[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop.shape[:2]
    max_dim = max(ch, cw)
    if max_dim <= 0:
        raise ReferenceValidationError("Reference foreground bounding box is degenerate.")

    desired = max(16, int(round(target_size * (1.0 - max(0.02, min(0.45, border_ratio))))))
    scale = desired / float(max_dim)
    new_w = max(1, min(target_size, int(round(cw * scale))))
    new_h = max(1, min(target_size, int(round(ch * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_size, target_size, 4), dtype=np.uint8)
    ox = (target_size - new_w) // 2
    oy = (target_size - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized

    # Composite preview onto clean white background (matches what DINOv2 encoder sees inside hy3dgen)
    alpha_f = canvas[:, :, 3:4].astype(np.float32) / 255.0
    rgb_f = canvas[:, :, :3].astype(np.float32)
    white = np.full((target_size, target_size, 3), 255.0, dtype=np.float32)
    preview = np.clip(rgb_f * alpha_f + white * (1.0 - alpha_f), 0.0, 255.0).astype(np.uint8)
    return canvas, preview


def _prepare_one_image(
    src_path: Path,
    rgba_out: Path,
    preview_out: Path,
    bg_mode: BackgroundIsolationMode,
    border_ratio: float,
    target_size: int,
) -> tuple[tuple[int, int], bool]:
    if not src_path.exists():
        raise ReferenceValidationError(f"Processed reference file missing: {src_path}")

    with Image.open(src_path) as img:
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)

    orig_h, orig_w = rgba.shape[:2]
    removed_bg = False
    if bg_mode == BackgroundIsolationMode.GRABCUT:
        rgba = _remove_background_grabcut(rgba)
        removed_bg = True
    elif bg_mode == BackgroundIsolationMode.AUTO:
        if not _has_meaningful_alpha(rgba):
            rgba = _remove_background_grabcut(rgba)
            removed_bg = True

    cutout, preview = _center_and_pad_square(rgba, target_size=target_size, border_ratio=border_ratio)
    rgba_out.parent.mkdir(parents=True, exist_ok=True)
    preview_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cutout, mode="RGBA").save(rgba_out, format="PNG")
    Image.fromarray(preview, mode="RGB").save(preview_out, format="PNG")
    return (orig_w, orig_h), removed_bg


def route_references_preview(
    references: list[ReferenceImageItem],
    model_entry: LocalModelEntry,
    input_mode: Literal["single", "multiview"],
) -> tuple[dict[str, ReferenceImageItem], list[RetainedReferenceInfo], list[str]]:
    """Inspect which project references will be sent to the model vs retained for inspection."""
    supported_mv = {v.lower() for v in model_entry.supported_views}
    used: dict[str, ReferenceImageItem] = {}
    retained: list[RetainedReferenceInfo] = []
    warnings: list[str] = []

    if input_mode == "single":
        allowed_keys = {"front"} & supported_mv
    else:
        allowed_keys = set(MV_ORDER) & supported_mv

    for ref in references:
        mv_key = SLOT_TO_MV_KEY.get(ref.slot)
        if mv_key is not None and mv_key in allowed_keys:
            if ref.weight <= 0.0:
                retained.append(
                    RetainedReferenceInfo(
                        source_slot=ref.slot.value,
                        source_filename=ref.source_filename,
                        reason="Weight set to 0.0 — retained for visual inspection only.",
                    )
                )
            else:
                used[mv_key] = ref
        elif mv_key is not None and input_mode == "single":
            retained.append(
                RetainedReferenceInfo(
                    source_slot=ref.slot.value,
                    source_filename=ref.source_filename,
                    reason="Single-image mode active — retained for future refinement/inspection.",
                )
            )
        else:
            retained.append(
                RetainedReferenceInfo(
                    source_slot=ref.slot.value,
                    source_filename=ref.source_filename,
                    reason=f"Not directly supported by {model_entry.display_name} — retained for inspection.",
                )
            )

    if input_mode == "single" and "front" not in used:
        warnings.append("Single-image mode requires a Front reference image.")
    if input_mode == "multiview" and "front" not in used:
        if used:
            warnings.append(
                "No Front anchor view provided. Hunyuan3D-2mv strongly prefers Front as the primary anchor view."
            )
        else:
            warnings.append("Multiview mode requires at least a Front reference image (plus optional Back/Left/Right).")

    # Order dict canonically: front, left, back, right
    ordered_used = {k: used[k] for k in MV_ORDER if k in used}
    return ordered_used, retained, warnings


def prepare_references_for_generation(
    project: ProjectManager,
    model_entry: LocalModelEntry,
    input_mode: Literal["single", "multiview"],
    bg_mode: BackgroundIsolationMode,
    border_ratio: float,
    output_dir: Path,
    target_size: int = 512,
    require_front: bool = True,
) -> PreparedReferenceBundle:
    """Prepare aspect-preserving 512x512 RGBA cutouts + white-bg previews without altering originals."""
    ordered_used, retained, warnings = route_references_preview(
        project.metadata.references,
        model_entry,
        input_mode,
    )
    if not ordered_used:
        raise ReferenceValidationError(
            "No usable reference images found. Please assign a Front reference image (and optional Back/Left/Right views)."
        )
    if require_front and "front" not in ordered_used:
        raise ReferenceValidationError(
            "A Front reference image is required as the canonical orientation anchor."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    prepared: dict[str, PreparedViewImage] = {}
    for mv_key, ref in ordered_used.items():
        src = project.root_dir / ref.processed_rel_path
        if not src.exists():
            src = project.root_dir / ref.original_rel_path
        rgba_out = output_dir / f"{mv_key}_rgba_{target_size}.png"
        preview_out = output_dir / f"{mv_key}_preview_{target_size}.png"
        orig_sz, removed_bg = _prepare_one_image(
            src_path=src,
            rgba_out=rgba_out,
            preview_out=preview_out,
            bg_mode=bg_mode,
            border_ratio=border_ratio,
            target_size=target_size,
        )
        prepared[mv_key] = PreparedViewImage(
            backend_view_key=mv_key,
            source_slot=ref.slot.value,
            source_filename=ref.source_filename,
            input_rgba_path=str(rgba_out),
            preview_rgb_path=str(preview_out),
            original_size=orig_sz,
            output_size=(target_size, target_size),
            used_background_removal=removed_bg,
        )

    return PreparedReferenceBundle(
        model_id=model_entry.model_id,
        input_mode=input_mode,
        used_views=prepared,
        retained_views=retained,
        warnings=warnings,
    )
