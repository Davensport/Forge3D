"""Regional reference provenance, auto-cropping, dedicated overrides & generation bundling.

Preserves original project references and user-supplied dedicated references untouched.
Dedicated high-resolution references strictly override automatic crops on a per-slot basis.
Never claims upscaling a low-resolution crop creates genuine new detail.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Literal

from PIL import Image

from forge3d.components.assembly_graph import ComponentWorkspaceManager, resolve_project_path
from forge3d.components.schemas import AssemblyGraph, ComponentNode, ComponentReferenceItem
from forge3d.core.models import BackgroundIsolationMode, utc_now_iso
from forge3d.generation.preprocessor import MV_ORDER, _prepare_one_image
from forge3d.generation.schemas import PreparedReferenceBundle, PreparedViewImage, RetainedReferenceInfo
from forge3d.inspection.regional import _foreground_bbox_norm
from forge3d.inspection.schemas import ReferenceProvenance
from forge3d.models.catalog import LocalModelEntry
from forge3d.project.exporter import sanitize_filename
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


def _rel_or_abs(mgr: ComponentWorkspaceManager, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(mgr.project.root_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _infer_view_slot_from_filename(filename: str) -> str | None:
    stem = Path(filename).stem.lower()
    if any(k in stem for k in ("front", "_f_", "-f-")):
        return "front"
    if any(k in stem for k in ("back", "rear", "_b_", "-b-")):
        return "back"
    if "left" in stem:
        return "left"
    if "right" in stem:
        return "right"
    if "top" in stem:
        return "top"
    if "bottom" in stem:
        return "bottom"
    return None


def _project_aabb_to_ortho_uv_bbox(
    view: str,
    region_aabb_blender: tuple[list[float], list[float]],
    full_aabb_blender: tuple[list[float], list[float]],
) -> tuple[float, float, float, float]:
    """Map a 3D Blender Z-up AABB inside full_aabb onto normalized [fx0, fy0, fx1, fy1] foreground coords.

    Canonical orientation:
      front (-Y): horizontal = +X (viewer right is +X? Wait: looking from -Y toward +Y with +Z up,
                  viewer right is +X, viewer left is -X).
      back (+Y):  looking from +Y toward -Y, viewer right is -X, viewer left is +X.
      left (+X):  anatomical left, looking from +X toward -X, viewer right is +Y, viewer left is -Y.
      right (-X): anatomical right, looking from -X toward +X, viewer right is -Y, viewer left is +Y.
    """
    rmin, rmax = region_aabb_blender
    fmin, fmax = full_aabb_blender
    fx_span = max(float(fmax[0] - fmin[0]), 1e-5)
    fy_span = max(float(fmax[1] - fmin[1]), 1e-5)
    fz_span = max(float(fmax[2] - fmin[2]), 1e-5)

    # Vertical coordinate (top-down image y=0 is +Z max)
    fy0 = 1.0 - (float(rmax[2]) - float(fmin[2])) / fz_span
    fy1 = 1.0 - (float(rmin[2]) - float(fmin[2])) / fz_span

    if view == "front":
        fx0 = (float(rmin[0]) - float(fmin[0])) / fx_span
        fx1 = (float(rmax[0]) - float(fmin[0])) / fx_span
    elif view == "back":
        fx0 = 1.0 - (float(rmax[0]) - float(fmin[0])) / fx_span
        fx1 = 1.0 - (float(rmin[0]) - float(fmin[0])) / fx_span
    elif view == "left":
        fx0 = (float(rmin[1]) - float(fmin[1])) / fy_span
        fx1 = (float(rmax[1]) - float(fmin[1])) / fy_span
    elif view == "right":
        fx0 = 1.0 - (float(rmax[1]) - float(fmin[1])) / fy_span
        fx1 = 1.0 - (float(rmin[1]) - float(fmin[1])) / fy_span
    else:
        fx0, fx1 = 0.0, 1.0

    return (
        max(0.0, min(1.0, fx0)),
        max(0.0, min(1.0, fy0)),
        max(0.0, min(1.0, fx1)),
        max(0.0, min(1.0, fy1)),
    )


def auto_crop_component_references(
    mgr: ComponentWorkspaceManager,
    graph: AssemblyGraph,
    component_id: str,
    region_aabb_blender: tuple[list[float], list[float]],
    full_asset_aabb_blender: tuple[list[float], list[float]],
    *,
    pad_ratio: float = 0.14,
    views: tuple[str, ...] = ("front", "back", "left", "right"),
) -> list[ComponentReferenceItem]:
    """Create honest auto-cropped regional references from full-asset references without altering originals."""
    node = graph.nodes[component_id]
    dirs = mgr.ensure_component_dirs(component_id)
    created: list[ComponentReferenceItem] = []

    proj_refs_by_slot: dict[str, Path] = {}
    for ref in mgr.project.metadata.references:
        slot = ref.slot.value.lower()
        if slot not in views or slot in proj_refs_by_slot:
            continue
        p = resolve_project_path(mgr.project, ref.processed_rel_path or ref.original_rel_path)
        if not p.exists():
            p = resolve_project_path(mgr.project, ref.original_rel_path)
        if p.exists():
            proj_refs_by_slot[slot] = p

    # Replace previous auto_crop entries for slots we regenerate, preserving dedicated entries untouched
    node.references = [
        r for r in node.references
        if not (
            r.provenance == ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE
            and r.view_slot in proj_refs_by_slot
        )
    ]

    for slot in views:
        src = proj_refs_by_slot.get(slot)
        if src is None:
            continue
        fg = _foreground_bbox_norm(src)
        rx0, ry0, rx1, ry1 = _project_aabb_to_ortho_uv_bbox(slot, region_aabb_blender, full_asset_aabb_blender)
        # Pad inside foreground coordinates
        rw = max(rx1 - rx0, 0.04)
        rh = max(ry1 - ry0, 0.04)
        pad = max(rw, rh) * max(0.0, pad_ratio)
        gx0, gy0, gx1, gy1 = fg
        fw, fh = max(gx1 - gx0, 1e-4), max(gy1 - gy0, 1e-4)

        nx0 = max(0.0, gx0 + max(0.0, rx0 - pad) * fw)
        ny0 = max(0.0, gy0 + max(0.0, ry0 - pad) * fh)
        nx1 = min(1.0, gx0 + min(1.0, rx1 + pad) * fw)
        ny1 = min(1.0, gy0 + min(1.0, ry1 + pad) * fh)

        out_path = dirs["refs_auto"] / f"autocrop_{slot}_{sanitize_filename(src.stem)}.png"
        with Image.open(src) as im:
            rgba = im.convert("RGBA")
            w, h = rgba.size
            x0 = max(0, min(w - 2, int(round(nx0 * w))))
            y0 = max(0, min(h - 2, int(round(ny0 * h))))
            x1 = max(x0 + 2, min(w, int(round(nx1 * w))))
            y1 = max(y0 + 2, min(h, int(round(ny1 * h))))
            crop = rgba.crop((x0, y0, x1, y1))
            crop.save(out_path, format="PNG")
            cw, ch = crop.size

        item = ComponentReferenceItem(
            view_slot=slot,
            image_rel_path=_rel_or_abs(mgr, out_path),
            source_filename=src.name,
            source_sha256=compute_file_sha256(src),
            provenance=ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE,
            native_width=int(cw),
            native_height=int(ch),
            crop_bbox_norm=[round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)],
            upscaled_warning=True,
            notes=(
                "Auto-cropped from full-asset reference. Upscaling this crop does NOT create "
                "genuine new reference detail; assign dedicated high-resolution references for final quality."
            ),
        )
        node.references.append(item)
        if item.ref_id not in node.regional_ref_ids:
            node.regional_ref_ids.append(item.ref_id)
        created.append(item)

    node.updated_at = utc_now_iso()
    mgr.save_assembly(graph)
    return created


def assign_dedicated_component_references(
    mgr: ComponentWorkspaceManager,
    graph: AssemblyGraph,
    component_id: str,
    slot_to_source_path: dict[str, str | Path],
    *,
    notes: str = "",
) -> list[ComponentReferenceItem]:
    """Copy user-supplied dedicated high-res component references without modifying originals."""
    node = graph.nodes[component_id]
    dirs = mgr.ensure_component_dirs(component_id)
    added: list[ComponentReferenceItem] = []

    for raw_slot, raw_path in slot_to_source_path.items():
        slot = raw_slot.strip().lower()
        src = Path(raw_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Dedicated reference image not found: {src}")
        src_sha = compute_file_sha256(src)
        dest = dirs["refs_dedicated"] / f"dedicated_{slot}_{sanitize_filename(src.stem)}{src.suffix.lower()}"
        if dest.resolve() != src:
            shutil.copy2(src, dest)
        with Image.open(dest) as im:
            w, h = im.size

        # Replace any previous dedicated ref for this slot (keep auto_crop archived for provenance)
        node.references = [
            r for r in node.references
            if not (
                r.provenance == ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE
                and r.view_slot == slot
            )
        ]
        item = ComponentReferenceItem(
            view_slot=slot,
            image_rel_path=_rel_or_abs(mgr, dest),
            source_filename=src.name,
            source_sha256=src_sha,
            provenance=ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE,
            native_width=int(w),
            native_height=int(h),
            upscaled_warning=False,
            notes=notes or f"Dedicated high-resolution {slot} reference assigned by artist.",
        )
        node.references.append(item)
        if item.ref_id not in node.regional_ref_ids:
            node.regional_ref_ids.append(item.ref_id)
        added.append(item)

    node.updated_at = utc_now_iso()
    mgr.save_assembly(graph)
    return added


def replace_component_reference(
    mgr: ComponentWorkspaceManager,
    graph: AssemblyGraph,
    component_id: str,
    slot: str,
    source_path: str | Path,
    *,
    is_dedicated: bool = True,
    notes: str = "",
) -> ComponentReferenceItem:
    if is_dedicated:
        return assign_dedicated_component_references(
            mgr, graph, component_id, {slot: source_path}, notes=notes
        )[0]
    node = graph.nodes[component_id]
    dirs = mgr.ensure_component_dirs(component_id)
    src = Path(source_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Reference image not found: {src}")
    dest = dirs["refs_auto"] / f"manual_{slot}_{sanitize_filename(src.stem)}{src.suffix.lower()}"
    if dest.resolve() != src:
        shutil.copy2(src, dest)
    with Image.open(dest) as im:
        w, h = im.size
    node.references = [r for r in node.references if r.view_slot != slot.lower()]
    item = ComponentReferenceItem(
        view_slot=slot.lower(),
        image_rel_path=_rel_or_abs(mgr, dest),
        source_filename=src.name,
        source_sha256=compute_file_sha256(src),
        provenance=ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE,
        native_width=int(w),
        native_height=int(h),
        upscaled_warning=False,
        notes=notes or "Manually adjusted regional reference.",
    )
    node.references.append(item)
    node.updated_at = utc_now_iso()
    mgr.save_assembly(graph)
    return item


def clear_component_references(
    mgr: ComponentWorkspaceManager,
    graph: AssemblyGraph,
    component_id: str,
    *,
    slot: str | None = None,
) -> None:
    node = graph.nodes[component_id]
    if slot is None:
        node.references = []
        node.regional_ref_ids = []
    else:
        sl = slot.strip().lower()
        removed_ids = {r.ref_id for r in node.references if r.view_slot == sl}
        node.references = [r for r in node.references if r.view_slot != sl]
        node.regional_ref_ids = [rid for rid in node.regional_ref_ids if rid not in removed_ids]
    node.updated_at = utc_now_iso()
    mgr.save_assembly(graph)


_PROVENANCE_PRIORITY: dict[ReferenceProvenance, int] = {
    ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE: 3,
    ReferenceProvenance.ORIGINAL_FULL_REFERENCE: 2,
    ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE: 1,
    ReferenceProvenance.GENERATED_INSPECTION_RENDER: 0,
}


def resolve_effective_component_references(
    node: ComponentNode,
) -> tuple[dict[str, ComponentReferenceItem], str]:
    """Select the highest-priority reference per slot.

    Dedicated high-res references strictly override auto-crops.
    Returns (slot_to_item, human_readable_summary).
    """
    effective: dict[str, ComponentReferenceItem] = {}
    for item in node.references:
        slot = item.view_slot.lower()
        cur = effective.get(slot)
        if cur is None or _PROVENANCE_PRIORITY.get(item.provenance, 0) >= _PROVENANCE_PRIORITY.get(cur.provenance, 0):
            effective[slot] = item

    if not effective:
        return {}, "No component references"

    n_ded = sum(1 for r in effective.values() if r.provenance == ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE)
    n_full = sum(1 for r in effective.values() if r.provenance == ReferenceProvenance.ORIGINAL_FULL_REFERENCE)
    n_crop = sum(1 for r in effective.values() if r.provenance == ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE)
    total = len(effective)
    if n_ded == total:
        return effective, f"Dedicated High-Res ({n_ded}/{total})"
    if n_ded > 0:
        return effective, f"Mixed ({n_ded} Dedicated, {n_full} Full, {n_crop} Auto-Crop)"
    if n_full > 0 and n_crop == 0:
        return effective, f"Full References ({n_full}/{total})"
    return effective, f"Auto-Crop Only (preliminary, {n_crop}/{total})"


def prepare_component_reference_bundle(
    mgr: ComponentWorkspaceManager,
    node: ComponentNode,
    model_entry: LocalModelEntry,
    input_mode: Literal["single", "multiview"],
    bg_mode: BackgroundIsolationMode,
    border_ratio: float,
    output_dir: Path,
    target_size: int = 512,
    require_front: bool = True,
) -> tuple[PreparedReferenceBundle, dict[str, ComponentReferenceItem], str]:
    """Prepare aspect-preserving 512x512 RGBA cutouts from resolved component references."""
    effective, prov_summary = resolve_effective_component_references(node)
    if not effective:
        raise ValueError(f"Component '{node.name}' has no assigned or auto-cropped references.")

    allowed = {"front"} if input_mode == "single" else set(MV_ORDER)
    supported = {v.lower() for v in model_entry.supported_views}
    allowed = allowed & supported

    used_items = {k: effective[k] for k in MV_ORDER if k in effective and k in allowed}
    if not used_items:
        raise ValueError(f"No usable reference views found for mode='{input_mode}'. Available: {sorted(effective.keys())}")
    if require_front and "front" not in used_items:
        raise ValueError("A 'front' component reference is required as the canonical orientation anchor.")

    retained: list[RetainedReferenceInfo] = [
        RetainedReferenceInfo(
            source_slot=item.view_slot,
            source_filename=item.source_filename,
            reason=f"Retained ({item.provenance.value}); not sent in {input_mode} mode.",
        )
        for k, item in effective.items()
        if k not in used_items
    ]
    warnings: list[str] = []
    if any(i.upscaled_warning for i in used_items.values()):
        warnings.append(
            "One or more input views are auto-cropped from full-asset references. "
            "Upscaling does not create genuine new reference detail."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    prepared: dict[str, PreparedViewImage] = {}
    for mv_key, item in used_items.items():
        src = resolve_project_path(mgr.project, item.image_rel_path)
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
            source_slot=item.view_slot,
            source_filename=item.source_filename,
            input_rgba_path=str(rgba_out),
            preview_rgb_path=str(preview_out),
            original_size=orig_sz,
            output_size=(target_size, target_size),
            used_background_removal=removed_bg,
        )

    bundle = PreparedReferenceBundle(
        model_id=model_entry.model_id,
        input_mode=input_mode,
        used_views=prepared,
        retained_views=retained,
        warnings=warnings,
    )
    return bundle, used_items, prov_summary


def infer_slot_map_from_paths(paths: list[str | Path]) -> dict[str, Path]:
    """Best-effort mapping of selected image files onto canonical view slots by filename."""
    out: dict[str, Path] = {}
    for p in paths:
        path = Path(p)
        slot = _infer_view_slot_from_filename(path.name)
        if slot and slot not in out:
            out[slot] = path
    return out
