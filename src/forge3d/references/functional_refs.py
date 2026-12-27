"""Regional and functional-state reference management, coverage analysis & static separation.

Maintains a strict boundary between:
  - static neutral multi-view geometry inputs (`neutral_closed` / `static_multiview`)
  - regional close-ups (`eye_closeup`, `hand_palm`, `hand_back`, `foot_detail`, `armor_accessory`)
  - articulated/expression functional states (`eyes_closed`, `mouth_open`, `mechanical_open`)
  - internal anatomy references (`mouth_interior`, `teeth_tongue`, `internal_cutaway`)

Open-mouth, closed-eye, or articulated mechanical state references are NEVER blindly mixed
into static neutral base multi-view reconstruction. Every reference tracks provenance
(`user_supplied`, `locally_generated`, or `inferred`).
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from forge3d.core.models import (
    AssetCategory,
    ConsistencyWarning,
    FunctionalReferenceItem,
    FunctionalStateTag,
    ReferenceImageItem,
    ReferenceRole,
    ReferenceSlotType,
    ReferenceSourceKind,
)
from forge3d.project.exporter import sanitize_filename
from forge3d.project.manager import ProjectManager

NON_STATIC_STATE_TAGS: frozenset[str] = frozenset(
    {
        "eyes_closed",
        "mouth_open",
        "mouth_interior",
        "teeth_tongue",
        "mechanical_open",
        "detached_component",
        "internal_cutaway",
    }
)

NON_STATIC_ROLES: frozenset[str] = frozenset(
    {
        "functional_state",
        "internal_anatomy",
    }
)

# Optional recommended coverage per asset category (for future Reference Manager UI/automation)
_OPTIONAL_STATE_COVERAGE: dict[AssetCategory, list[tuple[str, FunctionalStateTag, str]]] = {
    AssetCategory.CHARACTER: [
        ("head", "eye_closeup", "Close-up of eyes/iris color & lid shape"),
        ("head", "eyes_closed", "Closed-eyelid silhouette & crease reference"),
        ("head", "mouth_open", "Articulated open-mouth expression reference"),
        ("head", "mouth_interior", "Interior palate, cheeks, gums & throat"),
        ("head", "teeth_tongue", "Dentition & tongue shape reference"),
        ("hands", "hand_palm", "Palm view showing digit count & thumb placement"),
        ("hands", "hand_back", "Dorsal hand view & knuckle proportions"),
        ("feet", "foot_detail", "Foot/boot toe & sole detail"),
    ],
    AssetCategory.CREATURE: [
        ("head", "eye_closeup", "Close-up iris/pupil/sclera & eyelid scales"),
        ("head", "eyes_closed", "Closed-eyelid silhouette & scale continuity"),
        ("head", "mouth_open", "Wide roaring/open jaw silhouette & corner fold"),
        ("head", "mouth_interior", "Inner cheek, palate & throat interior"),
        ("head", "teeth_tongue", "Fang arrangement, gum shape & tongue"),
        ("hands", "hand_palm", "Palm pads, digit count & claw attachment"),
        ("hands", "hand_back", "Dorsal hand scales, knuckles & claws"),
        ("feet", "foot_detail", "Toe count, splay & claw/heel grounding"),
    ],
    AssetCategory.ORGANIC: [
        ("head", "eye_closeup", "Close-up eye detail"),
        ("head", "mouth_open", "Open-mouth articulation reference"),
        ("hands", "hand_palm", "Extremity palm/digit count reference"),
        ("feet", "foot_detail", "Foot/paw/talon detail"),
    ],
    AssetCategory.PROP: [
        ("mechanism", "mechanical_open", "Open/deployed state reference"),
        ("mechanism", "mechanical_closed", "Closed/resting state reference"),
        ("interior", "internal_cutaway", "Hidden interior material/geometry"),
        ("parts", "detached_component", "Detached modular sub-component view"),
    ],
    AssetCategory.VEHICLE_MECHANICAL: [
        ("mechanism", "mechanical_open", "Doors/hatches/panels open state"),
        ("mechanism", "mechanical_closed", "Closed resting silhouette"),
        ("interior", "internal_cutaway", "Interior cockpit/engine/mechanism"),
        ("parts", "detached_component", "Removable module/wheel/panel"),
    ],
}

# Keywords in annotations that warn a slot image might depict a non-neutral expression/state
_ANNOTATION_STATE_HINTS = (
    "open mouth",
    "roar",
    "scream",
    "closed eye",
    "blink",
    "interior",
    "cutaway",
    "exploded",
    "lid open",
)


class ReferenceCoverageReport(BaseModel):
    """Summary of static multi-view and optional regional/state reference coverage."""

    asset_category: AssetCategory
    static_views_present: list[str] = Field(default_factory=list)
    covered_regions: list[str] = Field(default_factory=list)
    missing_optional_regions: list[str] = Field(default_factory=list)
    inferred_fallbacks: list[str] = Field(default_factory=list)
    consistency_warnings: list[ConsistencyWarning] = Field(default_factory=list)
    source_breakdown: dict[str, int] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_functional_item_static(item: FunctionalReferenceItem) -> bool:
    """Return True only if a functional reference represents static neutral geometry."""
    if item.role in NON_STATIC_ROLES:
        return False
    if item.state_tag in NON_STATIC_STATE_TAGS:
        return False
    return True


def filter_static_geometry_references(
    static_refs: list[ReferenceImageItem],
    functional_refs: list[FunctionalReferenceItem] | None = None,
) -> tuple[list[ReferenceImageItem], list[FunctionalReferenceItem], list[FunctionalReferenceItem]]:
    """Strictly separate static neutral geometry refs from articulated/state/internal refs.

    Returns:
        (safe_static_refs, static_regional_refs, excluded_state_or_internal_refs)
    """
    safe_static: list[ReferenceImageItem] = []
    for ref in static_refs:
        if ref.weight <= 0.0:
            continue
        ann = (ref.annotation or "").lower()
        if any(k in ann for k in _ANNOTATION_STATE_HINTS):
            # Keep warning visible via analyze_reference_coverage; do not mix open/state views!
            continue
        safe_static.append(ref)

    regional_static: list[FunctionalReferenceItem] = []
    excluded_state: list[FunctionalReferenceItem] = []
    for fref in functional_refs or []:
        if is_functional_item_static(fref):
            regional_static.append(fref)
        else:
            excluded_state.append(fref)
    return safe_static, regional_static, excluded_state


def find_functional_references(
    functional_refs: list[FunctionalReferenceItem] | None,
    *,
    state_tags: set[str] | None = None,
    region_tag: str | None = None,
    min_confidence: float = 0.0,
) -> list[FunctionalReferenceItem]:
    """Query functional references sorted by provenance priority and confidence."""
    prio = {"user_supplied": 3, "locally_generated": 2, "inferred": 1}
    out: list[FunctionalReferenceItem] = []
    for item in functional_refs or []:
        if state_tags is not None and item.state_tag not in state_tags:
            continue
        if region_tag is not None and item.region_tag.lower() != region_tag.lower():
            continue
        if item.confidence < min_confidence:
            continue
        out.append(item)
    out.sort(key=lambda x: (prio.get(x.source_kind, 0), x.confidence), reverse=True)
    return out


def analyze_reference_coverage(
    category: AssetCategory,
    static_refs: list[ReferenceImageItem],
    functional_refs: list[FunctionalReferenceItem] | None = None,
) -> ReferenceCoverageReport:
    """Inspect static + regional/state coverage, missing optional slots & consistency conflicts."""
    frefs = list(functional_refs or [])
    static_views = sorted({r.slot.value for r in static_refs if r.weight > 0.0})
    covered_keys = {(f.region_tag.lower(), f.state_tag) for f in frefs}
    covered_states = {f.state_tag for f in frefs}

    covered_regions = sorted({f"{f.region_tag}:{f.state_tag}" for f in frefs})
    missing_optional: list[str] = []
    inferred_fallbacks: list[str] = []
    spec_list = _OPTIONAL_STATE_COVERAGE.get(category, [])
    for reg, st, desc in spec_list:
        if (reg.lower(), st) in covered_keys or st in covered_states:
            continue
        missing_optional.append(f"{reg}:{st} ({desc})")
        inferred_fallbacks.append(f"{reg}:{st}")

    warnings: list[ConsistencyWarning] = []
    # Check static annotations for accidental articulated state photos
    for r in static_refs:
        ann = (r.annotation or "").lower()
        if any(k in ann for k in _ANNOTATION_STATE_HINTS):
            warnings.append(
                ConsistencyWarning(
                    code="static_slot_articulated_state",
                    severity="warning",
                    slots=[r.slot],
                    message=(
                        f"Static slot '{r.slot.value}' ({r.source_filename}) annotation mentions an "
                        f"articulated/non-neutral state ('{r.annotation}'). Move it to Regional & State Refs "
                        "so it is excluded from static multi-view geometry reconstruction."
                    ),
                )
            )

    # Check conflicting duplicate user-supplied state refs with very different resolutions/aspects
    by_state: dict[str, list[FunctionalReferenceItem]] = {}
    for f in frefs:
        by_state.setdefault(f"{f.region_tag}:{f.state_tag}:{f.view_slot.value}", []).append(f)
    for key, grp in by_state.items():
        if len(grp) > 1:
            aspects = [g.width / max(1, g.height) for g in grp if g.width > 0 and g.height > 0]
            if len(aspects) >= 2 and (max(aspects) / max(0.01, min(aspects))) > 1.35:
                warnings.append(
                    ConsistencyWarning(
                        code="functional_ref_aspect_conflict",
                        severity="warning",
                        slots=[grp[0].view_slot],
                        message=(
                            f"Multiple functional references for '{key}' have diverging aspect ratios "
                            f"({min(aspects):.2f} vs {max(aspects):.2f}); verify consistency."
                        ),
                    )
                )

    # Warn if open-state and closed-state refs share identical SHA-256 (likely mis-tagged copy)
    sha_to_states: dict[str, set[str]] = {}
    for f in frefs:
        if f.source_sha256:
            sha_to_states.setdefault(f.source_sha256, set()).add(f.state_tag)
    for sha, st_set in sha_to_states.items():
        if ("mouth_open" in st_set and "neutral_closed" in st_set) or (
            "mechanical_open" in st_set and "mechanical_closed" in st_set
        ):
            warnings.append(
                ConsistencyWarning(
                    code="functional_ref_duplicate_opposite_states",
                    severity="warning",
                    message=(
                        f"Identical image ({sha[:8]}) is tagged as opposite functional states "
                        f"{sorted(st_set)}. Verify state labels."
                    ),
                )
            )

    breakdown: dict[str, int] = {"user_supplied": 0, "locally_generated": 0, "inferred": 0}
    for f in frefs:
        breakdown[f.source_kind] = breakdown.get(f.source_kind, 0) + 1
    breakdown["static_user_supplied"] = len([r for r in static_refs if r.weight > 0.0])

    return ReferenceCoverageReport(
        asset_category=category,
        static_views_present=static_views,
        covered_regions=covered_regions,
        missing_optional_regions=missing_optional,
        inferred_fallbacks=inferred_fallbacks,
        consistency_warnings=warnings,
        source_breakdown=breakdown,
    )


def import_functional_reference(
    project: ProjectManager,
    source_path: str | Path,
    *,
    region_tag: str,
    state_tag: FunctionalStateTag,
    view_slot: ReferenceSlotType = ReferenceSlotType.DETAIL,
    role: ReferenceRole | None = None,
    source_kind: ReferenceSourceKind = "user_supplied",
    confidence: float = 1.0,
    notes: str = "",
) -> FunctionalReferenceItem:
    """Copy a dedicated regional or functional-state reference non-destructively into the project."""
    src = Path(source_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Functional reference image not found: {src}")

    if role is None:
        if state_tag in ("mouth_interior", "teeth_tongue", "internal_cutaway"):
            role = "internal_anatomy"
        elif state_tag in ("eyes_closed", "mouth_open", "mechanical_open", "detached_component"):
            role = "functional_state"
        elif state_tag == "armor_accessory":
            role = "material_callout"
        else:
            role = "regional_detail"

    sha = _sha256_file(src)
    fn_dir = project.root_dir / "references" / "functional"
    fn_dir.mkdir(parents=True, exist_ok=True)
    safe_reg = sanitize_filename(region_tag.lower().strip() or "region")
    dest = fn_dir / f"{safe_reg}_{state_tag}_{sha[:8]}_{sanitize_filename(src.stem)}{src.suffix.lower()}"
    if not dest.exists():
        shutil.copy2(src, dest)

    with Image.open(dest) as im:
        w, h = im.size

    rel_path = str(dest.resolve().relative_to(project.root_dir.resolve()))
    item = FunctionalReferenceItem(
        region_tag=region_tag.strip() or "global",
        state_tag=state_tag,
        view_slot=view_slot,
        role=role,
        source_kind=source_kind,
        image_rel_path=rel_path,
        source_filename=src.name,
        source_sha256=sha,
        width=int(w),
        height=int(h),
        confidence=float(confidence),
        notes=notes,
    )
    project.metadata.functional_references.append(item)
    project.save()
    return item


def remove_functional_reference(project: ProjectManager, ref_id: str) -> bool:
    """Remove a functional reference metadata entry (never deletes original user source)."""
    before = len(project.metadata.functional_references)
    project.metadata.functional_references = [
        f for f in project.metadata.functional_references if f.id != ref_id
    ]
    if len(project.metadata.functional_references) != before:
        project.save()
        return True
    return False


def format_functional_reference_summary(item: FunctionalReferenceItem) -> dict[str, Any]:
    """Compact human-readable descriptor for UI lists and provenance reports."""
    return {
        "id": item.id,
        "region": item.region_tag,
        "state": item.state_tag,
        "view": item.view_slot.value,
        "role": item.role,
        "source": item.source_kind,
        "file": item.source_filename,
        "size": f"{item.width}x{item.height}",
        "is_static": is_functional_item_static(item),
    }
