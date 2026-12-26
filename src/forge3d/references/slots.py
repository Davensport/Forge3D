"""Canonical 9-slot reference definitions, anatomical conventions, and backend view routing."""

from __future__ import annotations

from dataclasses import dataclass

from forge3d.core.models import ReferenceImageItem, ReferenceSlotType

ANATOMICAL_CONVENTION_HELP = (
    "Anatomical Convention: 'Left' and 'Right' refer to the SUBJECT'S own anatomical left and right "
    "(when looking at the Front reference, the subject's Left side appears on the viewer's right)."
)


@dataclass(frozen=True)
class ReferenceSlotSpec:
    slot: ReferenceSlotType
    label: str
    short_label: str
    description: str
    orthogonal_pair_group: str | None = None


REFERENCE_SLOTS: tuple[ReferenceSlotSpec, ...] = (
    ReferenceSlotSpec(
        slot=ReferenceSlotType.FRONT,
        label="Front",
        short_label="Front",
        description="Straight-on front elevation facing the camera.",
        orthogonal_pair_group="front_back",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.BACK,
        label="Back",
        short_label="Back",
        description="Straight-on rear elevation.",
        orthogonal_pair_group="front_back",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.LEFT,
        label="Left (Anatomical)",
        short_label="Left",
        description="Subject's anatomical LEFT profile facing camera.",
        orthogonal_pair_group="side",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.RIGHT,
        label="Right (Anatomical)",
        short_label="Right",
        description="Subject's anatomical RIGHT profile facing camera.",
        orthogonal_pair_group="side",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.TOP,
        label="Top",
        short_label="Top",
        description="Overhead orthographic view.",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.BOTTOM,
        label="Bottom",
        short_label="Bottom",
        description="Underside orthographic view.",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.THREE_QUARTER_FRONT,
        label="3/4 Front",
        short_label="3/4 F",
        description="Three-quarter front perspective reference.",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.THREE_QUARTER_REAR,
        label="3/4 Rear",
        short_label="3/4 R",
        description="Three-quarter rear perspective reference.",
    ),
    ReferenceSlotSpec(
        slot=ReferenceSlotType.DETAIL,
        label="Detail Reference",
        short_label="Detail",
        description="Close-up material, clasp, engraving, or surface detail (supports multiple).",
    ),
)

SLOT_SPEC_MAP: dict[ReferenceSlotType, ReferenceSlotSpec] = {s.slot: s for s in REFERENCE_SLOTS}


def partition_references_for_backend(
    references: list[ReferenceImageItem],
    supported_slots: set[ReferenceSlotType],
) -> dict[str, list[ReferenceImageItem]]:
    """Separate references into generator-supported vs inspection/refinement-only views.

    Guarantees no reference image is ever silently discarded.
    """
    passed: list[ReferenceImageItem] = []
    inspection_only: list[ReferenceImageItem] = []
    for ref in references:
        if ref.weight <= 0.0:
            inspection_only.append(ref)
        elif ref.slot in supported_slots:
            passed.append(ref)
        else:
            inspection_only.append(ref)
    return {
        "passed_to_generator": passed,
        "inspection_and_refinement_only": inspection_only,
    }
