"""Tests for the 9-slot multi-image reference system, OpenCV transforms, and consistency checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from forge3d.core.models import ReferenceSlotType, ReferenceTransform
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import (
    check_reference_consistency,
    import_reference_file,
    remove_reference,
    update_reference_transform,
)
from forge3d.references.slots import (
    ANATOMICAL_CONVENTION_HELP,
    REFERENCE_SLOTS,
    partition_references_for_backend,
)


def _make_synthetic_image(path: Path, size: tuple[int, int], box: tuple[int, int, int, int]) -> None:
    img = Image.new("RGB", size, (235, 238, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, fill=(35, 110, 95))
    img.save(path, format="PNG")


def test_canonical_slots_and_anatomical_convention() -> None:
    assert len(REFERENCE_SLOTS) == 9
    slot_types = {s.slot for s in REFERENCE_SLOTS}
    assert slot_types == set(ReferenceSlotType)
    assert "anatomical" in ANATOMICAL_CONVENTION_HELP.lower()


def test_non_destructive_import_transform_and_routing(tmp_path: Path) -> None:
    src_front = tmp_path / "front.png"
    src_side = tmp_path / "side.png"
    src_detail = tmp_path / "detail.png"
    _make_synthetic_image(src_front, (256, 256), (90, 20, 166, 236))   # tall foreground
    _make_synthetic_image(src_side, (256, 256), (96, 90, 160, 190))    # shorter foreground -> triggers warning
    _make_synthetic_image(src_detail, (256, 256), (60, 60, 200, 200))

    proj = ProjectManager.create(tmp_path, "RefProject")
    try:
        ref_f = import_reference_file(proj, ReferenceSlotType.FRONT, src_front)
        ref_l = import_reference_file(proj, ReferenceSlotType.LEFT, src_side)
        ref_d = import_reference_file(proj, ReferenceSlotType.DETAIL, src_detail)

        orig_bytes = (proj.root_dir / ref_f.original_rel_path).read_bytes()
        assert orig_bytes == src_front.read_bytes()

        # Check consistency warning detects foreground height mismatch
        warnings = check_reference_consistency(proj.metadata.references)
        assert any(w.code == "foreground_scale_mismatch" for w in warnings)

        # Apply transform (rotate + mirror + bg removal + normalize) without touching original
        updated = update_reference_transform(
            proj,
            ref_f.id,
            ReferenceTransform(
                rotation_deg=90.0,
                mirror_horizontal=True,
                remove_background=True,
                normalize_scale=True,
            ),
            weight=1.2,
            annotation="Front primary view",
        )
        assert updated.width == 1024
        assert updated.height == 1024
        assert updated.has_alpha is True
        assert (proj.root_dir / ref_f.original_rel_path).read_bytes() == orig_bytes

        # Backend routing guarantees zero silent drops
        routed = partition_references_for_backend(
            proj.metadata.references,
            supported_slots={ReferenceSlotType.FRONT, ReferenceSlotType.LEFT},
        )
        assert len(routed["passed_to_generator"]) == 2
        assert [r.id for r in routed["inspection_and_refinement_only"]] == [ref_d.id]

        # Removal updates project metadata
        assert remove_reference(proj, ref_l.id) is True
        assert len(proj.metadata.references) == 2
    finally:
        proj.close()
