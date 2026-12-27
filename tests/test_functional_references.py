"""Unit tests for regional/functional reference support and Windows commit/VRAM telemetry."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from forge3d.core.models import (
    AssetCategory,
    FunctionalReferenceItem,
    ReferenceImageItem,
    ReferenceSlotType,
)
from forge3d.hardware.memory_telemetry import capture_memory_telemetry, check_memory_headroom
from forge3d.project.manager import ProjectManager
from forge3d.references.functional_refs import (
    analyze_reference_coverage,
    filter_static_geometry_references,
    find_functional_references,
    import_functional_reference,
    is_functional_item_static,
    remove_functional_reference,
)


def _make_png(path: Path, size: tuple[int, int] = (128, 128), color: tuple[int, int, int, int] = (80, 120, 160, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, color).save(str(path))
    return path


def test_static_vs_functional_state_separation() -> None:
    static_refs = [
        ReferenceImageItem(
            slot=ReferenceSlotType.FRONT,
            original_rel_path="a.png",
            processed_rel_path="a.png",
            source_filename="front.png",
        ),
        ReferenceImageItem(
            slot=ReferenceSlotType.LEFT,
            original_rel_path="b.png",
            processed_rel_path="b.png",
            source_filename="roar_left.png",
            annotation="Wide open mouth roaring pose",
        ),
    ]
    func_refs = [
        FunctionalReferenceItem(
            region_tag="head",
            state_tag="eye_closeup",
            role="regional_detail",
            image_rel_path="eye.png",
            source_filename="eye.png",
        ),
        FunctionalReferenceItem(
            region_tag="head",
            state_tag="mouth_open",
            role="functional_state",
            image_rel_path="open.png",
            source_filename="open.png",
        ),
        FunctionalReferenceItem(
            region_tag="head",
            state_tag="mouth_interior",
            role="internal_anatomy",
            image_rel_path="int.png",
            source_filename="int.png",
        ),
    ]

    assert is_functional_item_static(func_refs[0]) is True
    assert is_functional_item_static(func_refs[1]) is False
    assert is_functional_item_static(func_refs[2]) is False

    safe_static, reg_static, excluded = filter_static_geometry_references(static_refs, func_refs)
    assert len(safe_static) == 1
    assert safe_static[0].slot == ReferenceSlotType.FRONT
    assert len(reg_static) == 1 and reg_static[0].state_tag == "eye_closeup"
    assert len(excluded) == 2

    cov = analyze_reference_coverage(AssetCategory.CREATURE, static_refs, func_refs)
    assert any(w.code == "static_slot_articulated_state" for w in cov.consistency_warnings)
    assert "head:eye_closeup" in cov.covered_regions
    assert any("teeth_tongue" in m for m in cov.missing_optional_regions)
    assert cov.source_breakdown["user_supplied"] == 3


def test_import_and_remove_functional_reference(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "p1", name="TestFuncRef", asset_category=AssetCategory.CREATURE)
    src = _make_png(tmp_path / "src_eye.png", (160, 120), (240, 130, 30, 255))
    src_copy = _make_png(tmp_path / "src_open.png", (160, 120), (240, 130, 30, 255))

    item1 = import_functional_reference(
        proj, src, region_tag="head", state_tag="eye_closeup", notes="Amber slit iris"
    )
    item2 = import_functional_reference(
        proj, src_copy, region_tag="head", state_tag="mouth_open", source_kind="locally_generated"
    )
    assert item1.role == "regional_detail"
    assert item2.role == "functional_state"
    assert (proj.root_dir / item1.image_rel_path).exists()
    assert src.exists()

    # Duplicate opposite states check
    _ = import_functional_reference(
        proj, src_copy, region_tag="head", state_tag="neutral_closed", source_kind="user_supplied"
    )
    cov = analyze_reference_coverage(AssetCategory.CREATURE, [], proj.metadata.functional_references)
    assert any(w.code == "functional_ref_duplicate_opposite_states" for w in cov.consistency_warnings)

    found = find_functional_references(proj.metadata.functional_references, state_tags={"eye_closeup"})
    assert len(found) == 1 and found[0].id == item1.id

    assert remove_functional_reference(proj, item1.id) is True
    assert remove_functional_reference(proj, "nonexistent") is False
    # Reload verifies atomic persistence with backward-compatible schema
    reloaded = ProjectManager.open(proj.root_dir)
    assert len(reloaded.metadata.functional_references) == 2


def test_memory_telemetry_snapshot_and_headroom() -> None:
    snap = capture_memory_telemetry()
    assert snap.process_rss_mb > 0.0
    assert snap.ram_total_mb > 0.0
    assert snap.shared_gpu_pressure in ("ok", "elevated", "critical")
    ok, msg, s2 = check_memory_headroom(min_vram_free_mb=0.0, min_commit_free_mb=128.0)
    assert isinstance(ok, bool) and bool(msg) and s2.ram_total_mb > 0.0
