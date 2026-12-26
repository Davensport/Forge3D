"""Milestone 3B tests: synthetic geometry defects, reference alignment, red/blue overlays, and asymmetry."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh

from forge3d.inspection.comparison import (
    analyze_asymmetry_consistency,
    compare_references_to_renders,
    compare_view_silhouette,
    comparison_to_findings,
)
from forge3d.inspection.geometry import (
    GeometryCheckConfig,
    geometry_result_to_findings,
    inspect_mesh_geometry,
)


def _save_mesh(verts: np.ndarray, faces: np.ndarray, path: Path) -> Path:
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    m.export(str(path))
    return path


def test_geometry_clean_closed_cube(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    p = tmp_path / "clean_box.obj"
    box.export(str(p))

    res = inspect_mesh_geometry(p)
    assert res.valid is True
    assert res.watertight is True
    assert res.winding_consistent is True
    assert res.non_manifold_edge_count == 0
    assert res.boundary_edge_count == 0
    assert res.degenerate_triangle_count == 0
    assert res.invalid_coordinate_count == 0
    assert res.disconnected_components == 1
    assert res.small_floater_count == 0
    assert res.volume is not None and abs(res.volume - 6.0) < 0.05
    assert abs(res.surface_area - 22.0) < 0.1


def test_geometry_synthetic_defects(tmp_path: Path) -> None:
    # 1. Open boundary (cube missing 1 face = 2 tris)
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    open_p = _save_mesh(box.vertices, box.faces[:-2], tmp_path / "open_box.obj")
    r_open = inspect_mesh_geometry(open_p)
    assert r_open.watertight is False
    assert r_open.boundary_edge_count == 4
    assert r_open.boundary_loop_count == 1
    assert r_open.volume is None  # Invalid on open mesh!

    # 2. Non-manifold T-junction (3 triangles sharing edge 0-1)
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    nm_p = _save_mesh(verts, faces, tmp_path / "non_manifold.obj")
    r_nm = inspect_mesh_geometry(nm_p)
    assert r_nm.non_manifold_edge_count >= 1
    assert len(r_nm.non_manifold_face_indices) >= 3
    fnds = geometry_result_to_findings(r_nm)
    assert any(f.confirmed_defect and "non-manifold" in f.description.lower() for f in fnds)

    # 3. Degenerate triangle (zero-area duplicate vertex)
    d_verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    d_faces = np.array([[0, 1, 2], [0, 0, 3]], dtype=np.int64)
    d_p = _save_mesh(d_verts, d_faces, tmp_path / "degen.obj")
    r_deg = inspect_mesh_geometry(d_p)
    assert r_deg.degenerate_triangle_count == 1
    assert 1 in r_deg.degenerate_face_indices

    # 4. Inconsistent winding (one flipped triangle on closed cube)
    bad_faces = box.faces.copy()
    bad_faces[0] = bad_faces[0][::-1]
    w_p = _save_mesh(box.vertices, bad_faces, tmp_path / "bad_winding.obj")
    r_w = inspect_mesh_geometry(w_p)
    assert r_w.winding_consistent is False
    assert r_w.inconsistent_normal_edge_count >= 3
    assert r_w.volume is None

    # 5. NaN vertex coordinate
    nan_verts = box.vertices.copy()
    nan_verts[0, 0] = np.nan
    nan_p = _save_mesh(nan_verts, box.faces, tmp_path / "nan_box.obj")
    r_nan = inspect_mesh_geometry(nan_p)
    assert r_nan.invalid_coordinate_count == 1
    assert r_nan.valid is False

    # 6. Intentional 2-part separate geometry (equal size) vs tiny floating shard
    b1 = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    b2 = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    b2.apply_translation((3.0, 0.0, 0.0))
    two_p = tmp_path / "two_parts.glb"
    trimesh.util.concatenate([b1, b2]).export(str(two_p))
    r_two = inspect_mesh_geometry(two_p)
    assert r_two.disconnected_components == 2
    assert r_two.small_floater_count == 0  # MUST NOT falsely label equal part as floater!
    fnds_two = geometry_result_to_findings(r_two)
    assert not any(f.category == "floating_geometry" for f in fnds_two)

    # Tiny shard next to dense sphere (>200 faces)
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    shard = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    shard.apply_translation((1.6, 0.0, 0.0))
    sh_p = tmp_path / "floater.glb"
    trimesh.util.concatenate([sph, shard]).export(str(sh_p))
    r_sh = inspect_mesh_geometry(sh_p)
    assert r_sh.disconnected_components == 2
    assert r_sh.small_floater_count == 1
    fnds_sh = geometry_result_to_findings(r_sh)
    assert any(f.category == "floating_geometry" and not f.confirmed_defect for f in fnds_sh)

    # 7. Self-intersecting crossed triangles
    si_v = np.array(
        [
            [-1, 0, -1], [1, 0, -1], [0, 0, 1],   # lies in y=0
            [0, -1, -0.5], [0, 1, -0.5], [0, 0, 0.8],  # crosses y=0
        ],
        dtype=np.float64,
    )
    si_f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    # Add 2 dummy faces so len>=4
    si_v = np.vstack([si_v, [[5, 5, 5], [6, 5, 5], [5, 6, 5], [5, 5, 6]]])
    si_f = np.vstack([si_f, [[6, 7, 8], [6, 7, 9]]])
    si_p = _save_mesh(si_v, si_f, tmp_path / "self_intersect.obj")
    r_si = inspect_mesh_geometry(si_p, config=GeometryCheckConfig(check_self_intersections=True))
    assert r_si.self_intersection_pair_count is not None and r_si.self_intersection_pair_count >= 1


def _make_rgba_silhouette(path: Path, shapes: list[tuple[int, int, int, int]], size: int = 256) -> Path:
    img = np.zeros((size, size, 4), dtype=np.uint8)
    for x0, y0, x1, y1 in shapes:
        img[y0:y1, x0:x1] = (180, 180, 190, 255)
    cv2.imwrite(str(path), img)
    return path


def test_reference_comparison_exact_missing_excess_and_overlay(tmp_path: Path) -> None:
    # Exact match -> IoU ~= 1.0
    ref_ok = _make_rgba_silhouette(tmp_path / "ref_ok.png", [(80, 40, 176, 220)])
    ren_ok = _make_rgba_silhouette(tmp_path / "ren_ok.png", [(80, 40, 176, 220)])
    res_ok = compare_view_silhouette("front", ref_ok, ren_ok, overlay_output_path=tmp_path / "ov_ok.png")
    assert res_ok.silhouette_iou > 0.98
    assert not res_ok.low_confidence

    # Exact match at mismatched resolutions (1024px ref vs 512px render) -> IoU ~= 1.0
    ref_hi = _make_rgba_silhouette(tmp_path / "ref_hi.png", [(320, 160, 704, 880)], size=1024)
    ren_lo = _make_rgba_silhouette(tmp_path / "ren_lo.png", [(160, 80, 352, 440)], size=512)
    res_mm = compare_view_silhouette("front", ref_hi, ren_lo, overlay_output_path=tmp_path / "ov_mm.png")
    assert res_mm.silhouette_iou > 0.96, f"Expected IoU>0.96 across 1024 vs 512, got {res_mm.silhouette_iou}"
    assert not res_mm.low_confidence

    # Missing right protrusion -> Red pixels in overlay
    ref_m = _make_rgba_silhouette(tmp_path / "ref_m.png", [(70, 50, 150, 210), (150, 90, 225, 165)])
    ren_m = _make_rgba_silhouette(tmp_path / "ren_m.png", [(70, 50, 150, 210)])
    ov_m = tmp_path / "ov_m.png"
    res_m = compare_view_silhouette("front", ref_m, ren_m, overlay_output_path=ov_m)
    assert res_m.silhouette_iou < 0.85
    assert len(res_m.missing_regions) >= 1
    ov_bgra = cv2.imread(str(ov_m), cv2.IMREAD_UNCHANGED)
    red_mask = (ov_bgra[..., 2] > 200) & (ov_bgra[..., 1] < 100) & (ov_bgra[..., 0] < 100)
    assert int(red_mask.sum()) > 500

    # Excess bump -> Blue pixels in overlay
    ov_e = tmp_path / "ov_e.png"
    res_e = compare_view_silhouette("front", ren_m, ref_m, overlay_output_path=ov_e)
    assert len(res_e.excess_regions) >= 1
    ov_e_bgra = cv2.imread(str(ov_e), cv2.IMREAD_UNCHANGED)
    blue_mask = (ov_e_bgra[..., 0] > 200) & (ov_e_bgra[..., 2] < 100)
    assert int(blue_mask.sum()) > 500


def test_asymmetry_intentional_vs_duplicated(tmp_path: Path) -> None:
    # Reference has a distinct left-only protrusion; right side is plain
    ref_left = _make_rgba_silhouette(tmp_path / "ref_l.png", [(90, 60, 166, 210), (166, 80, 232, 130)])
    ref_right = _make_rgba_silhouette(tmp_path / "ref_r.png", [(90, 60, 166, 210)])

    # Case A: Render matches intentional asymmetry -> NOT flagged as duplicated!
    asym_ok = analyze_asymmetry_consistency(
        {"left": ref_left, "right": ref_right},
        {"left": ref_left, "right": ref_right},
    )
    assert asym_ok.available is True
    assert asym_ok.potential_mirrored_duplication is False

    # Case B: Render erroneously duplicated the protrusion onto BOTH sides -> flagged!
    ren_left_dup = _make_rgba_silhouette(tmp_path / "ren_l_dup.png", [(90, 60, 166, 210), (166, 80, 232, 130)])
    ren_right_dup = _make_rgba_silhouette(tmp_path / "ren_r_dup.png", [(90, 60, 166, 210), (24, 80, 90, 130)])
    asym_bad = analyze_asymmetry_consistency(
        {"left": ref_left, "right": ref_right},
        {"left": ren_left_dup, "right": ren_right_dup},
    )
    assert asym_bad.potential_mirrored_duplication is True

    summary = compare_references_to_renders(
        {"left": ref_left, "right": ref_right},
        {
            "left": {"clay": str(ren_left_dup), "silhouette": str(ren_left_dup)},
            "right": {"clay": str(ren_right_dup), "silhouette": str(ren_right_dup)},
        },
        tmp_path / "overlays",
    )
    fnds = comparison_to_findings(summary)
    assert any(f.category == "asymmetry_consistency" for f in fnds)
