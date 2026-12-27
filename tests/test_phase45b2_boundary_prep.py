"""Tier 1 & Tier 2 tests for Milestone 4.5B.2 boundary conditioning, pedestal auto-clip,
and overshoot-clamped monotonic Hermite organic transitions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components import (
    AssemblySafetyReport,
    CandidatePrepSpec,
    normal_from_pitch_yaw_deg,
)
from forge3d.core.models import BlenderMode


def _require_blender() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 executable not found.")
    return installs[0].executable


def _zup_to_yup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    v = mesh.vertices.copy()
    x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2].copy()
    v[:, 0], v[:, 1], v[:, 2] = x, z, -y
    mesh.vertices = v
    return mesh


def _make_tube_zup(
    *,
    z_min: float,
    z_max: float,
    radius_x: float,
    radius_y: float,
    sections: int,
    rings: int = 12,
    remove_top: bool = False,
    remove_bottom: bool = False,
    pedestal_flare: float = 0.0,
    tilt_deg: float = 0.0,
    inject_micro_edges: bool = False,
) -> trimesh.Trimesh:
    """Create a clean open/closed lofted tube (supports elliptical cross-section & pedestal flare)."""
    zs = np.linspace(z_min, z_max, rings)
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    if inject_micro_edges:
        # Insert several clustered micro-angles (~2e-5 rad spacing) along the bottom rim
        base_a = angles[0]
        micro = np.array([base_a + 1.0e-4, base_a + 2.0e-4, base_a + 3.0e-4, base_a + 4.5e-4])
        angles = np.sort(np.concatenate([angles, micro]))
    ns = len(angles)

    verts: list[list[float]] = []
    for ri, z in enumerate(zs):
        t = ri / max(1, rings - 1)
        flare = 1.0
        if pedestal_flare > 0.0 and t < 0.22:
            flare = 1.0 + pedestal_flare * ((0.22 - t) / 0.22)
        for ang in angles:
            verts.append([radius_x * flare * math.cos(ang), radius_y * flare * math.sin(ang), float(z)])

    faces: list[list[int]] = []
    for ri in range(rings - 1):
        b0 = ri * ns
        b1 = (ri + 1) * ns
        for si in range(ns):
            sn = (si + 1) % ns
            faces.append([b0 + si, b0 + sn, b1 + sn])
            faces.append([b0 + si, b1 + sn, b1 + si])

    if not remove_bottom:
        c_bot = len(verts)
        verts.append([0.0, 0.0, float(z_min)])
        for si in range(ns):
            sn = (si + 1) % ns
            faces.append([c_bot, sn, si])
    if not remove_top:
        c_top = len(verts)
        verts.append([0.0, 0.0, float(z_max)])
        base_t = (rings - 1) * ns
        for si in range(ns):
            sn = (si + 1) % ns
            faces.append([c_top, base_t + si, base_t + sn])

    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=False)
    if abs(tilt_deg) > 1e-4:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [1.0, 0.0, 0.0]))
    return m


def test_candidate_prep_spec_auto_detect_defaults_and_backwards_compat() -> None:
    s_default = CandidatePrepSpec()
    assert s_default.auto_detect_pedestal_clip is False

    s_auto = CandidatePrepSpec(auto_detect_pedestal_clip=True, clip_plane_normal=[0.0, -0.34, 0.94])
    dumped = s_auto.model_dump(mode="json")
    assert dumped["auto_detect_pedestal_clip"] is True
    assert CandidatePrepSpec.model_validate(dumped).auto_detect_pedestal_clip is True

    # Legacy serialized dicts without auto_detect_pedestal_clip must validate cleanly
    legacy = {
        "clip_plane_origin": [0.0, 0.0, -0.5],
        "clip_plane_normal": [0.0, 0.0, 1.0],
        "remove_micro_specks_only": True,
    }
    assert CandidatePrepSpec.model_validate(legacy).auto_detect_pedestal_clip is False


@pytest.mark.blender
def test_phase45b2_handle_invalidation_pedestal_autoclip_and_elliptical_step(tmp_path: Path) -> None:
    exe = _require_blender()
    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=40.0)

        # ------------------------------------------------------------------
        # 1. Subdivide-edges handle-invalidation regression
        # Coarse host (forces spl_a > 0) + dense candidate with 2e-5 micro-edges
        # ------------------------------------------------------------------
        hp1 = tmp_path / "coarse_host.glb"
        cp1 = tmp_path / "micro_cand.glb"
        out1 = tmp_path / "case1_merged.glb"
        _zup_to_yup(_make_tube_zup(z_min=-0.6, z_max=0.0, radius_x=0.22, radius_y=0.22, sections=10, rings=8, remove_top=True)).export(str(hp1))
        _zup_to_yup(_make_tube_zup(z_min=0.05, z_max=0.55, radius_x=0.21, radius_y=0.21, sections=56, rings=10, remove_bottom=True, inject_micro_edges=True)).export(str(cp1))

        res1 = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(hp1),
                "candidate_glb_path": str(cp1),
                "fit_transform": {"position": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                "collar_width_frac": 0.04,
                "taubin_iterations": 2,
                "protected_aabbs": [{"label": "lower_lock", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, -0.35]}],
                "expected_scale_range": [0.3, 3.0],
                "output_glb_path": str(out1),
                "export_normals": False,
                "component_label": "handle_inv_reg",
            },
        )
        rep1 = AssemblySafetyReport.model_validate(res1["safety_report"])
        diag1 = rep1.diagnostic_summary
        chk1 = {c.name: c for c in rep1.checks}
        assert diag1["conditioned_host_collapse_split"][1] > 0, f"Expected host split > 0 to exercise handle invalidation, got {diag1}"
        assert diag1["conditioned_cand_collapse_split"][0] > 0, f"Expected candidate micro-edge collapses > 0, got {diag1}"
        assert chk1["excessive_edge_stretching"].status == "passed", f"stretch={chk1['excessive_edge_stretching']}"
        assert chk1["sliver_triangles"].status == "passed", f"slivers={chk1['sliver_triangles']}"
        assert rep1.overall_status == "passed", f"non-pass checks: {[c for c in rep1.checks if c.status != 'passed']}"

        # ------------------------------------------------------------------
        # 2. Flared pedestal auto-clip + oblique (20 deg) organic attachment
        # ------------------------------------------------------------------
        oblique_n = normal_from_pitch_yaw_deg(20.0, 0.0)
        raw_ped = tmp_path / "pedestal_raw.glb"
        prep_ped = tmp_path / "pedestal_prepped.glb"
        hp2 = tmp_path / "oblique_host.glb"
        out2 = tmp_path / "case2_merged.glb"
        _zup_to_yup(_make_tube_zup(z_min=0.0, z_max=0.90, radius_x=0.18, radius_y=0.18, sections=40, rings=24, pedestal_flare=0.55)).export(str(raw_ped))
        _zup_to_yup(_make_tube_zup(z_min=-0.65, z_max=0.0, radius_x=0.19, radius_y=0.19, sections=28, rings=10, remove_top=True, tilt_deg=20.0)).export(str(hp2))

        prep_res = bridge.execute_tool(
            "prepare_component_candidate",
            {
                "input_glb_path": str(raw_ped),
                "output_glb_path": str(prep_ped),
                "prep_spec": CandidatePrepSpec(
                    auto_detect_pedestal_clip=True,
                    clip_plane_normal=oblique_n,
                    remove_micro_specks_only=True,
                    clean_degenerates=True,
                ).model_dump(mode="json"),
                "export_normals": False,
            },
        )
        prof = prep_res["profile_analysis"]
        assert prof["detected_pedestal"] is True, f"Expected pedestal detection, got {prof}"
        assert prof["auto_clip_applied"] is True, f"Expected auto clip applied, got {prof}"

        # Fit prepped candidate just above oblique host rim using computed transform
        fit2 = bridge.execute_tool(
            "fit_component_to_socket",
            {
                "host_glb_path": str(hp2),
                "candidate_glb_path": str(prep_ped),
                "socket_origin_blender": [0.0, 0.0, 0.0],
                "socket_normal_blender": oblique_n,
                "fit_spec": {
                    "align_normal": True,
                    "uniform_scale": 1.0,
                    "offset_blender": [round(oblique_n[0] * 0.05, 5), round(oblique_n[1] * 0.05, 5), round(oblique_n[2] * 0.05, 5)],
                },
                "fitted_preview_glb_path": str(tmp_path / "case2_fit.glb"),
                "export_normals": False,
            },
        )
        res2 = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(hp2),
                "candidate_glb_path": str(prep_ped),
                "fit_transform": fit2["computed_transform"],
                "collar_width_frac": 0.04,
                "taubin_iterations": 2,
                "protected_aabbs": [{"label": "lower_host", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, -0.35]}],
                "expected_scale_range": [0.3, 3.0],
                "output_glb_path": str(out2),
                "export_normals": False,
                "component_label": "pedestal_oblique",
            },
        )
        rep2 = AssemblySafetyReport.model_validate(res2["safety_report"])
        chk2 = {c.name: c for c in rep2.checks}
        assert rep2.failed_count == 0 and rep2.unverified_count == 0, f"case2 checks: {[c for c in rep2.checks if c.status != 'passed']}"
        assert chk2["new_open_boundaries"].status == "passed"
        assert chk2["non_manifold_geometry"].status == "passed"
        assert chk2["self_intersections"].status == "passed"
        assert chk2["inverted_normals"].status == "passed"
        assert chk2["excessive_edge_stretching"].status == "passed"
        assert chk2["protected_region_displacement"].status == "passed"
        assert chk2["outside_band_invariance"].status == "passed"
        assert fit2["computed_transform"] is not None

        # ------------------------------------------------------------------
        # 3. Elliptical non-circular (1.45:1) + steep narrow-to-wide step (r=0.25 -> 0.16, dz=0.022)
        # Verify monotonic Hermite produces zero axial overshoot & clean dihedral
        # ------------------------------------------------------------------
        hp3 = tmp_path / "ellip_host.glb"
        cp3 = tmp_path / "ellip_cand.glb"
        out3 = tmp_path / "case3_merged.glb"
        _zup_to_yup(_make_tube_zup(z_min=-0.55, z_max=0.0, radius_x=0.25, radius_y=0.25 / 1.45, sections=36, rings=10, remove_top=True)).export(str(hp3))
        _zup_to_yup(_make_tube_zup(z_min=0.022, z_max=0.52, radius_x=0.16, radius_y=0.16 / 1.45, sections=42, rings=10, remove_bottom=True)).export(str(cp3))

        res3 = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(hp3),
                "candidate_glb_path": str(cp3),
                "fit_transform": {"position": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                "collar_width_frac": 0.04,
                "taubin_iterations": 2,
                "protected_aabbs": [{"label": "lower_host", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, -0.35]}],
                "expected_scale_range": [0.3, 3.0],
                "output_glb_path": str(out3),
                "export_normals": False,
                "component_label": "ellip_step",
            },
        )
        rep3 = AssemblySafetyReport.model_validate(res3["safety_report"])
        diag3 = rep3.diagnostic_summary
        assert rep3.overall_status == "passed", f"case3 non-pass: {[c for c in rep3.checks if c.status != 'passed']}"
        assert diag3["max_internal_bridge_dihedral_deg"] <= 75.0, f"dihedral={diag3['max_internal_bridge_dihedral_deg']}"
        bc = diag3["boundary_compatibility"]
        assert bc["host_aspect_ratio"] > 1.35 and bc["cand_aspect_ratio"] > 1.35
        assert bc["radial_mismatch_ratio"] > 1.45

        # Verify monotonic axial bounds on bridge-only GLB (zero raised collar lip overshoot!)
        bridge_mesh = trimesh.load(diag3["bridge_only_glb_path"], force="mesh", process=False)
        # GLB is Y-up -> Blender Z is Y in trimesh
        by = bridge_mesh.vertices[:, 1]
        assert float(by.min()) >= -0.002, f"Bridge overshot downward below host rim: min_z={by.min():.5f}"
        assert float(by.max()) <= 0.024, f"Bridge overshot upward above cand rim: max_z={by.max():.5f}"
    finally:
        bridge.disconnect()
