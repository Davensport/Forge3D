"""Tier 2 synthetic Blender 5.2 tests for Milestone 4.5B.1 localized seam quality & safety gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components import (
    AssemblySafetyReport,
    AssemblyService,
    AttachmentSocket,
    ComponentCandidateRecord,
    ComponentNode,
    ComponentWorkspaceManager,
    FitPreviewRecord,
    Transform3D,
    parse_glb_json_chunk,
)
from forge3d.core.models import BlenderMode
from forge3d.project.manager import ProjectManager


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


def _open_cylinder(
    path: Path,
    *,
    z_min: float,
    z_max: float,
    radius: float,
    sections: int,
    remove_top: bool,
    flare_rate: float = 0.0,
    tilt_deg: float = 0.0,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    jitter: float = 0.0,
    seed: int = 1,
) -> Path:
    cyl = trimesh.creation.cylinder(radius=radius, height=(z_max - z_min), sections=sections)
    cyl = cyl.subdivide().subdivide()
    verts = cyl.vertices.copy()
    verts[:, 2] += 0.5 * (z_min + z_max)
    if flare_rate != 0.0:
        t = (verts[:, 2] - z_min) / max(1e-6, z_max - z_min)
        scale = 1.0 + flare_rate * (t if remove_top else (1.0 - t))
        verts[:, 0] *= scale
        verts[:, 1] *= scale
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        seam_z = z_max if remove_top else z_min
        mask = np.abs(verts[:, 2] - seam_z) < 0.015
        ang = np.arctan2(verts[mask, 1], verts[mask, 0]) + rng.uniform(-jitter, jitter, mask.sum())
        rad = np.hypot(verts[mask, 0], verts[mask, 1])
        verts[mask, 0] = rad * np.cos(ang)
        verts[mask, 1] = rad * np.sin(ang)
    cyl.vertices = verts
    target_z = z_max if remove_top else z_min
    keep = np.abs(cyl.triangles_center[:, 2] - target_z) > 1e-3
    m = cyl.submesh([np.where(keep)[0]], append=True)
    if abs(tilt_deg) > 1e-4:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [1.0, 0.0, 0.0]))
    if offset_xy != (0.0, 0.0):
        m.apply_translation([offset_xy[0], offset_xy[1], 0.0])
    _zup_to_yup(m).export(str(path), file_type="glb")
    return path


def _assert_clean_seam(rep: AssemblySafetyReport, label: str) -> None:
    chk = {c.name: c for c in rep.checks}
    assert len(rep.checks) == 13, f"{label}: expected 13 checks"
    assert chk["new_open_boundaries"].status == "passed", f"{label}: open={chk['new_open_boundaries']}"
    assert chk["non_manifold_geometry"].status == "passed", f"{label}: nm={chk['non_manifold_geometry']}"
    assert chk["self_intersections"].status == "passed", f"{label}: si={chk['self_intersections']}"
    assert chk["inverted_normals"].status == "passed", f"{label}: inv={chk['inverted_normals']}"
    assert chk["degenerate_triangles"].status == "passed", f"{label}: deg={chk['degenerate_triangles']}"
    assert chk["sliver_triangles"].status in ("passed", "warning"), f"{label}: sliver={chk['sliver_triangles']}"
    assert chk["excessive_edge_stretching"].status in ("passed", "warning"), f"{label}: stretch={chk['excessive_edge_stretching']}"
    assert chk["protected_region_displacement"].status == "passed", f"{label}: prot={chk['protected_region_displacement']}"
    assert chk["outside_band_invariance"].status == "passed", f"{label}: out={chk['outside_band_invariance']}"
    assert rep.failed_count == 0 and rep.unverified_count == 0, f"{label}: non-passing checks: {[c for c in rep.checks if c.status in ('failed', 'unverified')]}"


@pytest.mark.blender
def test_synthetic_seam_quality_matrix_and_candidate_switch_no_dups(tmp_path: Path) -> None:
    exe = _require_blender()
    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=40.0)

        cases = [
            # (name, host_kwargs, cand_kwargs)
            ("equal_density", dict(z_min=-0.6, z_max=0.0, radius=0.22, sections=24, remove_top=True), dict(z_min=0.04, z_max=0.55, radius=0.22, sections=24, remove_top=False)),
            ("unequal_5x_density", dict(z_min=-0.6, z_max=0.0, radius=0.20, sections=16, remove_top=True), dict(z_min=0.04, z_max=0.55, radius=0.20, sections=64, remove_top=False)),
            ("irregular_jittered", dict(z_min=-0.6, z_max=0.0, radius=0.22, sections=20, remove_top=True, jitter=0.025, seed=2), dict(z_min=0.04, z_max=0.55, radius=0.22, sections=44, remove_top=False, jitter=0.018, seed=7)),
            ("offset_and_tilted", dict(z_min=-0.6, z_max=0.0, radius=0.22, sections=24, remove_top=True), dict(z_min=0.05, z_max=0.55, radius=0.21, sections=36, remove_top=False, tilt_deg=8.0, offset_xy=(0.015, -0.012))),
            ("narrow_to_wide", dict(z_min=-0.6, z_max=0.0, radius=0.25, sections=28, remove_top=True), dict(z_min=0.05, z_max=0.55, radius=0.16, sections=42, remove_top=False)),
            ("curved_organic_flare", dict(z_min=-0.6, z_max=0.0, radius=0.20, sections=24, remove_top=True, flare_rate=0.22), dict(z_min=0.04, z_max=0.55, radius=0.18, sections=40, remove_top=False, flare_rate=0.20)),
        ]

        for name, hk, ck in cases:
            hp = _open_cylinder(tmp_path / f"{name}_host.glb", **hk)
            cp = _open_cylinder(tmp_path / f"{name}_cand.glb", **ck)
            out_p = tmp_path / f"{name}_merged.glb"
            prot = [{"label": "lower_locked", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, -0.30]}]
            res = bridge.execute_tool(
                "integrate_component_seam",
                {
                    "host_glb_path": str(hp),
                    "candidate_glb_path": str(cp),
                    "fit_transform": {"position": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                    "collar_width_frac": 0.04,
                    "taubin_iterations": 2,
                    "protected_aabbs": prot,
                    "expected_scale_range": [0.3, 3.0],
                    "output_glb_path": str(out_p),
                    "export_normals": False,
                    "component_label": name,
                },
            )
            rep = AssemblySafetyReport.model_validate(res["safety_report"])
            _assert_clean_seam(rep, name)
            assert Path(rep.diagnostic_summary["diag_glb_path"]).exists()
            assert Path(rep.diagnostic_summary["bridge_only_glb_path"]).exists()

        # Invalid deeply intersecting candidate MUST fail component_collisions and block Accept
        bad_h = _open_cylinder(tmp_path / "deep_h.glb", z_min=-0.6, z_max=0.0, radius=0.22, sections=20, remove_top=True)
        bad_c = _open_cylinder(tmp_path / "deep_c.glb", z_min=-0.18, z_max=0.45, radius=0.22, sections=24, remove_top=False)
        bad_out = tmp_path / "deep_merged.glb"
        bad_res = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(bad_h),
                "candidate_glb_path": str(bad_c),
                "fit_transform": {"position": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                "output_glb_path": str(bad_out),
                "component_label": "deep_bad",
            },
        )
        bad_rep = AssemblySafetyReport.model_validate(bad_res["safety_report"])
        bad_chk = {c.name: c for c in bad_rep.checks}
        assert bad_chk["component_collisions"].status == "failed"
        assert bad_rep.overall_passed is False
        assert bad_rep.overall_status == "failed"

        proj = ProjectManager.create(tmp_path / "ProjSwitch", "ProjSwitch")
        mgr = ComponentWorkspaceManager(proj)
        g = mgr.init_or_load_assembly(bad_h)
        sock = AttachmentSocket(owner_component_id=g.root_component_id, name="neck", local_transform=Transform3D(position=[0.0, 0.0, 0.0]), interface_radius=0.22)
        g.sockets[sock.socket_id] = sock
        node = ComponentNode(name="Head", role_tag="head", assembly_mode="seam_merge", parent_component_id=g.root_component_id, attached_socket_id=sock.socket_id, raw_mesh_rel_path=str(bad_h))
        c1 = ComponentCandidateRecord(component_id=node.component_id, label="C1", source_type="generated_regional", raw_mesh_rel_path=str(tmp_path / "equal_density_cand.glb"), raw_sha256="1" * 64)
        c2 = ComponentCandidateRecord(component_id=node.component_id, label="C2", source_type="generated_regional", raw_mesh_rel_path=str(tmp_path / "narrow_to_wide_cand.glb"), raw_sha256="2" * 64)
        node.candidates = [c1, c2]
        g.nodes[node.component_id] = node
        mgr.save_assembly(g)
        svc = AssemblyService(mgr)

        with pytest.raises(ValueError, match="component_collisions:failed"):
            svc.accept_seam_preview(g, FitPreviewRecord(component_id=node.component_id, assembly_mode="seam_merge", preview_glb_rel_path=str(bad_out), safety_report=bad_rep))

        # Candidate switching regression: C1 -> C2 -> C1 MUST ALWAYS emit strictly 2 mesh nodes (no Original_Ghost)
        for cid in (c1.candidate_id, c2.candidate_id, c1.candidate_id):
            prev = svc.preview_fit(g, node.component_id, cid, include_ghost_original=True, bridge=bridge)
            gltf = parse_glb_json_chunk(proj.root_dir / prev.preview_glb_rel_path)
            mesh_nodes = [str(n.get("name") or "") for n in gltf.get("nodes", []) if n.get("mesh") is not None]
            assert len(mesh_nodes) == 2, f"Expected strictly 2 mesh nodes on switch, got {mesh_nodes}"
            assert not any("ghost" in nm.lower() for nm in mesh_nodes)
    finally:
        bridge.disconnect()
