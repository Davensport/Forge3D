"""Tier 1 fast unit & offscreen UI tests for Milestone 4.5B.1 safety gate & duplicate-ghost guards."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from forge3d.components import (
    AssemblySafetyReport,
    AssemblyService,
    AttachmentSocket,
    ComponentCandidateRecord,
    ComponentNode,
    ComponentWorkspaceManager,
    FitPreviewRecord,
    SafetyCheckResult,
    Transform3D,
)
from forge3d.config.settings import AppSettings
from forge3d.project.manager import ProjectManager
from forge3d.ui.widgets.components_panel import ComponentsPanel


def _write_glb_with_nodes(path: Path, node_names: list[str]) -> Path:
    gltf = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": list(range(len(node_names)))}],
        "meshes": [{"name": f"Mesh_{i}"} for i in range(len(node_names))],
        "nodes": [{"name": nm, "mesh": i} for i, nm in enumerate(node_names)],
    }
    jbytes = json.dumps(gltf).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 20 + len(jbytes)))
        fh.write(struct.pack("<II", len(jbytes), 0x4E4F534A))
        fh.write(jbytes)
    return path


def test_safety_report_4_states_and_anti_spoofing_validator() -> None:
    # 1. Clean pass
    r_ok = AssemblySafetyReport(
        checks=[
            SafetyCheckResult(name="a", status="passed"),
            SafetyCheckResult(name="b", status="passed"),
        ]
    )
    assert r_ok.overall_status == "passed"
    assert r_ok.overall_passed is True
    assert (r_ok.total_count, r_ok.passed_count, r_ok.warning_count, r_ok.failed_count, r_ok.unverified_count) == (2, 2, 0, 0, 0)

    # 2. Warnings must NEVER appear as a bare clean pass
    r_warn = AssemblySafetyReport(
        overall_status="passed",  # attempt to spoof clean pass
        overall_passed=True,
        checks=[
            SafetyCheckResult(name="a", status="passed"),
            SafetyCheckResult(name="b", status="warning", value="8.0%", detail="Between 5% and 12%"),
        ],
    )
    assert r_warn.overall_status == "passed_with_warnings"
    assert r_warn.overall_passed is True
    assert r_warn.warning_count == 1 and r_warn.passed_count == 1 and r_warn.total_count == 2

    # 3. Failed check overrides spoofed overall_passed=True
    r_fail = AssemblySafetyReport(
        overall_status="passed",
        overall_passed=True,
        checks=[
            SafetyCheckResult(name="a", status="passed"),
            SafetyCheckResult(name="b", status="failed", value=42, detail="Confirmed intersection"),
        ],
    )
    assert r_fail.overall_status == "failed"
    assert r_fail.overall_passed is False
    assert r_fail.failed_count == 1

    # 4. Unverified overrides spoofed overall_passed=True
    r_unv = AssemblySafetyReport(
        overall_status="passed",
        overall_passed=True,
        checks=[
            SafetyCheckResult(name="a", status="passed"),
            SafetyCheckResult(name="b", status="unverified", detail="Collar exceeded cap"),
        ],
    )
    assert r_unv.overall_status == "unverified"
    assert r_unv.overall_passed is False
    assert r_unv.has_unverified is True
    assert r_unv.unverified_count == 1

    # 5. Empty checks -> unverified
    r_empty = AssemblySafetyReport(overall_status="passed", overall_passed=True, checks=[])
    assert r_empty.overall_status == "unverified"
    assert r_empty.overall_passed is False


def test_accept_seam_blocks_missing_empty_failed_and_unverified(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "ProjGate45b1", "ProjGate45b1")
    raw = _write_glb_with_nodes(proj.generated_raw_meshes_dir / "base.glb", ["Host_Base"])
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(raw)
    node = ComponentNode(name="Part", role_tag="part", assembly_mode="seam_merge", parent_component_id=graph.root_component_id)
    graph.nodes[node.component_id] = node
    mgr.save_assembly(graph)
    svc = AssemblyService(mgr)
    prev_glb = _write_glb_with_nodes(svc.previews_dir / "p.glb", ["Assembled_part"])

    # Missing report
    with pytest.raises(ValueError, match="missing or empty"):
        svc.accept_seam_preview(graph, FitPreviewRecord(component_id=node.component_id, assembly_mode="seam_merge", preview_glb_rel_path=str(prev_glb)))

    # Empty checks
    with pytest.raises(ValueError, match="missing or empty"):
        svc.accept_seam_preview(graph, FitPreviewRecord(component_id=node.component_id, assembly_mode="seam_merge", preview_glb_rel_path=str(prev_glb), safety_report=AssemblySafetyReport(checks=[])))

    # Failed check (with actionable reason)
    bad = AssemblySafetyReport(checks=[SafetyCheckResult(name="sliver_triangles", status="failed", value="30.8%", detail="Exceeds 12%")])
    with pytest.raises(ValueError, match="sliver_triangles:failed"):
        svc.accept_seam_preview(graph, FitPreviewRecord(component_id=node.component_id, assembly_mode="seam_merge", preview_glb_rel_path=str(prev_glb), safety_report=bad))

    # Unverified check
    unv = AssemblySafetyReport(checks=[SafetyCheckResult(name="self_intersections", status="unverified", detail="Cap exceeded")])
    with pytest.raises(ValueError, match="self_intersections:unverified"):
        svc.accept_seam_preview(graph, FitPreviewRecord(component_id=node.component_id, assembly_mode="seam_merge", preview_glb_rel_path=str(prev_glb), safety_report=unv))


def test_preview_fit_blocks_embedded_ghost_or_duplicate_nodes(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "ProjGhost", "ProjGhost")
    raw = _write_glb_with_nodes(proj.generated_raw_meshes_dir / "base.glb", ["Host_Base"])
    cand_p = _write_glb_with_nodes(proj.generated_raw_meshes_dir / "cand.glb", ["Cand"])
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(raw)
    sock = AttachmentSocket(owner_component_id=graph.root_component_id, name="mount", local_transform=Transform3D())
    graph.sockets[sock.socket_id] = sock
    node = ComponentNode(
        name="Head",
        role_tag="head",
        assembly_mode="seam_merge",
        parent_component_id=graph.root_component_id,
        attached_socket_id=sock.socket_id,
        raw_mesh_rel_path=str(raw.relative_to(proj.root_dir)),
    )
    cand = ComponentCandidateRecord(
        component_id=node.component_id,
        label="C1",
        source_type="generated_regional",
        raw_mesh_rel_path=str(cand_p.relative_to(proj.root_dir)),
        raw_sha256="0" * 64,
    )
    node.candidates.append(cand)
    graph.nodes[node.component_id] = node
    mgr.save_assembly(graph)
    svc = AssemblyService(mgr)

    fake_bridge = MagicMock()

    def _bad_fit(tool_name, params):
        _write_glb_with_nodes(Path(params["fitted_preview_glb_path"]), ["Candidate_Fitted", "Host_Base", "Original_Ghost"])
        return {
            "computed_transform": Transform3D().model_dump(mode="json"),
            "common_coord_boundary_ratio": 1.0,
            "collision_stats": {"overlap_pair_count": 0, "distance_mean": 0.0, "distance_max": 0.0},
        }

    fake_bridge.execute_tool.side_effect = _bad_fit
    with pytest.raises(RuntimeError, match="duplicate/ghost guard"):
        svc.preview_fit(graph, node.component_id, cand.candidate_id, include_ghost_original=True, bridge=fake_bridge)


@pytest.mark.ui
def test_components_panel_displays_all_5_safety_counts_and_blocks_accept(qtbot) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    panel = ComponentsPanel(settings=AppSettings())
    qtbot.addWidget(panel)

    # Not run -> Accept disabled
    panel.update_safety_report(None)
    assert panel.accept_asm_btn.isEnabled() is False

    # Clean pass
    panel.update_safety_report(AssemblySafetyReport(checks=[SafetyCheckResult(name="a", status="passed")] * 13))
    assert "Safety Gate: PASSED (" in panel.safety_badge_lbl.text()
    assert "13: 13 pass · 0 warn · 0 fail · 0 unv" in panel.safety_badge_lbl.text()
    assert panel.accept_asm_btn.isEnabled() is True

    # Passed with warnings -> MUST NOT show bare PASSED!
    panel.update_safety_report(AssemblySafetyReport(checks=[
        *[SafetyCheckResult(name=f"p{i}", status="passed") for i in range(11)],
        SafetyCheckResult(name="sliver_triangles", status="warning", value="7.5%", detail="Within 12%"),
        SafetyCheckResult(name="excessive_edge_stretching", status="warning", value=20.1, detail="Within 28"),
    ]))
    txt = panel.safety_badge_lbl.text()
    assert "PASSED WITH WARNINGS" in txt
    assert "13: 11 pass · 2 warn · 0 fail · 0 unv" in txt
    assert "sliver_triangles" in panel.safety_badge_lbl.toolTip()
    assert panel.accept_asm_btn.isEnabled() is True

    # Failed -> Accept disabled
    panel.update_safety_report(AssemblySafetyReport(checks=[
        SafetyCheckResult(name="self_intersections", status="failed", value=9, detail="Confirmed SI"),
        SafetyCheckResult(name="a", status="passed"),
    ]))
    assert "FAILED" in panel.safety_badge_lbl.text()
    assert "2: 1 pass · 0 warn · 1 fail · 0 unv" in panel.safety_badge_lbl.text()
    assert panel.accept_asm_btn.isEnabled() is False

    # Unverified -> Accept disabled
    panel.update_safety_report(AssemblySafetyReport(checks=[
        SafetyCheckResult(name="self_intersections", status="unverified", detail="Cap exceeded"),
        SafetyCheckResult(name="a", status="passed"),
    ]))
    assert "UNVERIFIED" in panel.safety_badge_lbl.text()
    assert "2: 1 pass · 0 warn · 0 fail · 1 unv" in panel.safety_badge_lbl.text()
    assert panel.accept_asm_btn.isEnabled() is False
