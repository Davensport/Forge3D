"""D13 Phase 9 Automated Visual, Geometric & Functional Asset Validator.

Explicitly separates:
  - `technical_export_ok`: valid GLB binary, loads cleanly, non-empty nodes/materials
  - `visual_quality_status`: silhouette IoU, texture resolution, seam-aware topology,
    floating geometry, unintended thin horizontal strands, color/material sanity, VLM review
  - `functional_quality_status`: component ownership, zero-duplicate nodes, isolation delta,
    clean empty parent, pivot/joint metadata & linked motion coupling

Never marks an asset as fully successful solely because it exported or imported cleanly!
"""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from forge3d.components.fidelity_texturing import audit_glb_textures
from forge3d.generation.candidate_evaluator import _compute_mesh_health_and_detail

logger = logging.getLogger(__name__)


class ValidationDefect(BaseModel):
    """Structured defect reported visibly by automated Forge3D validation."""

    code: str
    severity: str = "warning"  # "info" | "warning" | "error"
    category: str = "geometry"  # "export" | "geometry" | "texture" | "ownership" | "functional" | "visual"
    message: str
    suggested_repair: str = ""
    detected_by: str = "deterministic_forge3d"


class D13AssetValidationReport(BaseModel):
    """Complete D13 quality gate report separating export success from visual/functional quality."""

    glb_path: str
    technical_export_ok: bool = False
    visual_quality_status: str = "unverified"  # "passed" | "passed_with_warnings" | "failed"
    functional_quality_status: str = "unverified"  # "passed" | "passed_with_warnings" | "failed"
    overall_status: str = "unverified"  # "passed" | "passed_with_warnings" | "failed"
    mesh_node_count: int = 0
    empty_socket_count: int = 0
    unique_triangles: int = 0
    rendered_triangles: int = 0
    instanced_mesh_count: int = 0
    material_count: int = 0
    max_texture_res: int = 0
    min_texture_res: int = 0
    has_uv0: bool = False
    geom_non_manifold_edges: int = 0
    raw_non_manifold_edges: int = 0
    degenerate_faces: int = 0
    geom_disconnected_islands: int = 0
    floating_island_ratio: float = 0.0
    laplacian_detail_edge_normalized: float = 0.0
    silhouette_iou_mean: float | None = None
    duplicate_node_names: list[str] = Field(default_factory=list)
    joint_node_count: int = 0
    linked_driver_count: int = 0
    clean_parent_checked: bool = False
    defects: list[ValidationDefect] = Field(default_factory=list)
    vlm_review: dict[str, Any] = Field(default_factory=dict)
    d12_attribution: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "detected_automatically_by_forge3d": [],
            "repaired_automatically_by_forge3d": [],
        }
    )


def _parse_glb_structure(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return {"ok": False, "error": "Invalid GLB header."}
    clen, ctype = struct.unpack_from("<II", data := raw, 12)
    if ctype != 0x4E4F534A or 20 + clen > len(data):
        return {"ok": False, "error": "Missing JSON chunk in GLB."}
    gltf = json.loads(data[20 : 20 + clen].decode("utf-8"))
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    accessors = gltf.get("accessors") or []

    def _mesh_tris(m_idx: int) -> int:
        if m_idx < 0 or m_idx >= len(meshes):
            return 0
        t = 0
        for pr in meshes[m_idx].get("primitives") or []:
            if "indices" in pr:
                t += int(accessors[int(pr["indices"])].get("count", 0)) // 3
            else:
                pa = (pr.get("attributes") or {}).get("POSITION")
                if pa is not None:
                    t += int(accessors[int(pa)].get("count", 0)) // 3
        return t

    seen_mesh_idx: dict[int, int] = {}
    rendered_tris = 0
    mesh_nodes: list[str] = []
    empty_sockets: list[str] = []
    joint_nodes = 0
    linked_drivers = 0
    name_counts: dict[str, int] = {}

    for n in nodes:
        nm = str(n.get("name") or "")
        if nm:
            name_counts[nm] = name_counts.get(nm, 0) + 1
        extras = n.get("extras") or {}
        jk = str(extras.get("forge3d_joint_kind") or "")
        if jk and jk != "fixed":
            joint_nodes += 1
        ld_raw = extras.get("forge3d_linked_drivers_json")
        if ld_raw:
            try:
                parsed = json.loads(ld_raw) if isinstance(ld_raw, str) else ld_raw
                if isinstance(parsed, list):
                    linked_drivers += len(parsed)
            except Exception:
                pass
        if "mesh" in n and n["mesh"] is not None:
            mi = int(n["mesh"])
            mesh_nodes.append(nm)
            t = _mesh_tris(mi)
            rendered_tris += t
            seen_mesh_idx[mi] = seen_mesh_idx.get(mi, 0) + 1
        elif nm.lower().startswith("socket_"):
            empty_sockets.append(nm)

    unique_tris = sum(_mesh_tris(mi) for mi in seen_mesh_idx.keys())
    instanced_cnt = sum(1 for c in seen_mesh_idx.values() if c > 1)
    dup_names = [nm for nm, c in name_counts.items() if c > 1]
    return {
        "ok": True,
        "mesh_node_count": len(mesh_nodes),
        "mesh_node_names": mesh_nodes,
        "empty_socket_count": len(empty_sockets),
        "unique_triangles": int(unique_tris),
        "rendered_triangles": int(rendered_tris),
        "instanced_mesh_count": int(instanced_cnt),
        "duplicate_node_names": dup_names,
        "joint_node_count": joint_nodes,
        "linked_driver_count": linked_drivers,
        "material_count": len(gltf.get("materials") or []),
    }


def _detect_unintended_thin_strands(glb_path: Path) -> int:
    """Detect stray thin horizontal bridge strands crossing open cavities (pure NumPy)."""
    try:
        sc = trimesh.load(str(glb_path), force="scene", process=False)
        geoms = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
        suspicious = 0
        for g in geoms:
            if not isinstance(g, trimesh.Trimesh) or len(g.faces) < 20:
                continue
            v = np.asarray(g.vertices, dtype=np.float32)
            ext = v.max(axis=0) - v.min(axis=0)
            if len(g.faces) < 80:
                # Very low-poly needle/bridge far wider horizontally than vertically
                if (max(ext[0], ext[2]) > 0.30) and (ext[1] < 0.03) and (min(ext[0], ext[2]) < 0.03):
                    suspicious += 1
        return suspicious
    except Exception:
        return 0


def run_d13_asset_validation(
    glb_path: str | Path,
    *,
    empty_parent_glb_path: str | Path | None = None,
    silhouette_iou_mean: float | None = None,
    isolation_diffs_pct: dict[str, float] | None = None,
    expected_min_components: int = 1,
    expected_min_texture_res: int = 1024,
    vlm_review: dict[str, Any] | None = None,
) -> D13AssetValidationReport:
    """Execute full D13 automated quality validation separating export vs visual vs functional."""
    p = Path(glb_path).resolve()
    rep = D13AssetValidationReport(glb_path=str(p))
    defects: list[ValidationDefect] = []

    if not p.exists():
        defects.append(ValidationDefect(code="MISSING_GLB", severity="error", category="export", message=f"GLB not found: {p}"))
        rep.defects = defects
        rep.visual_quality_status = "failed"
        rep.functional_quality_status = "failed"
        rep.overall_status = "failed"
        return rep

    gs = _parse_glb_structure(p)
    if not gs.get("ok") or int(gs["mesh_node_count"]) == 0 or int(gs["rendered_triangles"]) == 0:
        defects.append(ValidationDefect(code="INVALID_GLB", severity="error", category="export", message=str(gs.get("error") or "GLB contains zero mesh triangles.")))
        rep.defects = defects
        rep.visual_quality_status = "failed"
        rep.functional_quality_status = "failed"
        rep.overall_status = "failed"
        return rep

    rep.technical_export_ok = True
    rep.mesh_node_count = int(gs["mesh_node_count"])
    rep.empty_socket_count = int(gs["empty_socket_count"])
    rep.unique_triangles = int(gs["unique_triangles"])
    rep.rendered_triangles = int(gs["rendered_triangles"])
    rep.instanced_mesh_count = int(gs["instanced_mesh_count"])
    rep.material_count = int(gs["material_count"])
    rep.duplicate_node_names = list(gs["duplicate_node_names"])
    rep.joint_node_count = int(gs["joint_node_count"])
    rep.linked_driver_count = int(gs["linked_driver_count"])

    tex = audit_glb_textures(p)
    rep.max_texture_res = int(tex.get("max_res", 0))
    rep.min_texture_res = int(tex.get("min_res", 0))
    rep.has_uv0 = bool(tex.get("has_uv0", False))

    hd = _compute_mesh_health_and_detail(p)
    if hd.get("ok"):
        rep.raw_non_manifold_edges = int(hd["non_manifold_edges"])
        rep.geom_non_manifold_edges = int(hd.get("geom_non_manifold_edges", hd["non_manifold_edges"]))
        rep.degenerate_faces = int(hd["degenerate_faces"])
        rep.geom_disconnected_islands = int(hd.get("geom_disconnected_islands", hd["disconnected_islands"]))
        rep.floating_island_ratio = float(hd["floating_island_ratio"])
        rep.laplacian_detail_edge_normalized = float(hd.get("laplacian_detail_edge_normalized", 0.0))

    rep.silhouette_iou_mean = silhouette_iou_mean

    # --- Visual & Geometry Checks ---
    if not rep.has_uv0:
        defects.append(ValidationDefect(code="MISSING_UV0", severity="error", category="texture", message="GLB lacks UV0 coordinates.", suggested_repair="Run xatlas UV unwrap."))
    if rep.max_texture_res == 0:
        defects.append(ValidationDefect(code="NO_EMBEDDED_TEXTURES", severity="warning", category="texture", message="GLB has no embedded PBR textures.", suggested_repair="Run PBR texturing stage."))
    elif rep.max_texture_res < expected_min_texture_res:
        defects.append(ValidationDefect(code="LOW_TEXTURE_RES", severity="warning", category="texture", message=f"Max texture resolution {rep.max_texture_res}px < {expected_min_texture_res}px."))

    if rep.degenerate_faces > max(10, int(0.005 * rep.rendered_triangles)):
        defects.append(ValidationDefect(code="DEGENERATE_FACES", severity="warning", category="geometry", message=f"{rep.degenerate_faces} degenerate triangles detected.", suggested_repair="Run clean_degenerate_geometry."))

    if rep.mesh_node_count == 1 and rep.floating_island_ratio > 0.15:
        defects.append(ValidationDefect(code="HIGH_FLOATING_ISLAND_RATIO", severity="warning", category="geometry", message=f"High floating island ratio ({rep.floating_island_ratio*100:.1f}%) on single-node mesh."))

    stray_strands = _detect_unintended_thin_strands(p)
    if stray_strands > 0:
        defects.append(ValidationDefect(code="UNINTENDED_THIN_STRANDS", severity="warning", category="geometry", message=f"{stray_strands} thin horizontal stray strand(s) detected."))

    if silhouette_iou_mean is not None and silhouette_iou_mean < 0.72:
        defects.append(ValidationDefect(code="LOW_SILHOUETTE_IOU", severity="warning", category="visual", message=f"Mean silhouette IoU {silhouette_iou_mean:.3f} < 0.72."))

    # --- Ownership & Functional Checks ---
    if rep.duplicate_node_names:
        defects.append(ValidationDefect(code="DUPLICATE_NODE_NAMES", severity="error", category="ownership", message=f"Duplicate GLB node names: {rep.duplicate_node_names[:5]}"))
    if rep.mesh_node_count < expected_min_components:
        defects.append(ValidationDefect(code="INSUFFICIENT_DECOMPOSITION", severity="warning", category="functional", message=f"Mesh node count {rep.mesh_node_count} < expected {expected_min_components}."))
    if isolation_diffs_pct:
        no_diff = [k for k, v in isolation_diffs_pct.items() if float(v) < 0.5]
        if no_diff:
            defects.append(ValidationDefect(code="ISOLATION_NO_VISUAL_CHANGE", severity="error", category="functional", message=f"Isolating component(s) caused <0.5% pixel change: {no_diff}"))

    if empty_parent_glb_path is not None and Path(empty_parent_glb_path).exists():
        ep_gs = _parse_glb_structure(Path(empty_parent_glb_path))
        rep.clean_parent_checked = bool(ep_gs.get("ok"))
        if ep_gs.get("ok") and int(ep_gs["rendered_triangles"]) >= rep.rendered_triangles and rep.mesh_node_count > 1:
            defects.append(ValidationDefect(code="EMPTY_PARENT_NOT_REDUCED", severity="warning", category="functional", message="Empty parent GLB has as many triangles as assembled GLB."))

    if vlm_review:
        rep.vlm_review = dict(vlm_review)
        for dv in (vlm_review.get("defects") or []):
            if isinstance(dv, dict) and dv.get("message"):
                defects.append(
                    ValidationDefect(
                        code=str(dv.get("code") or "VLM_DEFECT"),
                        severity=str(dv.get("severity") or "warning"),
                        category="visual",
                        message=str(dv["message"]),
                        detected_by="local_qwen3_vl_8b",
                    )
                )

    vis_cats = {"geometry", "texture", "visual"}
    fn_cats = {"ownership", "functional"}
    vis_defs = [d for d in defects if d.category in vis_cats]
    fn_defs = [d for d in defects if d.category in fn_cats]

    def _status(ds: list[ValidationDefect]) -> str:
        if any(d.severity == "error" for d in ds):
            return "failed"
        if any(d.severity == "warning" for d in ds):
            return "passed_with_warnings"
        return "passed"

    rep.visual_quality_status = _status(vis_defs)
    rep.functional_quality_status = _status(fn_defs)
    rep.overall_status = _status(defects)
    rep.defects = defects
    rep.d12_attribution["detected_automatically_by_forge3d"] = [d.code for d in defects]
    return rep


def run_local_vlm_visual_review(
    render_paths: list[str | Path],
    *,
    models_dir: Path | None,
    llama_server_path: str | Path = "",
    gpu_manager: Any | None = None,
) -> dict[str, Any]:
    """Optional offline Qwen3-VL-8B visual defect review on downscaled rendered views."""
    import re
    from forge3d.hardware.gpu_manager import GpuResourceManager
    from forge3d.models.catalog import get_model_entry
    from forge3d.vision.backends.llamacpp_backend import (
        LlamaCppVisionBackend,
        build_multimodal_messages,
    )

    valid_imgs = [Path(p).resolve() for p in render_paths if Path(p).exists()][:4]
    if not valid_imgs or models_dir is None:
        return {"ok": False, "summary": "Skipped (missing renders or models_dir).", "defects": []}

    entry = get_model_entry("qwen3-vl-8b-gguf-q8")
    if entry is None:
        return {"ok": False, "summary": "Qwen3-VL-8B catalog entry missing.", "defects": []}
    tdir = entry.model_dir(Path(models_dir))
    ckpt = tdir / entry.checkpoint_rel_path
    if not ckpt.exists():
        return {"ok": False, "summary": "Qwen3-VL-8B checkpoint not installed.", "defects": []}

    gm = gpu_manager or GpuResourceManager()
    exe_s = str(llama_server_path) if llama_server_path else r"D:\llama.cpp\llama-server.exe"
    if not Path(exe_s).exists():
        return {"ok": False, "summary": f"llama-server.exe not found at {exe_s}.", "defects": []}

    backend = LlamaCppVisionBackend(server_executable=str(exe_s), context_size=16384)
    labeled = [(f"Render {i + 1}", p) for i, p in enumerate(valid_imgs)]
    try:
        gm.ensure_capacity_for("vision", float(entry.estimated_vram_gb) * 1024.0)
        load_res = backend.load_model(entry, Path(models_dir), context_size=16384, startup_timeout=150.0)
        gm.mark_loaded(
            "vision",
            entry.model_id,
            backend_id=backend.backend_id,
            estimated_vram_mb=float(entry.estimated_vram_gb) * 1024.0,
            measured_vram_mb=float((load_res or {}).get("vram_allocated_mb", 0.0)),
        )
        raw_reply = backend.analyze_images(
            labeled,
            (
                "You are an offline 3D asset QA inspector. Examine the rendered views of a 3D game asset "
                "and list ONLY concrete visual or mechanical defects you clearly see. Respond ONLY with JSON."
            ),
            (
                "Inspect these renders and return ONE JSON object:\n"
                '{"summary": "short factual assessment", "defects": [{"code": "SHORT_CODE", "severity": "warning|error", "message": "what is wrong"}]}'
            ),
            temperature=0.1,
            max_tokens=512,
            max_image_dim=768,
        )
        txt = re.sub(r"<think>.*?</think>", "", str(raw_reply or ""), flags=re.DOTALL | re.IGNORECASE).strip()
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return {
                    "ok": True,
                    "model_id": entry.model_id,
                    "summary": str(parsed.get("summary") or ""),
                    "defects": [d for d in (parsed.get("defects") or []) if isinstance(d, dict)],
                }
        return {"ok": False, "summary": "VLM returned non-JSON output.", "defects": []}
    except Exception as exc:
        logger.warning("Local VLM visual review skipped: %s", exc)
        return {"ok": False, "summary": str(exc), "defects": []}
    finally:
        try:
            backend.unload_model()
        except Exception:
            pass
        try:
            gm.mark_unloaded("vision")
        except Exception:
            pass

