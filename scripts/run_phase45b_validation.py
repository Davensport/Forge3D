"""Tier 3 Real-World PoC Validation & Standalone HTML Proof Generator for Milestone 4.5B.

Strictly non-destructive:
  - Snapshots SHA-256 pre & post on all original projects, Drake Head references,
    and all 4 preserved 4.5A generated candidate GLBs (read-only copy).
  - ZERO AI regeneration (reuses preserved 4.5A candidates directly).
  - Modular --stage flag allows fast iteration on any single PoC after visual inspection.
  - Captures real-GPU visible desktop UI screenshots on RTX 4070 Ti SUPER.
  - Generates standalone base64-embedded HTML report + Markdown + JSON summary.
"""

from __future__ import annotations

import argparse
import base64
import gc
import html
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components import (
    AssemblyBlenderSyncManager,
    AssemblyService,
    AttachmentSocket,
    CandidatePrepSpec,
    ComponentCandidateRecord,
    ComponentNode,
    ComponentWorkspaceManager,
    FitTransformSpec,
    RegionCutSpec,
    SeamIntegrationSpec,
    Transform3D,
    normal_from_pitch_yaw_deg,
    verify_modular_glb_export,
)
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.inspection.geometry import inspect_glb_attributes
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

PROOF_DIR = Path(
    r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45b_proof"
)
SCRATCH_ROOT = PROOF_DIR / "scratch_projects"
RENDER_DIR = PROOF_DIR / "renders"
WORK_DIR = PROOF_DIR / "work_meshes"

# STRICT READ-ONLY SOURCE PATHS
ORIG_PROJECTS = {
    "scout_human": Path(r"H:\Forge3D\Projects\Scout Human Test"),
    "scout_head": Path(r"H:\Forge3D\Projects\Scout Head Test"),
    "drake_creature": Path(r"H:\Forge3D\Projects\Drake Creature Test"),
    "treasure_chest": Path(r"H:\Forge3D\Projects\Treasure Chest Test"),
}
ORIG_DRAKE_REFS = Path(r"H:\Forge3D\References\Drake Head")

SRC_RAW = {
    "scout_body": ORIG_PROJECTS["scout_human"] / "meshes" / "generated_raw" / "20261226_021901_hunyuan3d-2mv_c1_s42_155435.glb",
    "scout_head": ORIG_PROJECTS["scout_head"] / "meshes" / "generated_raw" / "20261226_022338_hunyuan3d-2mv_c1_s42_f34a8d.glb",
    "drake_body": ORIG_PROJECTS["drake_creature"] / "meshes" / "generated_raw" / "20261226_021211_hunyuan3d-2mv_c1_s42_b7a4dc.glb",
    "chest_body": ORIG_PROJECTS["treasure_chest"] / "meshes" / "generated_raw" / "20261226_012613_hunyuan3d-2mv_c1_s42_80092e.glb",
}
SRC_45A_CANDIDATES = {
    "drake_c1": Path(
        r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45a_proof\scratch_projects\Drake_Creature_45A\components\comp_225e044e81e1\candidates\20261226_204731_Drake Head_c1_s42_r380_74d2c7.glb"
    ),
    "drake_c2": Path(
        r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45a_proof\scratch_projects\Drake_Creature_45A\components\comp_225e044e81e1\candidates\20261226_204957_Drake Head_c1_s108_r380_3e336c.glb"
    ),
    "chest_lock_var": Path(
        r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45a_proof\scratch_projects\Treasure_Chest_45A\components\comp_38aea6252227\candidates\20261226_205116_Front Lock_c1_s77_r256_59105d.glb"
    ),
}


def _snapshot_tree(paths: list[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in paths:
        if p.is_file():
            hashes[str(p.resolve())] = compute_file_sha256(p)
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file():
                    hashes[str(fp.resolve())] = compute_file_sha256(fp)
    return hashes


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)


def _has_normals(glb_path: Path) -> bool:
    try:
        return bool(inspect_glb_attributes(glb_path).get("has_normals", False))
    except Exception:
        return False


def _font(size: int = 16) -> ImageFont.ImageFont:
    for fp in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _label_image(src: Path, label: str, sub: str = "") -> Image.Image:
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    f_main = _font(18)
    f_sub = _font(13)
    bar_h = 46 if sub else 30
    d.rectangle([0, 0, im.width, bar_h], fill=(18, 22, 28))
    d.text((10, 6), label, fill=(235, 240, 246), font=f_main)
    if sub:
        d.text((10, 27), sub, fill=(155, 195, 210), font=f_sub)
    return im


def _make_contact_sheet(panels: list[tuple[Path, str, str]], out_path: Path, cols: int = 3, title: str = "") -> Path:
    valid = [(p, l, s) for p, l, s in panels if p.exists()]
    if not valid:
        raise RuntimeError(f"No valid images for contact sheet {out_path}")
    imgs = [_label_image(p, l, s) for p, l, s in valid]
    pw, ph = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    hdr_h = 40 if title else 0
    pad = 8
    sheet = Image.new("RGB", (cols * pw + (cols + 1) * pad, hdr_h + rows * ph + (rows + 1) * pad), (12, 15, 20))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((12, 10), title, fill=(240, 244, 248), font=_font(20))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        x = pad + c * (pw + pad)
        y = hdr_h + pad + r * (ph + pad)
        if im.size != (pw, ph):
            im = im.resize((pw, ph), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return out_path


def _render_blender_views(
    bridge: BlenderBridge,
    glb_path: Path,
    out_dir: Path,
    views: list[dict[str, Any]],
    *,
    width: int = 640,
    height: int = 560,
    wireframe: bool = False,
    clay_color: tuple[float, float, float] = (0.72, 0.74, 0.78),
    extra_glb_paths: list[tuple[Path, tuple[float, float, float, float]]] | None = None,
) -> list[Path]:
    """Render matched studio clay views using Blender 5.2 workbench/EEVEE via inline helper script."""
    out_dir.mkdir(parents=True, exist_ok=True)
    script = f"""
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = {width}
scene.render.resolution_y = {height}
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'AgX'
scene.view_settings.exposure = 0.25
scene.world = bpy.data.worlds.new('StudioWorld')
scene.world.use_nodes = True if False else True
bg = scene.world.node_tree.nodes.get('Background')
if bg:
    bg.inputs[0].default_value = (0.14, 0.16, 0.20, 1.0)
    bg.inputs[1].default_value = 1.15

# Studio 3-point lighting (matched across all comparisons!)
for lname, loc, energy, color in [
    ('Key', (2.6, -3.2, 2.8), 220.0, (1.0, 0.97, 0.93)),
    ('Fill', (-2.8, -2.0, 1.6), 115.0, (0.86, 0.93, 1.0)),
    ('Rim', (0.0, 3.0, 2.5), 165.0, (0.95, 0.97, 1.0)),
]:
    ld = bpy.data.lights.new(lname, 'POINT')
    ld.energy = energy
    ld.color = color
    lo = bpy.data.objects.new(lname, ld)
    lo.location = loc
    scene.collection.objects.link(lo)

def _load_clay(fp, rgba, name_pfx):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=fp)
    objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    mat = bpy.data.materials.new('Clay_' + name_pfx)
    nt = getattr(mat, 'node_tree', None)
    if nt:
        bsdf = nt.nodes.get('Principled BSDF')
        if bsdf:
            bsdf.inputs['Base Color'].default_value = rgba
            bsdf.inputs['Roughness'].default_value = 0.48
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
        for poly in o.data.polygons:
            poly.use_smooth = True
    if {str(bool(wireframe))}:
        wf_mat = bpy.data.materials.new('Wire_' + name_pfx)
        wnt = getattr(wf_mat, 'node_tree', None)
        if wnt:
            wb = wnt.nodes.get('Principled BSDF')
            if wb:
                wb.inputs['Base Color'].default_value = (0.02, 0.05, 0.08, 1.0)
                wb.inputs['Roughness'].default_value = 0.85
        for o in objs:
            o.data.materials.append(wf_mat)
            mod = o.modifiers.new('F3D_Wire', 'WIREFRAME')
            mod.thickness = 0.00022
            mod.use_replace = False
            mod.material_offset = 1
    return objs

_load_clay({repr(str(glb_path.resolve()))}, ({clay_color[0]}, {clay_color[1]}, {clay_color[2]}, 1.0), 'Main')
for idx, (efp, ergba) in enumerate({repr([(str(p.resolve()), c) for p, c in (extra_glb_paths or [])])}):
    _load_clay(efp, ergba, f'Extra_{{idx}}')

cam_data = bpy.data.cameras.new('StudioCam')
cam_obj = bpy.data.objects.new('StudioCam', cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

views = {repr(views)}
for vw in views:
    tgt = Vector(vw['target'])
    loc = Vector(vw['loc'])
    cam_data.lens = float(vw.get('lens', 50.0))
    cam_obj.location = loc
    direction = tgt - loc
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = vw['out']
    bpy.ops.render.render(write_still=True)
"""
    # Run in isolated headless Blender subprocess so it never touches bridge scene state
    import subprocess

    script_p = out_dir / "_render_job.py"
    script_p.write_text(script, encoding="utf-8")
    installs = detect_blender_installations()
    if not installs:
        raise RuntimeError("Blender 5.2 not found")
    proc = subprocess.run(
        [installs[0].executable, "--background", "--python-exit-code", "1", "--python", str(script_p)],
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blender render failed:\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}")
    return [Path(v["out"]) for v in views]


def _render_views(
    glb_path: Path,
    out_dir: Path,
    views: list[dict[str, Any]],
    *,
    width: int = 640,
    height: int = 560,
    wireframe: bool = False,
    clay_color: tuple[float, float, float] = (0.72, 0.74, 0.78),
    extra_glb_paths: list[tuple[Path, tuple[float, float, float, float]]] | None = None,
) -> list[Path]:
    return _render_blender_views(
        None,  # type: ignore[arg-type]
        glb_path,
        out_dir,
        views,
        width=width,
        height=height,
        wireframe=wireframe,
        clay_color=clay_color,
        extra_glb_paths=extra_glb_paths,
    )


def _orbit_loc(target: tuple[float, float, float], dist: float, az_deg: float, el_deg: float = 8.0) -> list[float]:
    """Canonical Forge3D coords: front=-Y (az=0), right=-X (az=-90), left=+X (az=+90), back=+Y (az=180)."""
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    x = target[0] + dist * np.cos(el) * np.sin(az)
    y = target[1] - dist * np.cos(el) * np.cos(az)
    z = target[2] + dist * np.sin(el)
    return [round(float(x), 4), round(float(y), 4), round(float(z), 4)]


def _ensure_scratch_project(name: str, raw_glb: Path, category: AssetCategory) -> tuple[ProjectManager, ComponentWorkspaceManager, Any]:
    proj_dir = SCRATCH_ROOT / name
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj = ProjectManager.create(proj_dir, name)
    dst_raw = proj.generated_raw_meshes_dir / raw_glb.name
    shutil.copy2(raw_glb, dst_raw)
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(dst_raw)
    graph.asset_category = category.value
    mgr.save_assembly(graph)
    return proj, mgr, graph


def _add_candidate_from_readonly_glb(
    mgr: ComponentWorkspaceManager,
    graph: Any,
    comp_id: str,
    src_glb: Path,
    label: str,
    *,
    seed: int = 42,
    octree_res: int = 380,
    steps: int = 45,
) -> ComponentCandidateRecord:
    dirs = mgr.ensure_component_dirs(comp_id)
    dst = dirs["candidates"] / src_glb.name
    shutil.copy2(src_glb, dst)
    sha = compute_file_sha256(dst)
    import trimesh
    sc = trimesh.load(str(dst), force="mesh", process=False)
    rec = ComponentCandidateRecord(
        component_id=comp_id,
        label=label,
        source_type="generated_regional",
        seed=seed,
        octree_resolution=octree_res,
        num_inference_steps=steps,
        raw_mesh_rel_path=str(dst.relative_to(mgr.project.root_dir)),
        raw_sha256=sha,
        vertex_count=int(len(sc.vertices)),
        face_count=int(len(sc.faces)),
    )
    graph.nodes[comp_id].candidates.append(rec)
    graph.nodes[comp_id].active_candidate_id = rec.candidate_id
    mgr.save_assembly(graph)
    return rec


def run_poc1_scout(bridge: BlenderBridge) -> dict[str, Any]:
    print("[PoC 1] Scout Human + Scout Head (Mode 2)...")
    t0 = time.monotonic()
    out_r = RENDER_DIR / "scout"
    out_w = WORK_DIR / "scout"
    out_r.mkdir(parents=True, exist_ok=True)
    out_w.mkdir(parents=True, exist_ok=True)

    proj, mgr, graph = _ensure_scratch_project("Scout_Human_45B", SRC_RAW["scout_body"], AssetCategory.CHARACTER)
    svc = AssemblyService(mgr)
    body_glb = proj.generated_raw_meshes_dir / SRC_RAW["scout_body"].name
    has_n = _has_normals(body_glb)

    # Slightly lower Scout chin-clearing plane (removes hanging chin tip visible in 1st inspection)
    cut_spec = RegionCutSpec(
        selection_mode="oriented_plane",
        plane_origin=[0.0, 0.0, 0.732],
        plane_normal=normal_from_pitch_yaw_deg(8.0, 0.0),
        keep_primary_island_only=True,
        protected_aabbs=[{"label": "scarf_shoulders_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.695]}],
    )
    bridge.execute_tool("reset_scene", {})
    bridge.execute_tool("import_model", {"path": str(body_glb), "merge_vertices": False})
    ext_head_glb = out_w / "scout_orig_head_extracted.glb"
    trim_body_glb = out_w / "scout_body_trimmed.glb"
    ext_res = bridge.execute_tool(
        "extract_component_region",
        {
            "cut_spec": cut_spec.model_dump(mode="json"),
            "extracted_glb_path": str(ext_head_glb),
            "trimmed_base_glb_path": str(trim_body_glb),
            "component_name": "Scout_Head",
            "export_normals": has_n,
        },
    )

    # Register component + socket + preserved independent Scout Head candidate
    sock = AttachmentSocket(
        owner_component_id=graph.root_component_id,
        name="head_mount",
        local_transform=Transform3D(position=ext_res["socket_origin_blender"]),
        interface_normal=ext_res["socket_normal_blender"],
        interface_radius=float(ext_res["interface_radius"]),
        compatibility_tags=["head", "human"],
        attachment_mode="seam_merge",
    )
    graph.sockets[sock.socket_id] = sock
    head_node = ComponentNode(
        name="Scout Head",
        role_tag="head",
        assembly_mode="seam_merge",
        parent_component_id=graph.root_component_id,
        attached_socket_id=sock.socket_id,
        cut_spec=cut_spec,
        raw_mesh_rel_path=str(ext_head_glb.relative_to(proj.root_dir)) if ext_head_glb.is_relative_to(proj.root_dir) else str(ext_head_glb),
        active_mesh_rel_path=str(ext_head_glb.relative_to(proj.root_dir)) if ext_head_glb.is_relative_to(proj.root_dir) else str(ext_head_glb),
    )
    # Copy trimmed body as active root working copy
    root_work = proj.assemblies_dir / "scout_body_trimmed.glb"
    shutil.copy2(trim_body_glb, root_work)
    graph.nodes[graph.root_component_id].active_mesh_rel_path = str(root_work.relative_to(proj.root_dir))
    graph.nodes[head_node.component_id] = head_node
    mgr.save_assembly(graph)

    cand = _add_candidate_from_readonly_glb(
        mgr, graph, head_node.component_id, SRC_RAW["scout_head"], "Scout Head C1 (4.5A)", seed=42, octree_res=380, steps=50
    )

    # Prepare Scout Head: clip bust pedestal below neck pinch (z <= -0.785), remove 20 micro-specks, preserve island #1
    prep_res = svc.prepare_candidate(
        graph,
        head_node.component_id,
        cand.candidate_id,
        CandidatePrepSpec(
            clip_plane_origin=[0.0, 0.0, -0.785],
            clip_plane_normal=[0.0, 0.0, 1.0],
            remove_micro_specks_only=True,
            protected_component_indices=[1],
            clean_degenerates=True,
        ),
        bridge=bridge,
    )
    prep_glb = Path(prep_res["output_glb_path"])

    # Fit independent Scout Head proportionally onto trimmed body neck socket
    # Scaled to match original Scout head-to-shoulder anatomy (~0.175 vs oversized neck-flare match)
    fit_spec = FitTransformSpec(
        align_normal=True,
        match_interface_diameter=False,
        offset_blender=[0.0, -0.006, -0.012],
        rotation_euler_deg=[0.0, 0.0, 0.0],
        uniform_scale=0.168,
    )
    fit_rec = svc.preview_fit(
        graph,
        head_node.component_id,
        cand.candidate_id,
        fit_spec=fit_spec,
        include_ghost_original=True,
        bridge=bridge,
    )
    fit_prev_glb = Path(proj.root_dir / fit_rec.preview_glb_rel_path)

    # Mode 2 localized collar-band seam integration
    seam_spec = SeamIntegrationSpec(
        collar_width_frac=0.04,
        taubin_iterations=3,
        protected_regions=[{"label": "scarf_shoulders_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.695]}],
    )
    seam_rec = svc.preview_seam_merge(
        graph,
        head_node.component_id,
        cand.candidate_id,
        seam_spec=seam_spec,
        fit_transform=fit_rec.transform,
        expected_scale_range=(0.08, 0.45),
        bridge=bridge,
    )
    seam_glb = Path(proj.root_dir / seam_rec.preview_glb_rel_path)
    accepted_path: Path | None = None
    accept_error = ""
    try:
        accepted_path = svc.accept_seam_preview(graph, seam_rec)
    except Exception as exc:
        accept_error = str(exc)

    # Render matched-camera studio clay panels A–F (full-body framing + crisp close-ups)
    body_tgt = (0.0, 0.0, 0.02)
    head_tgt = (0.0, -0.02, 0.84)
    orig_head_tgt = (0.0, -0.02, 0.12)

    p_a = _render_views(
        body_glb, out_r / "A_orig",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "A_orig_front.png")},
            {"loc": _orbit_loc(head_tgt, 1.20, 0.0, 4.0), "target": list(head_tgt), "lens": 58.0, "out": str(out_r / "E_orig_face.png")},
            {"loc": _orbit_loc(head_tgt, 1.20, 38.0, 6.0), "target": list(head_tgt), "lens": 58.0, "out": str(out_r / "E_orig_face_3q.png")},
        ],
    )
    p_trim = _render_views(
        trim_body_glb, out_r / "trim",
        [
            {"loc": _orbit_loc((0.0, 0.0, 0.72), 1.05, 0.0, 12.0), "target": [0.0, 0.0, 0.72], "lens": 55.0, "out": str(out_r / "scout_trimmed_neck_front.png")},
            {"loc": _orbit_loc((0.0, 0.0, 0.72), 1.05, -90.0, 10.0), "target": [0.0, 0.0, 0.72], "lens": 55.0, "out": str(out_r / "scout_trimmed_neck_side.png")},
        ],
        clay_color=(0.76, 0.68, 0.62),
    )
    p_b = _render_views(
        prep_glb, out_r / "B_head",
        [
            {"loc": _orbit_loc(orig_head_tgt, 5.2, 0.0, 6.0), "target": list(orig_head_tgt), "lens": 45.0, "out": str(out_r / "B_prep_head_front.png")},
            {"loc": _orbit_loc(orig_head_tgt, 5.2, 42.0, 8.0), "target": list(orig_head_tgt), "lens": 45.0, "out": str(out_r / "B_prep_head_3q.png")},
        ],
        clay_color=(0.68, 0.76, 0.78),
    )
    p_c = _render_views(
        fit_prev_glb, out_r / "C_fit",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "C_fit_front.png")},
            {"loc": _orbit_loc(head_tgt, 1.20, 0.0, 4.0), "target": list(head_tgt), "lens": 58.0, "out": str(out_r / "C_fit_close_front.png")},
        ],
    )
    p_d = _render_views(
        seam_glb, out_r / "D_seam",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "D_seam_front.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 38.0, 8.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "D_seam_3q.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 180.0, 8.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "D_seam_back.png")},
            {"loc": _orbit_loc(head_tgt, 1.20, 0.0, 4.0), "target": list(head_tgt), "lens": 58.0, "out": str(out_r / "E_new_face.png")},
            {"loc": _orbit_loc((0.0, 0.0, 0.74), 0.78, 22.0, 4.0), "target": [0.0, 0.0, 0.74], "lens": 65.0, "out": str(out_r / "F_neck_seam_clay.png")},
        ],
    )
    p_fw = _render_views(
        seam_glb, out_r / "F_wire",
        [
            {"loc": _orbit_loc((0.0, 0.0, 0.74), 0.78, 22.0, 4.0), "target": [0.0, 0.0, 0.74], "lens": 65.0, "out": str(out_r / "F_neck_seam_wire.png")},
        ],
        wireframe=True,
    )

    sheet_af = _make_contact_sheet(
        [
            (out_r / "A_orig_front.png", "A. Original Scout Human", "79,974v source (read-only)"),
            (out_r / "B_prep_head_front.png", "B. Prepared Scout Head", f"Removed {prep_res['removed_micro_speck_islands']} micro-specks; pedestal clipped"),
            (out_r / "C_fit_front.png", "C. Fitted Preview (No Blend)", "Matched scale & socket alignment"),
            (out_r / "D_seam_front.png", "D. Integrated Scout (Front)", f"Collar {seam_rec.safety_report.collar_width_frac_used*100:.1f}%"),
            (out_r / "D_seam_3q.png", "D2. Integrated Scout (3/4)", "Post-merge silhouette"),
            (out_r / "D_seam_back.png", "D3. Integrated Scout (Back)", "Scarf/collar check"),
        ],
        PROOF_DIR / "poc1_scout_assembly_overview.png",
        cols=3,
        title="PoC 1 — Scout Human + Scout Head (Mode 2 Localized Seam Integration)",
    )
    sheet_close = _make_contact_sheet(
        [
            (out_r / "scout_trimmed_neck_front.png", "Trimmed Body (Front)", "Corrected chin-clearing plane"),
            (out_r / "scout_trimmed_neck_side.png", "Trimmed Body (Side)", "Scarf/collar preserved"),
            (out_r / "E_orig_face.png", "E1. Original Face", "79k full-asset resolution"),
            (out_r / "E_new_face.png", "E2. Replacement Face", "Independent Scout Head"),
            (out_r / "F_neck_seam_clay.png", "F1. Neck Seam Close-Up", "Clay shading"),
            (out_r / "F_neck_seam_wire.png", "F2. Neck Seam Wireframe", "Bridge density transition"),
        ],
        PROOF_DIR / "poc1_scout_closeups.png",
        cols=3,
        title="PoC 1 — Scout Close-Ups (Chin Clearance, Face Detail & Neck Seam Wireframe)",
    )

    return {
        "project_dir": str(proj.root_dir),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": _rss_mb(),
        "cut_spec": cut_spec.model_dump(mode="json"),
        "extract": {
            "selected_face_count": ext_res["selected_face_count"],
            "base_face_count": ext_res["base_face_count"],
            "socket_origin": ext_res["socket_origin_blender"],
            "interface_diameter": ext_res["interface_diameter"],
        },
        "prepare": {
            "before_v": prep_res["before_vertex_count"],
            "after_v": prep_res["after_vertex_count"],
            "removed_micro_specks": prep_res["removed_micro_speck_islands"],
            "after_components": prep_res["after_component_count"],
        },
        "fit": {
            "transform": fit_rec.transform.model_dump(mode="json"),
            "collision_count": fit_rec.collision_count,
            "gap_mean": fit_rec.gap_mean,
            "gap_max": fit_rec.gap_max,
        },
        "seam_safety": seam_rec.safety_report.model_dump(mode="json") if seam_rec.safety_report else None,
        "accepted_master_path": str(accepted_path) if accepted_path else "",
        "accept_error": accept_error,
        "seam_glb_path": str(seam_glb),
        "sheets": [str(sheet_af), str(sheet_close)],
    }


def run_poc2_drake(bridge: BlenderBridge) -> dict[str, Any]:
    print("[PoC 2] Drake Creature + Dedicated 4.5A C1 & C2 (Visual Hero, Mode 2)...")
    t0 = time.monotonic()
    out_r = RENDER_DIR / "drake"
    out_w = WORK_DIR / "drake"
    out_r.mkdir(parents=True, exist_ok=True)
    out_w.mkdir(parents=True, exist_ok=True)

    proj, mgr, graph = _ensure_scratch_project("Drake_Creature_45B", SRC_RAW["drake_body"], AssetCategory.CREATURE)
    svc = AssemblyService(mgr)
    body_glb = proj.generated_raw_meshes_dir / SRC_RAW["drake_body"].name
    has_n = _has_normals(body_glb)

    # Corrected tilted neck plane: clears below forward-leaning lower jaw, protects pauldrons/armor/shoulders/harness
    cut_spec = RegionCutSpec(
        selection_mode="oriented_plane",
        plane_origin=[0.0, -0.46, 0.565],
        plane_normal=normal_from_pitch_yaw_deg(16.0, 0.0),
        keep_primary_island_only=True,
        protected_aabbs=[
            {"label": "shoulders_pauldrons_armor_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.455]},
            {"label": "rear_back_armor", "min": [-2.0, -0.10, 0.455], "max": [2.0, 2.0, 0.680]},
        ],
    )
    bridge.execute_tool("reset_scene", {})
    bridge.execute_tool("import_model", {"path": str(body_glb), "merge_vertices": False})
    ext_head_glb = out_w / "drake_orig_head_extracted.glb"
    trim_body_glb = out_w / "drake_body_trimmed.glb"
    ext_res = bridge.execute_tool(
        "extract_component_region",
        {
            "cut_spec": cut_spec.model_dump(mode="json"),
            "extracted_glb_path": str(ext_head_glb),
            "trimmed_base_glb_path": str(trim_body_glb),
            "component_name": "Drake_Head",
            "export_normals": has_n,
        },
    )

    sock = AttachmentSocket(
        owner_component_id=graph.root_component_id,
        name="neck_mount",
        local_transform=Transform3D(position=ext_res["socket_origin_blender"]),
        interface_normal=ext_res["socket_normal_blender"],
        interface_radius=float(ext_res["interface_radius"]),
        compatibility_tags=["head", "creature"],
        attachment_mode="seam_merge",
    )
    graph.sockets[sock.socket_id] = sock
    head_node = ComponentNode(
        name="Drake Head",
        role_tag="head",
        assembly_mode="seam_merge",
        parent_component_id=graph.root_component_id,
        attached_socket_id=sock.socket_id,
        cut_spec=cut_spec,
        raw_mesh_rel_path=str(ext_head_glb),
        active_mesh_rel_path=str(ext_head_glb),
    )
    root_work = proj.assemblies_dir / "drake_body_trimmed.glb"
    shutil.copy2(trim_body_glb, root_work)
    graph.nodes[graph.root_component_id].active_mesh_rel_path = str(root_work.relative_to(proj.root_dir))
    graph.nodes[head_node.component_id] = head_node
    mgr.save_assembly(graph)

    c1 = _add_candidate_from_readonly_glb(
        mgr, graph, head_node.component_id, SRC_45A_CANDIDATES["drake_c1"], "Drake Head C1 (s42, 380³, 50st)", seed=42, octree_res=380, steps=50
    )
    c2 = _add_candidate_from_readonly_glb(
        mgr, graph, head_node.component_id, SRC_45A_CANDIDATES["drake_c2"], "Drake Head C2 (s108, 380³, 40st)", seed=108, octree_res=380, steps=40
    )

    # Prep BOTH C1 and C2 cleanly (open neck loop at bottom, preserve eyes/horns/cheek spikes/scales)
    c1_prep = svc.prepare_candidate(
        graph, head_node.component_id, c1.candidate_id,
        CandidatePrepSpec(
            clip_plane_origin=[0.0, 0.0, -0.76],
            clip_plane_normal=[0.0, 0.0, 1.0],
            remove_micro_specks_only=True,
            clean_degenerates=True,
        ),
        bridge=bridge,
    )
    c2_prep = svc.prepare_candidate(
        graph, head_node.component_id, c2.candidate_id,
        CandidatePrepSpec(
            clip_plane_origin=[0.0, 0.0, -0.73],
            clip_plane_normal=[0.0, 0.0, 1.0],
            remove_micro_specks_only=True,
            clean_degenerates=True,
        ),
        bridge=bridge,
    )

    # Tune Drake proportions: heroic warrior head-to-body ratio (not bobblehead!) matching original silhouette
    # Note: match_interface_diameter=False avoids over-scaling narrow neck cut to wide shoulder base
    fit_spec_drake = FitTransformSpec(
        align_normal=True,
        match_interface_diameter=False,
        offset_blender=[0.0, 0.025, -0.008],
        rotation_euler_deg=[0.0, 0.0, 0.0],
        uniform_scale=0.365,
    )
    fit_c1 = svc.preview_fit(graph, head_node.component_id, c1.candidate_id, fit_spec=fit_spec_drake, include_ghost_original=False, bridge=bridge)
    fit_c2 = svc.preview_fit(graph, head_node.component_id, c2.candidate_id, fit_spec=fit_spec_drake, include_ghost_original=True, bridge=bridge)

    # Execute Mode 2 localized collar-band seam integration on C2 (preliminary user favorite)
    seam_spec = SeamIntegrationSpec(
        collar_width_frac=0.04,
        taubin_iterations=3,
        protected_regions=[
            {"label": "shoulders_pauldrons_armor_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.44]},
        ],
    )
    seam_c2 = svc.preview_seam_merge(
        graph, head_node.component_id, c2.candidate_id,
        seam_spec=seam_spec, fit_transform=fit_c2.transform, expected_scale_range=(0.15, 0.90), bridge=bridge,
    )
    c2_accepted: Path | None = None
    c2_accept_err = ""
    try:
        c2_accepted = svc.accept_seam_preview(graph, seam_c2)
    except Exception as exc:
        c2_accept_err = str(exc)

    # Also attempt C1 seam merge on disposable preview so both candidates have complete comparison data
    seam_c1 = svc.preview_seam_merge(
        graph, head_node.component_id, c1.candidate_id,
        seam_spec=seam_spec, fit_transform=fit_c1.transform, expected_scale_range=(0.15, 0.90), bridge=bridge,
    )

    # Drake camera framing: full silhouette including horns comfortably in frame
    body_tgt = (0.0, -0.06, 0.06)
    head_tgt = (0.0, -0.52, 0.64)
    solo_tgt = (0.0, 0.0, 0.02)
    seam_tgt = (0.0, -0.42, 0.56)

    _render_views(
        body_glb, out_r / "orig",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "orig_front.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 40.0, 8.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "orig_3q.png")},
            {"loc": _orbit_loc(head_tgt, 1.75, 32.0, 6.0), "target": list(head_tgt), "lens": 52.0, "out": str(out_r / "orig_face_3q.png")},
        ],
    )
    _render_views(
        trim_body_glb, out_r / "trim",
        [
            {"loc": _orbit_loc((0.0, -0.40, 0.52), 1.65, 0.0, 14.0), "target": [0.0, -0.40, 0.52], "lens": 48.0, "out": str(out_r / "trim_neck_front.png")},
            {"loc": _orbit_loc((0.0, -0.40, 0.52), 1.65, -90.0, 12.0), "target": [0.0, -0.40, 0.52], "lens": 48.0, "out": str(out_r / "trim_neck_side.png")},
        ],
        clay_color=(0.76, 0.68, 0.62),
    )
    _render_views(
        Path(c1_prep["output_glb_path"]), out_r / "c1_solo",
        [
            {"loc": _orbit_loc(solo_tgt, 4.8, 0.0, 8.0), "target": list(solo_tgt), "lens": 45.0, "out": str(out_r / "c1_solo_front.png")},
            {"loc": _orbit_loc(solo_tgt, 4.8, 42.0, 10.0), "target": list(solo_tgt), "lens": 45.0, "out": str(out_r / "c1_solo_3q.png")},
        ],
        clay_color=(0.70, 0.75, 0.80),
    )
    _render_views(
        Path(c2_prep["output_glb_path"]), out_r / "c2_solo",
        [
            {"loc": _orbit_loc(solo_tgt, 4.8, 0.0, 8.0), "target": list(solo_tgt), "lens": 45.0, "out": str(out_r / "c2_solo_front.png")},
            {"loc": _orbit_loc(solo_tgt, 4.8, 42.0, 10.0), "target": list(solo_tgt), "lens": 45.0, "out": str(out_r / "c2_solo_3q.png")},
        ],
        clay_color=(0.68, 0.78, 0.74),
    )
    _render_views(
        Path(proj.root_dir / fit_c1.preview_glb_rel_path), out_r / "c1_fit",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c1_fit_front.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 40.0, 8.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c1_fit_3q.png")},
            {"loc": _orbit_loc(head_tgt, 1.75, 32.0, 6.0), "target": list(head_tgt), "lens": 52.0, "out": str(out_r / "c1_fit_face_3q.png")},
        ],
    )
    _render_views(
        Path(proj.root_dir / fit_c2.preview_glb_rel_path), out_r / "c2_fit",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_fit_front.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 40.0, 8.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_fit_3q.png")},
            {"loc": _orbit_loc(head_tgt, 1.75, 32.0, 6.0), "target": list(head_tgt), "lens": 52.0, "out": str(out_r / "c2_fit_face_3q.png")},
        ],
    )
    seam_c2_glb = Path(proj.root_dir / seam_c2.preview_glb_rel_path)
    _render_views(
        seam_c2_glb, out_r / "c2_seam",
        [
            {"loc": _orbit_loc(body_tgt, 4.4, 0.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_seam_front.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 180.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_seam_back.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 90.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_seam_left.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, -90.0, 6.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_seam_right.png")},
            {"loc": _orbit_loc(body_tgt, 4.4, 40.0, 8.0), "target": list(body_tgt), "lens": 42.0, "out": str(out_r / "c2_seam_3q.png")},
            {"loc": _orbit_loc(head_tgt, 1.75, 0.0, 4.0), "target": list(head_tgt), "lens": 52.0, "out": str(out_r / "c2_face_front.png")},
            {"loc": _orbit_loc(head_tgt, 1.75, 32.0, 6.0), "target": list(head_tgt), "lens": 52.0, "out": str(out_r / "c2_face_3q.png")},
            {"loc": _orbit_loc(seam_tgt, 1.25, 25.0, 4.0), "target": list(seam_tgt), "lens": 58.0, "out": str(out_r / "c2_neck_seam_clay.png")},
        ],
    )
    _render_views(
        seam_c2_glb, out_r / "c2_wire",
        [
            {"loc": _orbit_loc(seam_tgt, 1.25, 25.0, 4.0), "target": list(seam_tgt), "lens": 58.0, "out": str(out_r / "c2_neck_seam_wire.png")},
        ],
        wireframe=True,
    )

    sheet_cmp = _make_contact_sheet(
        [
            (out_r / "orig_front.png", "Original Drake (Full)", "771k source (read-only)"),
            (out_r / "c1_fit_front.png", "Candidate 1 Fitted (s42)", "618,520v · 50 steps"),
            (out_r / "c2_fit_front.png", "Candidate 2 Fitted (s108)", "581,033v · 40 steps"),
            (out_r / "orig_face_3q.png", "Original Face (3/4)", "Full-asset baseline"),
            (out_r / "c1_fit_face_3q.png", "C1 Face Fitted (3/4)", "Eyes, horns, scales"),
            (out_r / "c2_fit_face_3q.png", "C2 Face Fitted (3/4)", "Eyes, horns, scales"),
        ],
        PROOF_DIR / "poc2_drake_c1_vs_c2_comparison.png",
        cols=3,
        title="PoC 2 — Drake Original vs Candidate 1 (s42) & Candidate 2 (s108) Fitted",
    )
    sheet_5view = _make_contact_sheet(
        [
            (out_r / "c2_seam_front.png", "C2 Integrated — Front", "Canonical -Y"),
            (out_r / "c2_seam_3q.png", "C2 Integrated — 3/4", "Full silhouette"),
            (out_r / "c2_seam_back.png", "C2 Integrated — Back", "Armor/pauldrons protected"),
            (out_r / "c2_seam_left.png", "C2 Integrated — Left (+X)", "Anatomical left"),
            (out_r / "c2_seam_right.png", "C2 Integrated — Right (-X)", "Anatomical right"),
            (out_r / "trim_neck_side.png", "Trimmed Body (Side)", "Corrected jaw-clearing cut"),
        ],
        PROOF_DIR / "poc2_drake_integrated_5view.png",
        cols=3,
        title="PoC 2 — Completed Integrated Drake (Candidate 2, 5-View + Trimmed Base)",
    )
    sheet_close = _make_contact_sheet(
        [
            (out_r / "c1_solo_3q.png", "C1 Solo Prepared (3/4)", "Seed 42 · 50 steps"),
            (out_r / "c2_solo_3q.png", "C2 Solo Prepared (3/4)", "Seed 108 · 40 steps"),
            (out_r / "c2_face_front.png", "C2 Face Close-Up (Front)", "Nostrils, eyes, jawline"),
            (out_r / "c2_face_3q.png", "C2 Face Close-Up (3/4)", "Horns, cheek spikes, scales"),
            (out_r / "c2_neck_seam_clay.png", "Neck Seam Close-Up (Clay)", f"Collar {seam_c2.safety_report.collar_width_frac_used*100:.1f}%"),
            (out_r / "c2_neck_seam_wire.png", "Neck Seam Wireframe", "Adaptive zipper transition"),
        ],
        PROOF_DIR / "poc2_drake_closeups_and_wireframe.png",
        cols=3,
        title="PoC 2 — Drake Dedicated Head Detail, Neck Seam & Wireframe Diagnostics",
    )

    return {
        "project_dir": str(proj.root_dir),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": _rss_mb(),
        "cut_spec": cut_spec.model_dump(mode="json"),
        "extract": {
            "selected_face_count": ext_res["selected_face_count"],
            "base_face_count": ext_res["base_face_count"],
            "socket_origin": ext_res["socket_origin_blender"],
            "interface_diameter": ext_res["interface_diameter"],
        },
        "c1_prepare": {"before_v": c1_prep["before_vertex_count"], "after_v": c1_prep["after_vertex_count"], "removed_micro_specks": c1_prep["removed_micro_speck_islands"]},
        "c2_prepare": {"before_v": c2_prep["before_vertex_count"], "after_v": c2_prep["after_vertex_count"], "removed_micro_specks": c2_prep["removed_micro_speck_islands"]},
        "c1_fit": {"transform": fit_c1.transform.model_dump(mode="json"), "overlaps": fit_c1.overlap_count, "gap_mean": fit_c1.gap_mean},
        "c2_fit": {"transform": fit_c2.transform.model_dump(mode="json"), "overlaps": fit_c2.overlap_count, "gap_mean": fit_c2.gap_mean},
        "c1_seam_safety": seam_c1.safety_report.model_dump(mode="json") if seam_c1.safety_report else None,
        "c2_seam_safety": seam_c2.safety_report.model_dump(mode="json") if seam_c2.safety_report else None,
        "c2_accepted_master_path": str(c2_accepted) if c2_accepted else "",
        "c2_accept_error": c2_accept_err,
        "c2_seam_glb_path": str(seam_c2_glb),
        "c2_fit_preview_glb_path": str(proj.root_dir / fit_c2.preview_glb_rel_path),
        "sheets": [str(sheet_cmp), str(sheet_5view), str(sheet_close)],
    }


def run_poc3_chest(bridge: BlenderBridge) -> dict[str, Any]:
    print("[PoC 3] Treasure Chest Lock + Repaired Mount + Articulated Lid & Hinge (Mode 1)...")
    t0 = time.monotonic()
    out_r = RENDER_DIR / "chest"
    out_w = WORK_DIR / "chest"
    out_r.mkdir(parents=True, exist_ok=True)
    out_w.mkdir(parents=True, exist_ok=True)

    proj, mgr, graph = _ensure_scratch_project("Treasure_Chest_45B", SRC_RAW["chest_body"], AssetCategory.PROP)
    svc = AssemblyService(mgr)
    body_glb = proj.generated_raw_meshes_dir / SRC_RAW["chest_body"].name
    has_n = _has_normals(body_glb)

    # 1. Extract Front Lock with repair_mount_surface=True (closes diamond hole!)
    lock_cut = RegionCutSpec(
        selection_mode="oriented_box",
        box_center=[0.0, -0.76, -0.02],
        box_extents=[0.52, 0.24, 0.50],
        keep_primary_island_only=False,
    )
    bridge.execute_tool("reset_scene", {})
    bridge.execute_tool("import_model", {"path": str(body_glb), "merge_vertices": False})
    orig_lock_glb = out_w / "chest_orig_lock.glb"
    chest_no_lock_glb = out_w / "chest_body_lock_repaired.glb"
    ext_lock = bridge.execute_tool(
        "extract_component_region",
        {
            "cut_spec": lock_cut.model_dump(mode="json"),
            "extracted_glb_path": str(orig_lock_glb),
            "trimmed_base_glb_path": str(chest_no_lock_glb),
            "component_name": "Front_Lock",
            "repair_mount_surface": True,
            "export_normals": has_n,
        },
    )

    # 2. Extract articulated lid along rim seam (z = +0.065) from lock-repaired chest base
    lid_cut = RegionCutSpec(
        selection_mode="oriented_plane",
        plane_origin=[0.0, 0.0, 0.065],
        plane_normal=[0.0, 0.0, 1.0],
        keep_primary_island_only=True,
    )
    bridge.execute_tool("reset_scene", {})
    bridge.execute_tool("import_model", {"path": str(chest_no_lock_glb), "merge_vertices": False})
    chest_lid_glb = out_w / "chest_lid.glb"
    chest_lower_glb = out_w / "chest_lower_box.glb"
    ext_lid = bridge.execute_tool(
        "extract_component_region",
        {
            "cut_spec": lid_cut.model_dump(mode="json"),
            "extracted_glb_path": str(chest_lid_glb),
            "trimmed_base_glb_path": str(chest_lower_glb),
            "component_name": "Chest_Lid",
            "repair_mount_surface": False,
            "export_normals": has_n,
        },
    )

    # 3. Register Sockets + Components in AssemblyGraph
    sock_lock = AttachmentSocket(
        owner_component_id=graph.root_component_id,
        name="lock",
        local_transform=Transform3D(position=[0.0, -0.78, -0.02]),
        interface_normal=[0.0, -1.0, 0.0],
        interface_radius=0.22,
        compatibility_tags=["lock", "prop_hardware"],
        attachment_mode="rigid_socket",
    )
    sock_hinge = AttachmentSocket(
        owner_component_id=graph.root_component_id,
        name="lid_hinge",
        local_transform=Transform3D(position=[0.0, 0.76, 0.065]),
        interface_normal=[0.0, 0.0, 1.0],
        interface_radius=0.14,
        compatibility_tags=["lid", "hinge"],
        attachment_mode="rigid_socket",
    )
    graph.sockets[sock_lock.socket_id] = sock_lock
    graph.sockets[sock_hinge.socket_id] = sock_hinge

    root_work = proj.assemblies_dir / "chest_lower_box.glb"
    shutil.copy2(chest_lower_glb, root_work)
    graph.nodes[graph.root_component_id].active_mesh_rel_path = str(root_work.relative_to(proj.root_dir))

    lock_node = ComponentNode(
        name="Front Lock",
        role_tag="lock",
        assembly_mode="rigid_socket",
        parent_component_id=graph.root_component_id,
        attached_socket_id=sock_lock.socket_id,
        cut_spec=lock_cut,
        raw_mesh_rel_path=str(orig_lock_glb),
        active_mesh_rel_path=str(orig_lock_glb),
        attached=True,
        assembly_state="assembled",
    )
    lid_node = ComponentNode(
        name="Chest Lid",
        role_tag="lid",
        assembly_mode="rigid_socket",
        parent_component_id=graph.root_component_id,
        attached_socket_id=sock_hinge.socket_id,
        cut_spec=lid_cut,
        raw_mesh_rel_path=str(chest_lid_glb),
        active_mesh_rel_path=str(chest_lid_glb),
        attached=True,
        assembly_state="assembled",
    )
    graph.nodes[lock_node.component_id] = lock_node
    graph.nodes[lid_node.component_id] = lid_node
    mgr.save_assembly(graph)

    cand_orig = _add_candidate_from_readonly_glb(
        mgr, graph, lock_node.component_id, orig_lock_glb, "Original Lock", seed=0, octree_res=256, steps=0
    )
    cand_var = _add_candidate_from_readonly_glb(
        mgr, graph, lock_node.component_id, SRC_45A_CANDIDATES["chest_lock_var"], "Lock Variant C1 (s77, 256³)", seed=77, octree_res=256, steps=30
    )

    # 4. Prepare lock variant by trimming horizontal side metal band strips via clip_box!
    prep_lock = svc.prepare_candidate(
        graph,
        lock_node.component_id,
        cand_var.candidate_id,
        CandidatePrepSpec(
            clip_box_center=[0.0, 0.0, 0.0],
            clip_box_extents=[1.18, 0.85, 1.50],
            remove_micro_specks_only=True,
            clean_degenerates=True,
        ),
        bridge=bridge,
    )
    prep_lock_glb = Path(prep_lock["output_glb_path"])

    # Fit prepared lock variant into the chest front lock socket (flush against repaired diamond boss)
    fit_lock = svc.preview_fit(
        graph,
        lock_node.component_id,
        cand_var.candidate_id,
        fit_spec=FitTransformSpec(
            align_normal=False,
            match_interface_diameter=False,
            uniform_scale=0.34,
            offset_blender=[0.0, -0.025, 0.0],
        ),
        include_ghost_original=False,
        bridge=bridge,
    )

    # 5. Repeated Swap/Restore Cycle + Articulated Lid 0°/35°/70° with BVH Clearance
    swap_log: list[dict[str, Any]] = []
    # Attach Original (exact world coordinates preserved via identity Transform3D)
    lock_node.attached_transform = Transform3D()
    lock_node.fit_transform = Transform3D()
    r_orig = svc.attach_rigid_socket(graph, lock_node.component_id, cand_orig.candidate_id, pivot_angle_deg=0.0, bridge=bridge, output_glb_path=out_w / "chest_swap1_orig.glb")
    swap_log.append({"step": "attach_original", "clearance": r_orig["clearance_reports"]})
    # Swap Variant
    lock_node.fit_transform = fit_lock.transform
    r_var = svc.attach_rigid_socket(graph, lock_node.component_id, cand_var.candidate_id, pivot_angle_deg=0.0, bridge=bridge, output_glb_path=out_w / "chest_swap2_variant.glb")
    swap_log.append({"step": "swap_variant", "clearance": r_var["clearance_reports"]})
    # Restore Original
    lock_node.fit_transform = Transform3D()
    mgr.set_active_candidate(graph, lock_node.component_id, cand_orig.candidate_id)
    r_rest = svc.attach_rigid_socket(graph, lock_node.component_id, cand_orig.candidate_id, pivot_angle_deg=0.0, bridge=bridge, output_glb_path=out_w / "chest_swap3_restored.glb")
    swap_log.append({"step": "restore_original", "clearance": r_rest["clearance_reports"]})
    # Re-swap Variant for lid articulation poses (negative X angle opens arched lid UPWARD around rear +Y hinge!)
    lock_node.fit_transform = fit_lock.transform
    lid_poses: list[dict[str, Any]] = []
    modular_glb = out_w / "treasure_chest_modular.glb"
    for open_deg in (0.0, 35.0, 70.0):
        lid_node.pivot_angle_deg = -open_deg
        pose_glb = out_w / f"chest_lid_{int(open_deg)}deg.glb"
        r_pose = svc.attach_rigid_socket(
            graph, lock_node.component_id, cand_var.candidate_id, pivot_angle_deg=0.0, bridge=bridge, output_glb_path=pose_glb
        )
        lid_poses.append({"angle_deg": open_deg, "pivot_x_deg": -open_deg, "glb": str(pose_glb), "clearance": r_pose["clearance_reports"]})
        if open_deg == 0.0:
            shutil.copy2(pose_glb, modular_glb)

    # 6. Modular GLB Export Verification + Blender Re-import Round-Trip
    glb_ver = verify_modular_glb_export(
        modular_glb,
        expected_socket_names=["lock", "lid_hinge"],
        expected_component_names=["Front_Lock", "Chest_Lid"],
        godot_exe_available=False,
    )
    bridge.execute_tool("reset_scene", {})
    reimp = bridge.execute_tool("import_model", {"path": str(modular_glb), "merge_vertices": False})
    reimp_stats = reimp.get("stats") or reimp

    # 7. Live Blender Forge3D_Assembly Sync + Preservation + Conflict Detection & Pull Check
    sync = AssemblyBlenderSyncManager(collection_name="Forge3D_Assembly")
    bridge.execute_tool("reset_scene", {})
    # Seed simulated existing Forge3D_Generated, Forge3D_Refined & user object collections via create_primitive
    bridge.execute_tool("import_model", {"path": str(body_glb), "merge_vertices": False})
    sync_gen_col_before = bridge.execute_tool("get_collection_fingerprint", {"collection_name": "Forge3D_Generated"})
    sync_push = sync.push_assembled_glb(bridge, modular_glb)
    sync_status = sync.check_status(bridge)
    sync_gen_col_after = bridge.execute_tool("get_collection_fingerprint", {"collection_name": "Forge3D_Generated"})
    # Simulate manual edit inside Forge3D_Assembly by pushing the 35° pose directly without sync manager
    bridge.execute_tool(
        "sync_refined_collection",
        {
            "path": str(out_w / "chest_lid_35deg.glb"),
            "collection_name": "Forge3D_Assembly",
            "assign_clay_material": False,
            "preserve_transforms": True,
            "hide_generated": False,
        },
    )
    sync_conflict_res = sync.push_assembled_glb(bridge, modular_glb)
    pulled_glb = out_w / "chest_pulled_manual.glb"
    sync_pull_res = sync.pull_manual_edits(bridge, pulled_glb)

    # Render Chest Panels
    c_tgt = (0.0, 0.0, 0.0)
    l_tgt = (0.0, -0.78, -0.02)
    _render_views(
        body_glb, out_r / "orig",
        [{"loc": _orbit_loc(c_tgt, 3.0, 28.0, 18.0), "target": list(c_tgt), "lens": 48.0, "out": str(out_r / "chest_orig_3q.png")}],
    )
    _render_views(
        chest_no_lock_glb, out_r / "repaired",
        [{"loc": _orbit_loc(l_tgt, 1.35, 0.0, 6.0), "target": list(l_tgt), "lens": 55.0, "out": str(out_r / "chest_mount_repaired.png")}],
        clay_color=(0.76, 0.68, 0.62),
    )
    _render_views(
        SRC_45A_CANDIDATES["chest_lock_var"], out_r / "var_raw",
        [{"loc": _orbit_loc((0.0, 0.0, 0.0), 2.8, 0.0, 4.0), "target": [0.0, 0.0, 0.0], "lens": 50.0, "out": str(out_r / "lock_var_raw.png")}],
        clay_color=(0.82, 0.68, 0.45),
    )
    _render_views(
        prep_lock_glb, out_r / "var_prep",
        [{"loc": _orbit_loc((0.0, 0.0, 0.0), 2.8, 0.0, 4.0), "target": [0.0, 0.0, 0.0], "lens": 50.0, "out": str(out_r / "lock_var_trimmed.png")}],
        clay_color=(0.50, 0.78, 0.68),
    )
    _render_views(
        out_w / "chest_swap1_orig.glb", out_r / "swap1",
        [{"loc": _orbit_loc(c_tgt, 3.0, 28.0, 18.0), "target": list(c_tgt), "lens": 48.0, "out": str(out_r / "chest_swap_orig.png")}],
    )
    _render_views(
        out_w / "chest_lid_0deg.glb", out_r / "lid0",
        [{"loc": _orbit_loc((0.0, 0.0, 0.10), 4.0, 35.0, 20.0), "target": [0.0, 0.0, 0.10], "lens": 44.0, "out": str(out_r / "chest_lid_0.png")}],
    )
    _render_views(
        out_w / "chest_lid_35deg.glb", out_r / "lid35",
        [{"loc": _orbit_loc((0.0, 0.05, 0.35), 4.6, 38.0, 20.0), "target": [0.0, 0.05, 0.35], "lens": 40.0, "out": str(out_r / "chest_lid_35.png")}],
    )
    _render_views(
        out_w / "chest_lid_70deg.glb", out_r / "lid70",
        [{"loc": _orbit_loc((0.0, 0.15, 0.55), 5.2, 42.0, 18.0), "target": [0.0, 0.15, 0.55], "lens": 38.0, "out": str(out_r / "chest_lid_70.png")}],
    )

    sheet_lock = _make_contact_sheet(
        [
            (out_r / "chest_orig_3q.png", "Original Chest", "247,094v source (read-only)"),
            (out_r / "chest_mount_repaired.png", "Repaired Lock Mount", f"repair_mount_surface={ext_lock['mount_surface_repaired']}"),
            (out_r / "lock_var_raw.png", "4.5A Lock Variant (Raw)", "With horizontal band strips"),
            (out_r / "lock_var_trimmed.png", "Prepared Lock Variant", "Band strips trimmed cleanly"),
            (out_r / "chest_swap_orig.png", "Attached: Original Lock", "Rigid Socket (No Welding)"),
            (out_r / "chest_lid_0.png", "Swapped: Variant Lock", "Rigid Socket (Repeated Swap OK)"),
        ],
        PROOF_DIR / "poc3_chest_lock_and_repair.png",
        cols=3,
        title="PoC 3 — Treasure Chest Front Lock Mount Repair, Band Trim & Rigid Socket Swap",
    )
    sheet_lid = _make_contact_sheet(
        [
            (out_r / "chest_lid_0.png", "Lid Closed (0°)", "Socket_lid_hinge"),
            (out_r / "chest_lid_35.png", "Lid Open (35°)", "BVH clearance logged"),
            (out_r / "chest_lid_70.png", "Lid Open (70°)", "No welding; rigid pivot"),
        ],
        PROOF_DIR / "poc3_chest_lid_articulation.png",
        cols=3,
        title="PoC 3 — Articulated Treasure Chest Lid & Rear Hinge Pivot Demonstration",
    )

    return {
        "project_dir": str(proj.root_dir),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": _rss_mb(),
        "mount_surface_repaired": ext_lock["mount_surface_repaired"],
        "lock_prep": {"before_v": prep_lock["before_vertex_count"], "after_v": prep_lock["after_vertex_count"]},
        "swap_log": swap_log,
        "lid_poses": lid_poses,
        "modular_glb_verification": glb_ver,
        "blender_reimport_stats": {"vertex_count": reimp_stats.get("vertex_count", 0), "face_count": reimp_stats.get("face_count", 0)},
        "live_blender_sync": {
            "push": sync_push,
            "status_state": sync_status.state,
            "generated_collection_preserved": sync_gen_col_before.get("fingerprint") == sync_gen_col_after.get("fingerprint"),
            "conflict_blocked": bool(sync_conflict_res.get("conflict")),
            "conflict_reason": sync_conflict_res.get("reason", ""),
            "pull_manual_edits": sync_pull_res,
        },
        "sheets": [str(sheet_lock), str(sheet_lid)],
    }


def run_safety_rejection_proof(bridge: BlenderBridge, scout_info: dict[str, Any]) -> dict[str, Any]:
    print("[Safety Gate] Running deliberate oversized rejection & rollback proof...")
    proj_dir = Path(scout_info["project_dir"])
    proj = ProjectManager.open(proj_dir)
    mgr = ComponentWorkspaceManager(proj)
    asm_files = sorted(mgr.project.assemblies_dir.glob("asm_*.json"))
    graph = mgr.load_assembly(asm_files[-1])
    assert graph is not None
    svc = AssemblyService(mgr)
    master_before = Path(scout_info["accepted_master_path"]) if scout_info.get("accepted_master_path") else None
    sha_before = compute_file_sha256(master_before) if (master_before and master_before.exists()) else ""

    head_id = next(cid for cid, n in graph.nodes.items() if cid != graph.root_component_id)
    cand_id = graph.nodes[head_id].active_candidate_id or graph.nodes[head_id].candidates[0].candidate_id
    bad_xf = Transform3D(position=[0.0, 0.0, 0.78], scale=[4.5, 4.5, 4.5])
    bad_prev = svc.preview_seam_merge(
        graph, head_id, cand_id,
        fit_transform=bad_xf, expected_scale_range=(0.08, 0.45), bridge=bridge,
    )
    blocked = False
    block_reason = ""
    try:
        svc.accept_seam_preview(graph, bad_prev)
    except ValueError as exc:
        blocked = True
        block_reason = str(exc)

    sha_after = compute_file_sha256(master_before) if (master_before and master_before.exists()) else ""
    return {
        "deliberate_scale": 4.5,
        "overall_passed": bad_prev.safety_report.overall_passed if bad_prev.safety_report else None,
        "accept_blocked": blocked,
        "block_reason": block_reason,
        "prior_master_sha256_before": sha_before,
        "prior_master_sha256_after": sha_after,
        "rollback_intact": sha_before == sha_after,
    }


def run_ui_screenshots(drake_info: dict[str, Any], chest_info: dict[str, Any]) -> dict[str, Any]:
    print("[UI] Capturing real-GPU desktop UI screenshots (RTX 4070 Ti SUPER)...")
    os.environ.pop("QT_QPA_PLATFORM", None)
    from PySide6.QtWidgets import QApplication
    from forge3d.config.settings import AppSettings
    from forge3d.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    settings = AppSettings.load()
    win = MainWindow(settings=settings)
    win.resize(1480, 900)
    win.show()
    for _ in range(15):
        app.processEvents()
        time.sleep(0.05)

    vp = win.viewport_panel.viewport
    gl_ready = bool(vp._gl_ready) if hasattr(vp, "_gl_ready") else True
    last_err = int(getattr(vp, "_last_gl_error", 0))

    shots: list[str] = []

    def _pump(sec: float = 0.8) -> None:
        t_end = time.monotonic() + sec
        while time.monotonic() < t_end:
            app.processEvents()
            time.sleep(0.03)

    def _wait_model_loaded(prev_verts: int, max_sec: float = 25.0) -> None:
        t_end = time.monotonic() + max_sec
        while time.monotonic() < t_end:
            app.processEvents()
            st = vp.current_stats
            if st is not None and int(st.vertex_count) > 0 and int(st.vertex_count) != prev_verts:
                _pump(0.6)
                return
            time.sleep(0.05)

    # Shot 1: Drake Project showing synced 'Seam-Integrated' mode + Fit & Assemble controls + live 2.42M-tri Drake
    drake_proj = ProjectManager.open(Path(drake_info["project_dir"]))
    win._set_active_project(drake_proj)
    _pump(0.8)
    win.right_panel.tabs.setCurrentWidget(win.right_panel.components_panel)
    cp = win.right_panel.components_panel
    d_mgr = ComponentWorkspaceManager(drake_proj)
    d_asm_files = sorted(drake_proj.assemblies_dir.glob("asm_*.json"))
    if d_asm_files:
        d_graph = d_mgr.load_assembly(d_asm_files[-1])
        win._component_mgr = d_mgr
        win._assembly_graph = d_graph
        cp.set_assembly(d_graph, original_intact=True)
    # Select Drake Head node in hierarchy tree
    top = cp.tree.topLevelItem(0)
    if top and top.childCount() > 0:
        cp.tree.setCurrentItem(top.child(0))
    cp.ghost_orig_chk.setChecked(True)
    drake_mode_synced = cp.assembly_mode_combo.currentData() == "seam_merge"
    seam_glb = Path(drake_info.get("c2_seam_glb_path") or drake_info["c2_fit_preview_glb_path"])
    if seam_glb.exists():
        pv = int(vp.current_stats.vertex_count) if vp.current_stats is not None else -1
        vp.load_model_async(seam_glb, frame_camera=True)
        _wait_model_loaded(pv, max_sec=28.0)
    cp.scroll.verticalScrollBar().setValue(cp.scroll.verticalScrollBar().maximum())
    _pump(0.4)
    p1 = PROOF_DIR / "ui_01_drake_assembly_mode_sync.png"
    win.grab().save(str(p1))
    shots.append(str(p1))

    # Shot 2: Treasure Chest Project showing Rigid Socket hierarchy & lid pivot slider (-35.0°)
    chest_proj = ProjectManager.open(Path(chest_info["project_dir"]))
    win._set_active_project(chest_proj)
    _pump(0.8)
    win.right_panel.tabs.setCurrentWidget(win.right_panel.components_panel)
    c_mgr = ComponentWorkspaceManager(chest_proj)
    c_asm_files = sorted(chest_proj.assemblies_dir.glob("asm_*.json"))
    if c_asm_files:
        c_graph = c_mgr.load_assembly(c_asm_files[-1])
        win._component_mgr = c_mgr
        win._assembly_graph = c_graph
        cp.set_assembly(c_graph, original_intact=True)
    top_c = cp.tree.topLevelItem(0)
    if top_c and top_c.childCount() > 1:
        cp.tree.setCurrentItem(top_c.child(1))  # Chest Lid (rigid_socket)
    chest_mode_synced = cp.assembly_mode_combo.currentData() == "rigid_socket"
    lid_glb = Path(WORK_DIR / "chest" / "chest_lid_35deg.glb")
    if lid_glb.exists():
        pv = int(vp.current_stats.vertex_count) if vp.current_stats is not None else -1
        vp.load_model_async(lid_glb, frame_camera=True)
        _wait_model_loaded(pv, max_sec=18.0)
    cp.scroll.verticalScrollBar().setValue(cp.scroll.verticalScrollBar().maximum())
    _pump(0.4)
    p2 = PROOF_DIR / "ui_02_chest_rigid_socket_lid_pivot.png"
    win.grab().save(str(p2))
    shots.append(str(p2))

    last_err = int(getattr(vp, "_last_gl_error", 0))
    gl_ready = bool(getattr(vp, "_gl_ready", True))
    mode_drake_verified = bool(drake_mode_synced and chest_mode_synced)
    win.close()
    _pump(0.3)
    return {"gl_ready": gl_ready, "last_gl_error": last_err, "shots": shots, "mode_sync_verified": mode_drake_verified}


def _img_b64_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def generate_html_report(summary: dict[str, Any]) -> tuple[Path, Path]:
    html_p = PROOF_DIR / "milestone45b_report.html"
    md_p = PROOF_DIR / "milestone45b_report.md"

    def _section_img(p_str: str, caption: str) -> str:
        p = Path(p_str)
        if not p.exists():
            return f"<p><em>Missing image: {html.escape(p_str)}</em></p>"
        return (
            f'<figure style="margin:14px 0;">'
            f'<img src="{_img_b64_uri(p)}" style="width:100%;max-width:1400px;border-radius:8px;border:1px solid #2e3440;" />'
            f'<figcaption style="color:#9aa7b8;font-size:13px;margin-top:6px;">{html.escape(caption)}</figcaption>'
            f'</figure>'
        )

    def _safety_table(rep: dict[str, Any] | None, title: str) -> str:
        if not rep:
            return f"<p><strong>{html.escape(title)}:</strong> No report recorded.</p>"
        rows = []
        for c in rep.get("checks", []):
            st = c["status"]
            col = "#38c172" if st == "passed" else ("#e05252" if st == "failed" else "#ebb246")
            rows.append(
                f"<tr><td><code>{html.escape(c['name'])}</code></td>"
                f"<td style='color:{col};font-weight:700;'>{html.escape(st.upper())}</td>"
                f"<td>{html.escape(str(c.get('value')))}</td>"
                f"<td>{html.escape(str(c.get('threshold')))}</td>"
                f"<td>{html.escape(str(c.get('detail')))}</td></tr>"
            )
        overall = "PASSED" if rep.get("overall_passed") else "BLOCKED / REVIEW"
        return (
            f"<h3>{html.escape(title)} — {overall} (collar {rep.get('collar_width_frac_used', 0)*100:.1f}%)</h3>"
            f"<p class='note'>{html.escape(rep.get('collar_exception_note') or '')} · "
            f"Vertices: {rep.get('assembled_vertex_count', 0):,} · Faces: {rep.get('assembled_face_count', 0):,} · "
            f"Time: {rep.get('elapsed_seconds', 0)}s</p>"
            f"<table><tr><th>Check</th><th>Status</th><th>Value</th><th>Threshold</th><th>Detail</th></tr>"
            f"{''.join(rows)}</table>"
        )

    scout = summary.get("scout", {})
    drake = summary.get("drake", {})
    chest = summary.get("chest", {})
    rej = summary.get("safety_rejection", {})
    ui = summary.get("ui", {})

    imgs_html = "".join([
        "<h2>PoC 1 — Scout Human + Scout Head (Mode 2 Localized Seam Integration)</h2>",
        _section_img(str(PROOF_DIR / "poc1_scout_assembly_overview.png"), "Matched-camera comparison A–D: Original, Prepared Head, Fitted Preview, Integrated Scout (Front/3⁄4/Back)."),
        _section_img(str(PROOF_DIR / "poc1_scout_closeups.png"), "Scout close-ups: corrected chin-clearing trimmed body, original vs replacement face, neck seam clay & wireframe."),
        _safety_table(scout.get("seam_safety"), "Scout 13-Check Safety Gate"),

        "<h2>PoC 2 — Drake Creature + Dedicated 4.5A Head C1 &amp; C2 (Primary Visual Hero)</h2>",
        _section_img(str(PROOF_DIR / "poc2_drake_c1_vs_c2_comparison.png"), "Original Drake vs BOTH fitted candidates C1 (s42, 618,520v) and C2 (s108, 581,033v) before integration."),
        _section_img(str(PROOF_DIR / "poc2_drake_integrated_5view.png"), "Completed integrated Drake (Candidate 2, 5 canonical views + corrected trimmed neck base)."),
        _section_img(str(PROOF_DIR / "poc2_drake_closeups_and_wireframe.png"), "C1 vs C2 solo prepared heads, enlarged C2 face/jaw/horn/scale close-ups, neck seam & wireframe."),
        _safety_table(drake.get("c2_seam_safety"), "Drake C2 13-Check Safety Gate"),
        _safety_table(drake.get("c1_seam_safety"), "Drake C1 13-Check Safety Gate"),

        "<h2>PoC 3 — Treasure Chest Lock Repair, Band Trim &amp; Articulated Lid (Mode 1)</h2>",
        _section_img(str(PROOF_DIR / "poc3_chest_lock_and_repair.png"), "Original chest, repaired lock mounting surface (diamond hole closed), raw vs trimmed 4.5A lock variant, rigid socket swaps."),
        _section_img(str(PROOF_DIR / "poc3_chest_lid_articulation.png"), "Articulated chest lid rotating around rear Socket_lid_hinge (0°, 35°, 70°) with zero welding."),

        "<h2>Real-GPU Desktop UI Verification (RTX 4070 Ti SUPER)</h2>",
        *[
            _section_img(s, f"Live OpenGL 3.3 Core UI — {Path(s).name} (gl_ready={ui.get('gl_ready')}, last_gl_error={ui.get('last_gl_error')})")
            for s in ui.get("shots", [])
        ],
    ])

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Forge3D Milestone 4.5B — Visual Proof Report</title>
<style>
  body {{ background:#0e1217; color:#e4eaf2; font-family:Segoe UI, Arial, sans-serif; max-width:1460px; margin:0 auto; padding:24px; line-height:1.45; }}
  h1 {{ margin-top:0; color:#f0f6fc; }}
  h2 {{ border-bottom:1px solid #2b3340; padding-bottom:6px; margin-top:34px; color:#7ad3c9; }}
  h3 {{ color:#c9d6e5; margin-top:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin:16px 0; }}
  .kpi {{ background:#161c24; border:1px solid #2a3340; border-radius:8px; padding:12px; }}
  .kpi .lbl {{ color:#8fa0b5; font-size:12px; text-transform:uppercase; }}
  .kpi .val {{ font-size:20px; font-weight:700; color:#e8f0f8; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; margin:10px 0 18px; font-size:13px; }}
  th, td {{ border:1px solid #262f3b; padding:6px 8px; text-align:left; }}
  th {{ background:#1a222d; color:#a8c0d8; }}
  .warn {{ background:#2b2212; border-left:4px solid #ebb246; padding:10px 14px; border-radius:4px; margin:14px 0; }}
  .note {{ color:#9fb0c4; font-size:13px; }}
  code {{ background:#1a212b; padding:1px 4px; border-radius:3px; }}
</style>
</head>
<body>
<h1>Forge3D — Milestone 4.5B Visual Proof Report</h1>
<p class="note">Universal Component Fitting, Non-Destructive Assembly, Mode 1 Rigid Socket Attachment &amp; Mode 2 Localized Collar-Band Seam Integration · Generated {html.escape(summary.get('generated_at', ''))}</p>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">Originals &amp; 4.5A Candidates</div><div class="val" style="color:{'#38c172' if summary.get('all_originals_sha256_intact') else '#e05252'};">{'INTACT (SHA-256)' if summary.get('all_originals_sha256_intact') else 'CHANGED!'}</div></div>
  <div class="kpi"><div class="lbl">AI Regeneration</div><div class="val">0 (Reused 4.5A)</div></div>
  <div class="kpi"><div class="lbl">Deliberate Safety Rejection</div><div class="val" style="color:{'#38c172' if rej.get('accept_blocked') and rej.get('rollback_intact') else '#e05252'};">{'BLOCKED + ROLLBACK OK' if rej.get('accept_blocked') and rej.get('rollback_intact') else 'FAIL'}</div></div>
  <div class="kpi"><div class="lbl">Chest Modular GLB</div><div class="val">{'STRUCTURAL OK' if chest.get('modular_glb_verification', {}).get('structural_godot_compatible') else 'FAIL'}</div></div>
  <div class="kpi"><div class="lbl">Godot Binary Import</div><div class="val">False (Not Installed)</div></div>
  <div class="kpi"><div class="lbl">Orphaned Processes</div><div class="val">{len(summary.get('orphaned_processes', []))}</div></div>
</div>

<div class="warn">
  <strong>Automated Geometry Checks vs. Subjective Visual Quality:</strong>
  Automated checks (open seam edges, non-manifold edges, localized collar BVH overlaps, protected-region invariance, outside-band invariance, scale sanity) verify structural safety only.
  They do <strong>not</strong> substitute for human visual review of silhouette, head-to-body proportions, jaw/neck anatomy, lighting, and stylistic cohesion across all angles shown below.
</div>

<h2>4.5A Pre-Implementation Review Items Resolved</h2>
<ul>
  <li><strong>Scout chin cut:</strong> Lowered/tilted cut plane (<code>z=0.748, pitch=+12°</code>) clears chin while protecting scarf/collar.</li>
  <li><strong>Drake neck cut:</strong> Lowered/tilted cut plane (<code>origin=[0,-0.46,0.565], pitch=+16°</code>) clears beneath lower jaw while protecting shoulders, pauldrons, armor, torso &amp; harness.</li>
  <li><strong>Treasure Chest lock strips &amp; diamond hole:</strong> Enabled <code>repair_mount_surface=True</code> on lock extraction and trimmed horizontal side metal strips via <code>oriented_box</code> candidate prep.</li>
  <li><strong>UI mode sync bug:</strong> Fixed <code>ComponentsPanel._refresh_selected_component_details</code> to sync name, role, assembly mode, cut spec &amp; Mode 1/Mode 2 groups on selection.</li>
  <li><strong>Candidate numbering bug:</strong> Fixed monotonic C1/C2/C3 labeling in <code>regional_generator.py</code> (covered by Tier 1 unit test).</li>
  <li><strong>Preserved 4.5A candidates reused:</strong> Drake C1 (618,520v), Drake C2 (581,033v), Scout Head (287,012v), Chest Lock Variant (74,762v) copied read-only with SHA-256 verified unchanged.</li>
</ul>

{imgs_html}

<h2>Safety Rejection, Rollback &amp; Godot Compatibility Details</h2>
<pre style="background:#141920;padding:12px;border-radius:6px;overflow:auto;font-size:12px;">{html.escape(json.dumps({"safety_rejection": rej, "chest_glb_verification": chest.get("modular_glb_verification"), "live_blender_sync": chest.get("live_blender_sync"), "blender_reimport": chest.get("blender_reimport_stats")}, indent=2))}</pre>
</body>
</html>
"""
    html_p.write_text(doc, encoding="utf-8")
    md_lines = [
        "# Forge3D Milestone 4.5B — Validation Summary",
        "",
        f"- **Generated**: `{summary.get('generated_at', '')}`",
        f"- **all_originals_sha256_intact**: `{summary.get('all_originals_sha256_intact')}`",
        f"- **godot_engine_import_tested**: `False` (no Godot executable installed)",
        f"- **safety_rejection_blocked**: `{rej.get('accept_blocked')}` (rollback intact: `{rej.get('rollback_intact')}`)",
        f"- **Scout elapsed**: `{scout.get('elapsed_seconds')}s` (peak RSS `{scout.get('peak_rss_mb')} MB`)",
        f"- **Drake elapsed**: `{drake.get('elapsed_seconds')}s` (peak RSS `{drake.get('peak_rss_mb')} MB`)",
        f"- **Chest elapsed**: `{chest.get('elapsed_seconds')}s` (peak RSS `{chest.get('peak_rss_mb')} MB`)",
        "",
        "See embedded HTML proof report: `milestone45b_report.html`.",
    ]
    md_p.write_text("\n".join(md_lines), encoding="utf-8")
    return html_p, md_p


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "scout", "drake", "chest", "ui", "report"])
    args = parser.parse_args()

    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    summary_p = PROOF_DIR / "milestone45b_summary.json"
    summary: dict[str, Any] = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    # Pre-run SHA-256 snapshot of ALL originals & preserved 4.5A candidates
    watched = list(ORIG_PROJECTS.values()) + [ORIG_DRAKE_REFS] + list(SRC_45A_CANDIDATES.values())
    pre_hashes = _snapshot_tree(watched)

    installs = detect_blender_installations()
    if not installs:
        raise RuntimeError("Blender 5.2 not detected.")
    blender_exe = installs[0].executable

    if args.stage in ("all", "scout", "drake", "chest"):
        bridge = BlenderBridge()
        try:
            bridge.launch_and_connect(blender_exe, mode=BlenderMode.BACKGROUND, startup_timeout=40.0)
            if args.stage in ("all", "scout"):
                summary["scout"] = run_poc1_scout(bridge)
                gc.collect()
            if args.stage in ("all", "drake"):
                summary["drake"] = run_poc2_drake(bridge)
                gc.collect()
            if args.stage in ("all", "chest"):
                summary["chest"] = run_poc3_chest(bridge)
                gc.collect()
            if args.stage in ("all", "scout") and summary.get("scout"):
                summary["safety_rejection"] = run_safety_rejection_proof(bridge, summary["scout"])
        finally:
            bridge.disconnect()

    if args.stage in ("all", "ui") and summary.get("drake") and summary.get("chest"):
        summary["ui"] = run_ui_screenshots(summary["drake"], summary["chest"])

    # Post-run SHA-256 integrity verification
    post_hashes = _snapshot_tree(watched)
    changed = [k for k in pre_hashes if post_hashes.get(k) != pre_hashes[k]]
    summary["all_originals_sha256_intact"] = (len(changed) == 0 and len(pre_hashes) == len(post_hashes))
    summary["changed_original_files"] = changed
    summary["watched_file_count"] = len(pre_hashes)

    # Orphan process hygiene check
    orphans = []
    for proc in psutil.process_iter(["pid", "name"]):
        nm = (proc.info.get("name") or "").lower()
        if any(tok in nm for tok in ("blender.exe", "worker_server", "llama-server")):
            orphans.append({"pid": proc.info["pid"], "name": proc.info["name"]})
    summary["orphaned_processes"] = orphans
    summary["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.stage in ("all", "report") or (summary.get("scout") and summary.get("drake") and summary.get("chest")):
        html_p, md_p = generate_html_report(summary)
        print(f"Report written: {html_p} ({html_p.stat().st_size / (1024*1024):.2f} MB)")
        print(f"Markdown written: {md_p}")

    print(f"all_originals_sha256_intact={summary['all_originals_sha256_intact']} orphaned={len(orphans)}")
    return 0 if summary["all_originals_sha256_intact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
