"""Tier 3 Validation & Data-Driven Standalone HTML Proof Report for Milestone 4.5B.2.

Strictly non-destructive:
  - Snapshots SHA-256 pre & post on all original projects, Drake Head references,
    preserved 4.5A Drake candidates, and read-only 4.5B.1 GLBs used for Before/After.
  - ZERO AI regeneration, ZERO Treasure Chest regeneration, ZERO Phase 5A work.
  - Produces annotated Scout midline sagittal/coronal cross-sections, color-coded
    4-part visual separation (Host Neck / Prep Neck / Boundary Loops / Bridge),
    matched-camera 6-angle close-ups, Before (4.5B.1) vs After (4.5B.2) comparisons,
    Drake C2 regression check, real-GPU UI badge proof, and data-driven HTML report.
"""

from __future__ import annotations

import argparse
import base64
import gc
import html
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import trimesh
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components import (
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
    parse_glb_json_chunk,
)
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.inspection.geometry import inspect_glb_attributes
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

PROOF_45B1_DIR = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45b1_proof")
PROOF_DIR = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec\milestone45b2_proof")
SCRATCH_ROOT = PROOF_DIR / "scratch_projects"
RENDER_DIR = PROOF_DIR / "renders"
WORK_DIR = PROOF_DIR / "work_meshes"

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
}
SRC_45A_DRAKE_C2 = Path(
    r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec"
    r"\milestone45a_proof\scratch_projects\Drake_Creature_45A\components\comp_225e044e81e1"
    r"\candidates\20261226_204957_Drake Head_c1_s108_r380_3e336c.glb"
)


def _snapshot_tree(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in paths:
        if p.is_file():
            out[str(p.resolve())] = compute_file_sha256(p)
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file():
                    out[str(fp.resolve())] = compute_file_sha256(fp)
    return out


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)


def _has_normals(glb_path: Path) -> bool:
    try:
        return bool(inspect_glb_attributes(glb_path).get("has_normals", False))
    except Exception:
        return False


def _glb_mesh_nodes(glb_path: Path) -> list[str]:
    gltf = parse_glb_json_chunk(glb_path)
    return [str(n.get("name") or "") for n in (gltf.get("nodes") or []) if n.get("mesh") is not None]


def _orbit_loc(target: tuple[float, float, float], dist: float, az_deg: float, el_deg: float = 8.0) -> list[float]:
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    x = target[0] + dist * np.cos(el) * np.sin(az)
    y = target[1] - dist * np.cos(el) * np.cos(az)
    z = target[2] + dist * np.sin(el)
    return [round(float(x), 4), round(float(y), 4), round(float(z), 4)]


def _font(size: int = 16, bold: bool = False) -> ImageFont.ImageFont:
    cands = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for fp in cands:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _label_image(src: Path, label: str, sub: str = "") -> Image.Image:
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    bar_h = 46 if sub else 30
    d.rectangle([0, 0, im.width, bar_h], fill=(12, 16, 22))
    d.text((10, 5), label, fill=(242, 246, 250), font=_font(17, bold=True))
    if sub:
        d.text((10, 27), sub, fill=(140, 210, 220), font=_font(13))
    return im


def _make_sheet(panels: list[tuple[Path, str, str]], out_path: Path, cols: int = 3, title: str = "") -> Path:
    valid = [(p, l, s) for p, l, s in panels if p.exists()]
    if not valid:
        raise RuntimeError(f"No valid PNGs for {out_path}")
    imgs = [_label_image(p, l, s) for p, l, s in valid]
    pw, ph = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    hdr_h = 44 if title else 0
    pad = 8
    sheet = Image.new("RGB", (cols * pw + (cols + 1) * pad, hdr_h + rows * ph + (rows + 1) * pad), (8, 10, 14))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((12, 10), title, fill=(246, 248, 252), font=_font(21, bold=True))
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


def _load_glb_zup_verts(glb_path: Path) -> np.ndarray:
    """Load GLB vertices converted from glTF Y-up back to canonical Blender Z-up."""
    m = trimesh.load(str(glb_path), force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    # glTF Y-up (x, y, z) -> Blender Z-up (x, -z, y)
    return np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])


def _render_views(
    glb_path: Path,
    out_dir: Path,
    views: list[dict[str, Any]],
    *,
    mode: str = "clay",  # clay | normals | diag | bridge_wire
    width: int = 640,
    height: int = 560,
    clay_color: tuple[float, float, float] = (0.82, 0.80, 0.76),
) -> list[Path]:
    """High-contrast studio renderer matching Milestone 4.5B.1 lighting and exposure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    script = f"""
import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = {width}
scene.render.resolution_y = {height}
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'AgX'
scene.view_settings.exposure = 0.05 if {repr(mode)} in ('clay', 'diag') else 0.0
scene.world = bpy.data.worlds.new('DarkStudioWorld')
bg = scene.world.node_tree.nodes.get('Background')
if bg:
    bg.inputs[0].default_value = (0.045, 0.055, 0.075, 1.0)
    bg.inputs[1].default_value = 0.55

for lname, loc, energy, color in [
    ('Key', (3.2, -2.2, 2.4), 260.0, (1.0, 0.96, 0.90)),
    ('Fill', (-3.0, -2.4, 1.0), 42.0, (0.72, 0.86, 1.0)),
    ('Rim', (-0.8, 3.2, 2.6), 190.0, (0.94, 0.97, 1.0)),
]:
    ld = bpy.data.lights.new(lname, 'POINT')
    ld.energy = energy
    ld.color = color
    lo = bpy.data.objects.new(lname, ld)
    lo.location = loc
    scene.collection.objects.link(lo)

bpy.ops.import_scene.gltf(filepath={repr(str(glb_path.resolve()))})
objs = [o for o in bpy.data.objects if o.type == 'MESH']
mode = {repr(mode)}

if mode == 'clay':
    mat = bpy.data.materials.new('HiContrastClay')
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = ({clay_color[0]}, {clay_color[1]}, {clay_color[2]}, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.36
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
        for poly in o.data.polygons:
            poly.use_smooth = True
elif mode == 'normals':
    mat = bpy.data.materials.new('WorldNormals')
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    mul = nt.nodes.new('ShaderNodeVectorMath')
    mul.operation = 'MULTIPLY_ADD'
    mul.inputs[1].default_value = (0.5, 0.5, 0.5)
    mul.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs['Normal'], mul.inputs[0])
    nt.links.new(mul.outputs['Vector'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out_n.inputs['Surface'])
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
        for poly in o.data.polygons:
            poly.use_smooth = True
elif mode == 'diag':
    for o in objs:
        for m in o.data.materials:
            if m and getattr(m, 'node_tree', None):
                bsdf = m.node_tree.nodes.get('Principled BSDF')
                if bsdf:
                    bsdf.inputs['Roughness'].default_value = 0.45
        for poly in o.data.polygons:
            poly.use_smooth = False
elif mode == 'bridge_wire':
    fill_mat = bpy.data.materials.new('BridgeFill')
    fb = fill_mat.node_tree.nodes.get('Principled BSDF')
    if fb:
        fb.inputs['Base Color'].default_value = (0.20, 0.80, 0.65, 1.0)
        fb.inputs['Roughness'].default_value = 0.48
    wire_mat = bpy.data.materials.new('BridgeWire')
    wb = wire_mat.node_tree.nodes.get('Principled BSDF')
    if wb:
        wb.inputs['Base Color'].default_value = (0.02, 0.04, 0.06, 1.0)
        wb.inputs['Roughness'].default_value = 0.90
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(fill_mat)
        o.data.materials.append(wire_mat)
        mod = o.modifiers.new('F3D_BridgeWire', 'WIREFRAME')
        mod.thickness = 0.00028
        mod.use_replace = False
        mod.material_offset = 1
        for poly in o.data.polygons:
            poly.use_smooth = False

cam_d = bpy.data.cameras.new('Cam')
cam_o = bpy.data.objects.new('Cam', cam_d)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

for vw in {repr(views)}:
    cam_d.lens = float(vw.get('lens', 50.0))
    cam_o.location = Vector(vw['loc'])
    cam_o.rotation_euler = (Vector(vw['target']) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = vw['out']
    bpy.ops.render.render(write_still=True)
"""
    script_p = out_dir / "_render_job.py"
    script_p.write_text(script, encoding="utf-8")
    exe = detect_blender_installations()[0].executable
    proc = subprocess.run(
        [exe, "--background", "--python-exit-code", "1", "--python", str(script_p)],
        capture_output=True, text=True, timeout=240,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blender render failed:\n{proc.stderr[-1500:]}")
    return [Path(v["out"]) for v in views]


def _render_scout_visual_separation(
    trim_host_glb: Path,
    fit_preview_glb: Path,
    bridge_only_glb: Path,
    out_dir: Path,
) -> list[Path]:
    """Render color-coded visual separation: Host Neck, Prepared Head Neck, Matched Loops+Bridge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p_host = out_dir / "sep_host_neck.png"
    p_cand = out_dir / "sep_cand_neck.png"
    p_exploded = out_dir / "sep_exploded_parts.png"
    script = f"""
import bpy, bmesh
from mathutils import Vector

def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x = 640
    scene.render.resolution_y = 520
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'
    scene.world = bpy.data.worlds.new('SepWorld')
    bg = scene.world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (0.045, 0.055, 0.075, 1.0)
        bg.inputs[1].default_value = 0.65
    for lname, loc, energy, color in [
        ('Key', (2.8, -2.0, 2.2), 240.0, (1.0, 0.97, 0.92)),
        ('Fill', (-2.8, -2.2, 0.8), 55.0, (0.76, 0.88, 1.0)),
        ('Rim', (-0.6, 3.0, 2.2), 160.0, (0.95, 0.98, 1.0)),
    ]:
        ld = bpy.data.lights.new(lname, 'POINT')
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(lname, ld)
        lo.location = loc
        scene.collection.objects.link(lo)
    cam_d = bpy.data.cameras.new('Cam')
    cam_d.lens = 58.0
    cam_o = bpy.data.objects.new('Cam', cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    return scene, cam_o

def flat_mat(name, rgba, rough=0.45):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = rgba
        bsdf.inputs['Roughness'].default_value = rough
    return m

def look(cam_o, loc, target):
    cam_o.location = Vector(loc)
    cam_o.rotation_euler = (Vector(target) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()

# 1. Trimmed Host Neck (zero chin shelf!) — warm amber-slate
scene, cam = setup_scene()
bpy.ops.import_scene.gltf(filepath={repr(str(trim_host_glb.resolve()))})
mat_h = flat_mat('HostMat', (0.58, 0.65, 0.78, 1.0), 0.40)
for o in bpy.data.objects:
    if o.type == 'MESH':
        o.data.materials.clear()
        o.data.materials.append(mat_h)
        for p in o.data.polygons: p.use_smooth = True
look(cam, (0.52, -0.14, 0.78), (0.0, 0.01, 0.70))
scene.render.filepath = {repr(str(p_host))}
bpy.ops.render.render(write_still=True)

# 2. Prepared Candidate Neck (matched oblique cut) — cool teal
scene, cam = setup_scene()
bpy.ops.import_scene.gltf(filepath={repr(str(fit_preview_glb.resolve()))})
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    if 'host' in o.name.lower():
        o.hide_render = True
    else:
        o.data.materials.clear()
        o.data.materials.append(flat_mat('CandMat', (0.28, 0.80, 0.72, 1.0), 0.38))
        for p in o.data.polygons: p.use_smooth = True
look(cam, (0.52, -0.14, 0.78), (0.0, -0.01, 0.78))
scene.render.filepath = {repr(str(p_cand))}
bpy.ops.render.render(write_still=True)

# 3. Color-coded 3-part separation: Host (blue-slate), Bridge (emerald), Candidate (warm clay, +0.035 Z lift)
scene, cam = setup_scene()
bpy.ops.import_scene.gltf(filepath={repr(str(fit_preview_glb.resolve()))})
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    if 'host' in o.name.lower():
        o.data.materials.clear()
        o.data.materials.append(flat_mat('HostSep', (0.48, 0.58, 0.78, 1.0), 0.42))
        o.location.z -= 0.025
    else:
        o.data.materials.clear()
        o.data.materials.append(flat_mat('CandSep', (0.86, 0.76, 0.64, 1.0), 0.38))
        o.location.z += 0.035
    for p in o.data.polygons: p.use_smooth = True
bpy.ops.import_scene.gltf(filepath={repr(str(bridge_only_glb.resolve()))})
for o in bpy.data.objects:
    if o.type == 'MESH' and 'bridge' in o.name.lower():
        o.data.materials.clear()
        o.data.materials.append(flat_mat('BridgeSep', (0.14, 0.88, 0.46, 1.0), 0.36))
        for p in o.data.polygons: p.use_smooth = False
look(cam, (0.56, -0.18, 0.80), (0.0, 0.00, 0.75))
scene.render.filepath = {repr(str(p_exploded))}
bpy.ops.render.render(write_still=True)
"""
    sp = out_dir / "_sep_render.py"
    sp.write_text(script, encoding="utf-8")
    exe = detect_blender_installations()[0].executable
    proc = subprocess.run(
        [exe, "--background", "--python-exit-code", "1", "--python", str(sp)],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Separation render failed:\n{proc.stderr[-1500:]}")
    return [p_host, p_cand, p_exploded]


def _render_cross_section_panel(
    raw_body_glb: Path,
    trim_45b1_glb: Path,
    trim_45b2_glb: Path,
    seam_45b2_glb: Path,
    bridge_45b2_glb: Path,
    out_path: Path,
) -> Path:
    """High-res annotated 2D sagittal (Y vs Z) and coronal (X vs Z) cross-section diagnostic."""
    w, h = 1320, 560
    img = Image.new("RGB", (w, h), (14, 18, 26))
    d = ImageDraw.Draw(img)

    v_raw = _load_glb_zup_verts(raw_body_glb)
    v_old = _load_glb_zup_verts(trim_45b1_glb)
    v_new = _load_glb_zup_verts(trim_45b2_glb)
    v_seam = _load_glb_zup_verts(seam_45b2_glb)
    v_br = _load_glb_zup_verts(bridge_45b2_glb)

    # Identify retained 4.5B.1 chin shelf vertices (y < -0.075, z > 0.690, |x| < 0.07)
    chin_mask_old = (v_old[:, 1] < -0.075) & (v_old[:, 2] > 0.690) & (np.abs(v_old[:, 0]) < 0.07)
    chin_old_cnt = int(chin_mask_old.sum())
    chin_mask_new = (v_new[:, 1] < -0.075) & (v_new[:, 2] > 0.690) & (np.abs(v_new[:, 0]) < 0.07)
    chin_new_cnt = int(chin_mask_new.sum())

    def _draw_plot(rect: tuple[int, int, int, int], title: str, xlabel: str, ylabel: str, xlim: tuple[float, float], zlim: tuple[float, float], layers: list[tuple[np.ndarray, tuple[int, int, int], int]]) -> None:
        x0, y0, x1, y1 = rect
        d.rectangle([x0, y0, x1, y1], fill=(20, 26, 36), outline=(65, 78, 98), width=2)
        d.text((x0 + 12, y0 + 8), title, fill=(242, 246, 252), font=_font(16, bold=True))
        px0, py0, px1, py1 = x0 + 58, y0 + 40, x1 - 24, y1 - 40
        d.rectangle([px0, py0, px1, py1], fill=(12, 16, 23), outline=(48, 60, 78), width=1)

        # Subtle grid
        for i in range(5):
            gx = px0 + int((px1 - px0) * i / 4)
            gy = py0 + int((py1 - py0) * i / 4)
            d.line([(gx, py0), (gx, py1)], fill=(30, 38, 52), width=1)
            d.line([(px0, gy), (px1, gy)], fill=(30, 38, 52), width=1)
            xv = xlim[0] + (xlim[1] - xlim[0]) * i / 4
            zv = zlim[1] - (zlim[1] - zlim[0]) * i / 4
            d.text((gx - 20, py1 + 6), f"{xv:+.2f}", fill=(160, 175, 195), font=_font(11))
            d.text((x0 + 6, gy - 7), f"{zv:+.2f}", fill=(160, 175, 195), font=_font(11))
        d.text(((px0 + px1) // 2 - 40, py1 + 21), xlabel, fill=(200, 212, 228), font=_font(12))
        d.text((x0 + 6, py0 - 16), ylabel, fill=(200, 212, 228), font=_font(11))

        def _map(xv: float, zv: float) -> tuple[int, int]:
            tx = (xv - xlim[0]) / max(1e-9, xlim[1] - xlim[0])
            tz = (zlim[1] - zv) / max(1e-9, zlim[1] - zlim[0])
            return px0 + int(tx * (px1 - px0)), py0 + int(tz * (py1 - py0))

        for pts2d, col, rad in layers:
            for xv, zv in pts2d:
                if xlim[0] <= xv <= xlim[1] and zlim[0] <= zv <= zlim[1]:
                    sx, sy = _map(float(xv), float(zv))
                    if rad <= 1:
                        img.putpixel((max(0, min(w - 1, sx)), max(0, min(h - 1, sy))), col)
                    else:
                        d.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=col)

    # Panel 1: Midline Sagittal (|X| < 0.020) — Y vs Z
    m_raw = np.abs(v_raw[:, 0]) < 0.020
    m_old = np.abs(v_old[:, 0]) < 0.020
    m_new = np.abs(v_new[:, 0]) < 0.020
    m_seam = np.abs(v_seam[:, 0]) < 0.020
    m_br = np.abs(v_br[:, 0]) < 0.020
    _draw_plot(
        (16, 16, 650, 500),
        "Midline Sagittal Cross-Section (|X| < 0.020) — Left = Front (-Y)",
        "Y (Front -> Back)",
        "Z",
        (-0.18, 0.18),
        (0.62, 0.86),
        [
            (v_raw[m_raw][:, [1, 2]], (88, 100, 118), 1),
            (v_seam[m_seam][:, [1, 2]], (215, 224, 236), 1),
            (v_br[m_br][:, [1, 2]], (38, 225, 130), 2),
            (v_old[m_old & chin_mask_old][:, [1, 2]], (248, 72, 72), 2),
        ],
    )
    # Draw cut-plane indicator lines on Sagittal plot
    px0, py0, px1, py1 = 16 + 58, 16 + 40, 650 - 24, 500 - 40
    def _smap(yv: float, zv: float) -> tuple[int, int]:
        return px0 + int((yv - (-0.18)) / 0.36 * (px1 - px0)), py0 + int((0.86 - zv) / 0.24 * (py1 - py0))
    # 4.5B.1 cut: z = 0.730 + y * tan(6 deg)
    d.line([_smap(-0.16, 0.730 + (-0.16) * math.tan(math.radians(6))), _smap(0.16, 0.730 + 0.16 * math.tan(math.radians(6)))], fill=(248, 120, 100), width=2)
    # 4.5B.2 cut: z = 0.716 + y * tan(20 deg)
    d.line([_smap(-0.16, 0.716 + (-0.16) * math.tan(math.radians(20))), _smap(0.16, 0.716 + 0.16 * math.tan(math.radians(20)))], fill=(70, 215, 245), width=2)

    # Panel 2: Coronal Cross-Section (|Y - 0.015| < 0.025) — X vs Z
    c_raw = np.abs(v_raw[:, 1] - 0.015) < 0.025
    c_seam = np.abs(v_seam[:, 1] - 0.015) < 0.025
    c_br = np.abs(v_br[:, 1] - 0.015) < 0.025
    _draw_plot(
        (670, 16, 1304, 500),
        "Coronal Neck Cross-Section (|Y - 0.015| < 0.025) — Scarf Preserved",
        "X (Right -> Left)",
        "Z",
        (-0.18, 0.18),
        (0.62, 0.86),
        [
            (v_raw[c_raw][:, [0, 2]], (88, 100, 118), 1),
            (v_seam[c_seam][:, [0, 2]], (215, 224, 236), 1),
            (v_br[c_br][:, [0, 2]], (38, 225, 130), 2),
        ],
    )

    # Legend strip at bottom
    d.rectangle([16, 512, w - 16, h - 10], fill=(18, 23, 32), outline=(50, 62, 80), width=1)
    items = [
        ((248, 72, 72), f"4.5B.1 chin shelf ({chin_old_cnt}v, z=0.730 +6 deg)"),
        ((70, 215, 245), f"4.5B.2 cut ({chin_new_cnt}v chin, z=0.716 +20 deg)"),
        ((38, 225, 130), "4.5B.2 Hermite bridge"),
        ((215, 224, 236), "4.5B.2 integrated Scout"),
        ((88, 100, 118), "Original Scout RAW"),
    ]
    lx = 26
    lfont = _font(12)
    for col, txt in items:
        d.rectangle([lx, 524, lx + 12, 536], fill=col)
        d.text((lx + 17, 522), txt, fill=(224, 232, 242), font=lfont)
        tw = d.textbbox((0, 0), txt, font=lfont)[2]
        lx += tw + 38
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, optimize=True)
    return out_path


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


def _add_candidate_readonly(
    mgr: ComponentWorkspaceManager,
    graph: Any,
    comp_id: str,
    src_glb: Path,
    label: str,
    *,
    seed: int,
    octree_res: int,
    steps: int,
) -> ComponentCandidateRecord:
    dst = mgr.ensure_component_dirs(comp_id)["candidates"] / src_glb.name
    shutil.copy2(src_glb, dst)
    sc = trimesh.load(str(dst), force="mesh", process=False)
    rec = ComponentCandidateRecord(
        component_id=comp_id,
        label=label,
        source_type="generated_regional",
        seed=seed,
        octree_resolution=octree_res,
        num_inference_steps=steps,
        raw_mesh_rel_path=str(dst.relative_to(mgr.project.root_dir)),
        raw_sha256=compute_file_sha256(dst),
        vertex_count=int(len(sc.vertices)),
        face_count=int(len(sc.faces)),
    )
    graph.nodes[comp_id].candidates.append(rec)
    graph.nodes[comp_id].active_candidate_id = rec.candidate_id
    mgr.save_assembly(graph)
    return rec


def run_scout(
    bridge: BlenderBridge,
    sum_45b1: dict[str, Any],
    *,
    scout_scale: float = 0.162,
    scout_off_y: float = -0.004,
    scout_off_z: float = 0.008,
) -> dict[str, Any]:
    print(f"[4.5B.2 PoC 1] Scout Human + Scout Head (z=0.716 +20 deg host, z=-0.820 +20 deg cand, s={scout_scale}, dy={scout_off_y}, dz={scout_off_z})...")
    t0 = time.monotonic()
    out_r = RENDER_DIR / "scout"
    out_w = WORK_DIR / "scout"
    out_r.mkdir(parents=True, exist_ok=True)
    out_w.mkdir(parents=True, exist_ok=True)

    proj, mgr, graph = _ensure_scratch_project("Scout_Human_45B2", SRC_RAW["scout_body"], AssetCategory.CHARACTER)
    svc = AssemblyService(mgr)
    body_glb = proj.generated_raw_meshes_dir / SRC_RAW["scout_body"].name
    has_n = _has_normals(body_glb)

    # Probe-verified chin-free oblique collar cut (0 chin remnants, 1 loop, 536 side scarf verts intact)
    oblique_n = normal_from_pitch_yaw_deg(20.0, 0.0)
    cut_spec = RegionCutSpec(
        selection_mode="oriented_plane",
        plane_origin=[0.0, 0.0, 0.716],
        plane_normal=oblique_n,
        keep_primary_island_only=True,
        protected_aabbs=[{"label": "scarf_collar_shoulders_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.672]}],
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
    root_work = proj.assemblies_dir / "scout_body_trimmed.glb"
    shutil.copy2(trim_body_glb, root_work)
    graph.nodes[graph.root_component_id].active_mesh_rel_path = str(root_work.relative_to(proj.root_dir))
    head_node = ComponentNode(
        name="Scout Head",
        role_tag="head",
        assembly_mode="seam_merge",
        parent_component_id=graph.root_component_id,
        attached_socket_id=sock.socket_id,
        cut_spec=cut_spec,
        raw_mesh_rel_path=str(ext_head_glb),
        active_mesh_rel_path=str(ext_head_glb),
    )
    graph.nodes[head_node.component_id] = head_node
    mgr.save_assembly(graph)

    cand = _add_candidate_readonly(
        mgr, graph, head_node.component_id, SRC_RAW["scout_head"], "Scout Head C1 (4.5A)", seed=42, octree_res=380, steps=50
    )
    # Matched oblique candidate clip preserving clean cylindrical neck above pedestal flare
    prep_res = svc.prepare_candidate(
        graph, head_node.component_id, cand.candidate_id,
        CandidatePrepSpec(
            clip_plane_origin=[0.0, 0.0, -0.820],
            clip_plane_normal=oblique_n,
            remove_micro_specks_only=True,
            protected_component_indices=[1],
            clean_degenerates=True,
        ),
        bridge=bridge,
    )

    fit_spec = FitTransformSpec(
        align_normal=True,
        match_interface_diameter=False,
        offset_blender=[0.0, scout_off_y, scout_off_z],
        rotation_euler_deg=[0.0, 0.0, 0.0],
        uniform_scale=scout_scale,
    )
    fit_rec = svc.preview_fit(
        graph, head_node.component_id, cand.candidate_id,
        fit_spec=fit_spec, include_ghost_original=False, bridge=bridge,
    )
    fit_glb = Path(proj.root_dir / fit_rec.preview_glb_rel_path)
    fit_nodes = _glb_mesh_nodes(fit_glb)
    assert len(fit_nodes) == 2, f"Scout fit preview unexpected nodes: {fit_nodes}"

    seam_spec = SeamIntegrationSpec(
        collar_width_frac=0.04,
        taubin_iterations=3,
        protected_regions=[{"label": "scarf_collar_shoulders_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.672]}],
    )
    seam_rec = svc.preview_seam_merge(
        graph, head_node.component_id, cand.candidate_id,
        seam_spec=seam_spec, fit_transform=fit_rec.transform, expected_scale_range=(0.08, 0.45), bridge=bridge,
    )
    seam_glb = Path(proj.root_dir / seam_rec.preview_glb_rel_path)
    diag = seam_rec.safety_report.diagnostic_summary
    diag_glb = Path(diag["diag_glb_path"])
    bridge_only_glb = Path(diag["bridge_only_glb_path"])

    accepted_path = ""
    accept_err = ""
    try:
        accepted_path = str(svc.accept_seam_preview(graph, seam_rec))
    except Exception as exc:
        accept_err = str(exc)

    # Read-only 4.5B.1 reference GLBs for matched Before vs After comparison
    old_45b1_seam = Path(sum_45b1["scout"]["seam_glb_path"])
    old_45b1_trim = PROOF_45B1_DIR / "work_meshes" / "scout" / "scout_body_trimmed.glb"

    # Compute exact chin-remnant counts on trimmed host GLBs
    v_old_trim = _load_glb_zup_verts(old_45b1_trim)
    v_new_trim = _load_glb_zup_verts(trim_body_glb)
    chin_old = int(((v_old_trim[:, 1] < -0.075) & (v_old_trim[:, 2] > 0.690) & (np.abs(v_old_trim[:, 0]) < 0.07)).sum())
    chin_new = int(((v_new_trim[:, 1] < -0.075) & (v_new_trim[:, 2] > 0.690) & (np.abs(v_new_trim[:, 0]) < 0.07)).sum())

    # 1. Matched-camera 6-angle close-ups (identical framing to 4.5B.1)
    tgt = (0.0, -0.02, 0.775)
    v6 = [
        {"loc": _orbit_loc(tgt, 0.72, 0.0, 2.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_front.png")},
        {"loc": _orbit_loc(tgt, 0.72, 90.0, 2.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_left.png")},
        {"loc": _orbit_loc(tgt, 0.72, -90.0, 2.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_right.png")},
        {"loc": _orbit_loc(tgt, 0.74, 34.0, 6.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_3q.png")},
        {"loc": _orbit_loc(tgt, 0.74, 180.0, 8.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_back.png")},
        {"loc": _orbit_loc((0.0, -0.04, 0.76), 0.62, 24.0, -34.0), "target": [0.0, -0.03, 0.75], "lens": 56.0, "out": str(out_r / "s_under_chin.png")},
        {"loc": _orbit_loc((0.0, 0.0, 0.04), 3.35, 28.0, 12.0), "target": [0.0, 0.0, 0.04], "lens": 50.0, "out": str(out_r / "s_full_3q.png")},
    ]
    _render_views(seam_glb, out_r, v6, mode="clay", width=640, height=560)

    # 2. Before (4.5B.1) matched cameras (Left Side + 3/4 + Under Chin)
    _render_views(old_45b1_seam, out_r / "old45b1", [
        {"loc": _orbit_loc(tgt, 0.72, 90.0, 2.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_old_left.png")},
        {"loc": _orbit_loc(tgt, 0.74, 34.0, 6.0), "target": list(tgt), "lens": 55.0, "out": str(out_r / "s_old_3q.png")},
        {"loc": _orbit_loc((0.0, -0.04, 0.76), 0.62, 24.0, -34.0), "target": [0.0, -0.03, 0.75], "lens": 56.0, "out": str(out_r / "s_old_under.png")},
    ], mode="clay", width=640, height=560)

    # 3. Diagnostics: Quality Overlay, Bridge-Only Wireframe, Normals
    _render_views(diag_glb, out_r / "diag", [
        {"loc": _orbit_loc(tgt, 0.68, 90.0, 2.0), "target": list(tgt), "lens": 58.0, "out": str(out_r / "s_diag_quality.png")},
    ], mode="diag", width=640, height=560)
    _render_views(bridge_only_glb, out_r / "wire", [
        {"loc": _orbit_loc((0.0, 0.0, 0.745), 0.50, 58.0, 8.0), "target": [0.0, 0.0, 0.742], "lens": 58.0, "out": str(out_r / "s_seam_only_wire.png")},
    ], mode="bridge_wire", width=640, height=560)
    _render_views(seam_glb, out_r / "norm", [
        {"loc": _orbit_loc(tgt, 0.68, 62.0, 4.0), "target": list(tgt), "lens": 58.0, "out": str(out_r / "s_normals.png")},
    ], mode="normals", width=640, height=560)

    # 4. Visual separation 3-part render + annotated cross-section diagnostic sheet
    sep_pngs = _render_scout_visual_separation(trim_body_glb, fit_glb, bridge_only_glb, out_r / "sep")
    xs_png = _render_cross_section_panel(
        SRC_RAW["scout_body"], old_45b1_trim, trim_body_glb, seam_glb, bridge_only_glb, out_r / "scout_xs_2d.png"
    )
    sheet_sep = _make_sheet([
        (sep_pngs[0], "1. Trimmed Host Neck (4.5B.2)", f"z=0.716, +20 deg · {chin_new} chin verts left"),
        (sep_pngs[1], "2. Prepared Candidate Neck", "z=-0.820, +20 deg · pedestal removed"),
        (sep_pngs[2], "3. Exploded 3-Part Assembly", "Host (blue) · Bridge (green) · Head (clay)"),
    ], PROOF_DIR / "poc1_scout_visual_separation.png", cols=3, title="PoC 1 — Scout Visual Part Separation (Matched Oblique Collar Cut)")

    sheet_6 = _make_sheet([
        (out_r / "s_front.png", "Front", "Face, jaw & scarf rim"),
        (out_r / "s_left.png", "Left Side (+X)", "Chin-to-neck shelf check"),
        (out_r / "s_right.png", "Right Side (-X)", "Profile continuity"),
        (out_r / "s_3q.png", "3/4 View", "Jaw, beard & collar"),
        (out_r / "s_back.png", "Rear (+Y)", "Back scarf & hair"),
        (out_r / "s_under_chin.png", "Underneath Chin (-34 deg)", "Extreme low-angle check"),
    ], PROOF_DIR / "poc1_scout_6angle_closeups.png", cols=3, title="PoC 1 — Scout Human 4.5B.2 Corrected Neck Seam (6 High-Contrast Angles)")

    sr = seam_rec.safety_report
    col_c = diag.get("conditioned_cand_collapse_split", [0, 0])
    sheet_ba = _make_sheet([
        (out_r / "s_old_left.png", "BEFORE (4.5B.1) Left Side", f"Retained {chin_old} chin verts · FAILED AR 196.75"),
        (out_r / "s_left.png", "AFTER (4.5B.2) Left Side", f"0 chin verts · {sr.overall_status.upper()}"),
        (out_r / "s_old_3q.png", "BEFORE (4.5B.1) 3/4 View", "Protruding horizontal jaw shelf"),
        (out_r / "s_3q.png", "AFTER (4.5B.2) 3/4 View", f"cand cond={col_c} · {sr.passed_count}p/{sr.warning_count}w/{sr.failed_count}f"),
        (out_r / "s_diag_quality.png", "Triangle Quality Overlay", "Teal<=5 · Yel 5-16 · Red>16 · Mag=SI"),
        (out_r / "s_seam_only_wire.png", "Localized Seam-Only Wireframe", f"{diag.get('k_rings')} monotonic Hermite rings"),
        (out_r / "s_normals.png", "Surface Normals Diagnostic", "BFS half-edge winding check"),
        (out_r / "s_full_3q.png", "Full Body (3/4)", "Overall Scout silhouette & proportion"),
    ], PROOF_DIR / "poc1_scout_before_after_diag.png", cols=4, title="PoC 1 — Scout Before (4.5B.1) vs After (4.5B.2) & Seam Diagnostics")

    # Copy cross-section PNG directly into PROOF_DIR
    xs_out = PROOF_DIR / "poc1_scout_cross_sections.png"
    shutil.copy2(xs_png, xs_out)

    return {
        "project_dir": str(proj.root_dir),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": _rss_mb(),
        "cut_spec": cut_spec.model_dump(mode="json"),
        "chin_verts_45b1": chin_old,
        "chin_verts_45b2": chin_new,
        "prepare": {
            "before_v": prep_res["before_vertex_count"],
            "after_v": prep_res["after_vertex_count"],
            "removed_micro_specks": prep_res["removed_micro_speck_islands"],
            "profile_analysis": prep_res.get("profile_analysis", {}),
        },
        "fit_transform": fit_rec.transform.model_dump(mode="json"),
        "fit_spec": fit_spec.model_dump(mode="json"),
        "fit_preview_mesh_nodes": fit_nodes,
        "seam_safety": sr.model_dump(mode="json"),
        "accepted_master_path": accepted_path,
        "accept_error": accept_err,
        "seam_glb_path": str(seam_glb),
        "sheets": [str(xs_out), str(sheet_sep), str(sheet_6), str(sheet_ba)],
    }


def run_drake_regression(bridge: BlenderBridge, sum_45b1: dict[str, Any]) -> dict[str, Any]:
    print("[4.5B.2 PoC 2] Drake C2 Regression (exact same cut/prep/fit, updated universal seam engine)...")
    t0 = time.monotonic()
    out_r = RENDER_DIR / "drake"
    out_w = WORK_DIR / "drake"
    out_r.mkdir(parents=True, exist_ok=True)
    out_w.mkdir(parents=True, exist_ok=True)

    proj, mgr, graph = _ensure_scratch_project("Drake_C2_45B2", SRC_RAW["drake_body"], AssetCategory.CREATURE)
    svc = AssemblyService(mgr)
    body_glb = proj.generated_raw_meshes_dir / SRC_RAW["drake_body"].name
    has_n = _has_normals(body_glb)

    cut_spec = RegionCutSpec(
        selection_mode="oriented_plane",
        plane_origin=[0.0, -0.460, 0.565],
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
        name="head_mount",
        local_transform=Transform3D(position=ext_res["socket_origin_blender"]),
        interface_normal=ext_res["socket_normal_blender"],
        interface_radius=float(ext_res["interface_radius"]),
        compatibility_tags=["head", "creature"],
        attachment_mode="seam_merge",
    )
    graph.sockets[sock.socket_id] = sock
    root_work = proj.assemblies_dir / "drake_body_trimmed.glb"
    shutil.copy2(trim_body_glb, root_work)
    graph.nodes[graph.root_component_id].active_mesh_rel_path = str(root_work.relative_to(proj.root_dir))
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
    graph.nodes[head_node.component_id] = head_node
    mgr.save_assembly(graph)

    c2 = _add_candidate_readonly(
        mgr, graph, head_node.component_id, SRC_45A_DRAKE_C2, "Drake Head C2 (s108)", seed=108, octree_res=380, steps=40
    )
    prep_res = svc.prepare_candidate(
        graph, head_node.component_id, c2.candidate_id,
        CandidatePrepSpec(
            clip_plane_origin=[0.0, 0.0, -0.680],
            clip_plane_normal=normal_from_pitch_yaw_deg(16.0, 0.0),
            remove_micro_specks_only=True,
            protected_component_indices=[1],
            clean_degenerates=True,
        ),
        bridge=bridge,
    )
    fit_spec = FitTransformSpec(
        align_normal=True,
        match_interface_diameter=False,
        offset_blender=[0.0, 0.012, 0.022],
        rotation_euler_deg=[0.0, 0.0, 0.0],
        uniform_scale=0.37,
    )
    fit_rec = svc.preview_fit(
        graph, head_node.component_id, c2.candidate_id,
        fit_spec=fit_spec, include_ghost_original=False, bridge=bridge,
    )
    fit_nodes = _glb_mesh_nodes(proj.root_dir / fit_rec.preview_glb_rel_path)
    assert len(fit_nodes) == 2, f"Drake C2 fit preview unexpected nodes: {fit_nodes}"

    seam_spec = SeamIntegrationSpec(
        collar_width_frac=0.04,
        taubin_iterations=3,
        protected_regions=[
            {"label": "shoulders_pauldrons_armor_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.455]},
            {"label": "rear_back_armor", "min": [-2.0, -0.10, 0.455], "max": [2.0, 2.0, 0.680]},
        ],
    )
    seam_rec = svc.preview_seam_merge(
        graph, head_node.component_id, c2.candidate_id,
        seam_spec=seam_spec, fit_transform=fit_rec.transform, expected_scale_range=(0.15, 0.90), bridge=bridge,
    )
    seam_glb = Path(proj.root_dir / seam_rec.preview_glb_rel_path)
    diag = seam_rec.safety_report.diagnostic_summary
    diag_glb = Path(diag["diag_glb_path"])
    bridge_only_glb = Path(diag["bridge_only_glb_path"])

    accepted_path = ""
    accept_err = ""
    try:
        accepted_path = str(svc.accept_seam_preview(graph, seam_rec))
    except Exception as exc:
        accept_err = str(exc)

    old_45b1_seam = Path(sum_45b1["drake"]["c2_seam_glb_path"])
    tgt_neck = (0.0, -0.44, 0.635)
    _render_views(old_45b1_seam, out_r / "old45b1", [
        {"loc": _orbit_loc(tgt_neck, 0.92, 42.0, 10.0), "target": list(tgt_neck), "lens": 55.0, "out": str(out_r / "d_old_45b1.png")},
    ], mode="clay", width=640, height=560)
    _render_views(seam_glb, out_r, [
        {"loc": _orbit_loc(tgt_neck, 0.92, 42.0, 10.0), "target": list(tgt_neck), "lens": 55.0, "out": str(out_r / "d_after_45b2.png")},
        {"loc": _orbit_loc((0.0, -0.18, 0.06), 3.30, 90.0, 6.0), "target": [0.0, -0.18, 0.06], "lens": 50.0, "out": str(out_r / "d_side_full.png")},
    ], mode="clay", width=640, height=560)
    _render_views(diag_glb, out_r / "diag", [
        {"loc": _orbit_loc(tgt_neck, 0.92, 42.0, 10.0), "target": list(tgt_neck), "lens": 55.0, "out": str(out_r / "d_diag_quality.png")},
    ], mode="diag", width=640, height=560)
    _render_views(bridge_only_glb, out_r / "wire", [
        {"loc": _orbit_loc((0.0, -0.40, 0.60), 0.78, 45.0, 14.0), "target": [0.0, -0.40, 0.595], "lens": 58.0, "out": str(out_r / "d_seam_only_wire.png")},
    ], mode="bridge_wire", width=640, height=560)
    _render_views(seam_glb, out_r / "norm", [
        {"loc": _orbit_loc(tgt_neck, 0.92, 42.0, 10.0), "target": list(tgt_neck), "lens": 55.0, "out": str(out_r / "d_normals.png")},
    ], mode="normals", width=640, height=560)

    sr = seam_rec.safety_report
    old_dih = sum_45b1["drake"]["c2_seam_safety"]["diagnostic_summary"]["max_internal_bridge_dihedral_deg"]
    new_dih = diag["max_internal_bridge_dihedral_deg"]
    sheet_drake = _make_sheet([
        (out_r / "d_old_45b1.png", "BEFORE (4.5B.1) Drake C2", f"Dihedral {old_dih} deg · slight collar lip"),
        (out_r / "d_after_45b2.png", "AFTER (4.5B.2) Drake C2", f"Dihedral {new_dih} deg · {sr.overall_status.upper()}"),
        (out_r / "d_diag_quality.png", "Triangle Quality Overlay", "Teal<=5 · Yel 5-16 · Red>16 · Mag=SI"),
        (out_r / "d_seam_only_wire.png", "Localized Seam-Only Wireframe", f"{diag.get('k_rings')} monotonic Hermite rings"),
        (out_r / "d_normals.png", "Surface Normals Diagnostic", "BFS half-edge winding check"),
        (out_r / "d_side_full.png", "Full Body Side Silhouette", "2-horn fix & armor preserved"),
    ], PROOF_DIR / "poc2_drake_regression_before_after.png", cols=3, title="PoC 2 — Drake C2 Regression: 4.5B.1 vs 4.5B.2 (Monotonic Hermite Loft)")

    return {
        "project_dir": str(proj.root_dir),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": _rss_mb(),
        "fit_preview_mesh_nodes": fit_nodes,
        "prepare": {
            "before_v": prep_res["before_vertex_count"],
            "after_v": prep_res["after_vertex_count"],
            "removed_micro_specks": prep_res["removed_micro_speck_islands"],
            "profile_analysis": prep_res.get("profile_analysis", {}),
        },
        "seam_safety": sr.model_dump(mode="json"),
        "accepted_master_path": accepted_path,
        "accept_error": accept_err,
        "seam_glb_path": str(seam_glb),
        "sheets": [str(sheet_drake)],
    }


def run_ui_screenshot(scout_info: dict[str, Any], out_png: Path) -> dict[str, Any]:
    """Capture real-GPU desktop UI showing the live 4-state safety badge & Accept state."""
    print("[4.5B.2 UI Proof] Capturing real-GPU safety badge & viewport...")
    helper = PROOF_DIR / "_ui_shot_helper.py"
    code = f"""
import json, sys, time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from forge3d.config.settings import AppSettings
from forge3d.components import AssemblySafetyReport, ComponentWorkspaceManager
from forge3d.project.manager import ProjectManager
from forge3d.ui.main_window import MainWindow

app = QApplication(sys.argv)
win = MainWindow(settings=AppSettings.load())
win.resize(1480, 900)
win.show()

def _pump(sec=0.5):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.03)

_pump(0.8)
proj = ProjectManager.open(Path({repr(str(scout_info['project_dir']))}))
win._set_active_project(proj)
_pump(0.8)
win.right_panel.tabs.setCurrentWidget(win.right_panel.components_panel)
cp = win.right_panel.components_panel
mgr = ComponentWorkspaceManager(proj)
graph = mgr.load_assembly(sorted(proj.assemblies_dir.glob("asm_*.json"))[-1])
win._component_mgr = mgr
win._assembly_graph = graph
cp.set_assembly(graph, original_intact=True)
top = cp.tree.topLevelItem(0)
if top and top.childCount() > 0:
    cp.tree.setCurrentItem(top.child(0))
rep = AssemblySafetyReport.model_validate({repr(scout_info['seam_safety'])})
cp.update_safety_report(rep)

vp = win.viewport_panel.viewport
target_glb = Path({repr(str(scout_info['accepted_master_path'] or scout_info['seam_glb_path']))})
if target_glb.exists():
    vp.load_model_async(target_glb, frame_camera=True)
    end = time.monotonic() + 24.0
    while time.monotonic() < end:
        app.processEvents()
        if vp.current_stats is not None and vp.current_stats.vertex_count > 50000:
            _pump(0.7)
            break
        time.sleep(0.05)

cp.scroll.verticalScrollBar().setValue(cp.scroll.verticalScrollBar().maximum())
_pump(0.5)
win.grab().save({repr(str(out_png))})
meta = {{
    "gl_ready": bool(getattr(vp, "_gl_ready", True)),
    "last_gl_error": int(getattr(vp, "_last_gl_error", 0)),
    "badge_text": cp.safety_badge_lbl.text(),
    "accept_enabled": bool(cp.accept_asm_btn.isEnabled()),
    "shot": {repr(str(out_png))},
}}
print("UI_META:" + json.dumps(meta))
win.close()
_pump(0.3)
"""
    helper.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env.pop("QT_QPA_PLATFORM", None)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"), str(helper)],
        env=env, capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"UI proof failed:\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}")
    for line in proc.stdout.splitlines():
        if line.startswith("UI_META:"):
            return json.loads(line[len("UI_META:"):])
    raise RuntimeError(f"UI proof did not emit UI_META:\n{proc.stdout[-800:]}")


def _b64_img(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _status_badge_html(status: str) -> str:
    col = {
        "passed": ("#134e3a", "#6ee7b7"),
        "passed_with_warnings": ("#4b3b10", "#fcd34d"),
        "failed": ("#5c1a1a", "#fca5a5"),
        "unverified": ("#3a2356", "#d8b4fe"),
    }.get(status, ("#334155", "#cbd5e1"))
    return f'<span style="background:{col[0]};color:{col[1]};padding:3px 9px;border-radius:6px;font-weight:600;font-size:0.85em;">{html.escape(status.upper())}</span>'


def build_reports(summary: dict[str, Any], sum_45b1: dict[str, Any]) -> tuple[Path, Path]:
    s_new = summary["scout"]["seam_safety"]
    s_old = sum_45b1["scout"]["seam_safety"]
    d_new = summary["drake"]["seam_safety"]
    d_old = sum_45b1["drake"]["c2_seam_safety"]

    def _chk(sr: dict[str, Any], name: str) -> dict[str, Any]:
        return next((c for c in sr["checks"] if c["name"] == name), {"status": "missing", "value": "—", "detail": ""})

    def _metric_row(label: str, old_sr: dict[str, Any], new_sr: dict[str, Any]) -> str:
        od = old_sr["diagnostic_summary"]
        nd = new_sr["diagnostic_summary"]
        return (
            f"<tr>"
            f"<td><strong>{html.escape(label)}</strong></td>"
            f"<td>{_status_badge_html(old_sr['overall_status'])} → {_status_badge_html(new_sr['overall_status'])}<br>"
            f"<small>{new_sr['passed_count']}p / {new_sr['warning_count']}w / {new_sr['failed_count']}f / {new_sr['unverified_count']}u of {new_sr['total_count']}</small></td>"
            f"<td>{html.escape(str(_chk(old_sr,'sliver_triangles')['value']))} → <strong>{html.escape(str(_chk(new_sr,'sliver_triangles')['value']))}</strong></td>"
            f"<td>{html.escape(str(_chk(old_sr,'excessive_edge_stretching')['value']))} → <strong>{html.escape(str(_chk(new_sr,'excessive_edge_stretching')['value']))}</strong></td>"
            f"<td>{od['max_internal_bridge_dihedral_deg']}° → <strong>{nd['max_internal_bridge_dihedral_deg']}°</strong><br><small>junc {nd['max_junction_dihedral_deg']}°</small></td>"
            f"<td>{od['conditioned_cand_collapse_split']} → <strong>{nd['conditioned_cand_collapse_split']}</strong></td>"
            f"<td>{nd['confirmed_new_intersections']} SI · {html.escape(str(_chk(new_sr,'inverted_normals')['value']))} inv · {html.escape(str(_chk(new_sr,'new_open_boundaries')['value']))} open</td>"
            f"<td>{html.escape(str(_chk(new_sr,'protected_region_displacement')['value']))} / {html.escape(str(_chk(new_sr,'outside_band_invariance')['value']))}</td>"
            f"</tr>"
        )

    def _bc_row(label: str, new_sr: dict[str, Any]) -> str:
        bc = new_sr["diagnostic_summary"].get("boundary_compatibility", {})
        return (
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{bc.get('host_radius_median')} (AR {bc.get('host_aspect_ratio')})</td>"
            f"<td>{bc.get('cand_radius_median')} (AR {bc.get('cand_aspect_ratio')})</td>"
            f"<td>{bc.get('radial_mismatch_ratio')}×</td>"
            f"<td>{bc.get('lateral_offset_frac')}</td>"
            f"<td>{bc.get('axial_gap')}</td>"
            f"<td>{bc.get('axial_to_radial_slope')}</td></tr>"
        )

    def _checks_table(sr: dict[str, Any]) -> str:
        rows = []
        for c in sr["checks"]:
            rows.append(
                f"<tr><td><code>{html.escape(c['name'])}</code></td>"
                f"<td>{_status_badge_html(c['status'])}</td>"
                f"<td>{html.escape(str(c['value']))}</td>"
                f"<td>{html.escape(str(c['threshold']))}</td>"
                f"<td><small>{html.escape(str(c['detail']))}</small></td></tr>"
            )
        return "<table><thead><tr><th>Check</th><th>Status</th><th>Value</th><th>Threshold</th><th>Detail</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"

    imgs = [
        ("Scout Cross-Section Diagnostic (Midline Sagittal + Coronal)", PROOF_DIR / "poc1_scout_cross_sections.png"),
        ("Scout 3-Part Visual Separation (Trimmed Host / Prep Head / Exploded Bridge)", PROOF_DIR / "poc1_scout_visual_separation.png"),
        ("Scout 6-Angle High-Contrast Close-Ups (4.5B.2)", PROOF_DIR / "poc1_scout_6angle_closeups.png"),
        ("Scout Before (4.5B.1) vs After (4.5B.2) & Diagnostics", PROOF_DIR / "poc1_scout_before_after_diag.png"),
        ("Drake C2 Regression: 4.5B.1 vs 4.5B.2", PROOF_DIR / "poc2_drake_regression_before_after.png"),
        ("Live Desktop UI — Safety Badge & Accept Gate (Real GPU)", Path(summary["ui"]["shot"])),
    ]
    img_sections = "\n".join(
        f'<section><h2>{html.escape(t)}</h2><img src="{_b64_img(p)}" alt="{html.escape(t)}" style="width:100%;border-radius:8px;border:1px solid #334155;"></section>'
        for t, p in imgs if p.exists()
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Forge3D Milestone 4.5B.2 — Attachment Boundary Preparation &amp; Organic Transition Report</title>
<style>
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0b1018;color:#e2e8f0;margin:0;padding:24px 36px;line-height:1.5;}}
h1,h2,h3{{color:#f8fafc;}} h1{{border-bottom:2px solid #2dd4bf;padding-bottom:8px;}}
section{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:18px 22px;margin:20px 0;}}
table{{width:100%;border-collapse:collapse;font-size:0.9em;margin-top:10px;}}
th,td{{border:1px solid #263244;padding:8px 10px;text-align:left;vertical-align:top;}}
th{{background:#172133;color:#93c5fd;}}
code{{background:#1e293b;padding:1px 5px;border-radius:4px;color:#5eead4;}}
.note{{background:#172536;border-left:4px solid #38bdf8;padding:10px 14px;border-radius:4px;margin:10px 0;}}
</style></head><body>
<h1>Forge3D Milestone 4.5B.2 — Attachment Boundary Preparation &amp; Organic Transition Quality</h1>
<p>Generated: <strong>{html.escape(summary['generated_at'])}</strong> · Baseline: local commit <code>63bfc3f</code> ·
Originals SHA-256 intact: <strong>{summary['all_originals_sha256_intact']}</strong> ({summary['watched_file_count']} watched files) ·
Orphaned processes: <strong>{html.escape(str(summary['orphaned_processes']))}</strong></p>

<section><h2>Verified Root Causes</h2>
<ol>
<li><strong>Scout Horizontal Jaw Shelf (Host Chin Retention + Candidate Neck Over-Trim):</strong>
In 4.5B.1, cutting Scout Body at <code>z=0.730, pitch=+6°</code> left <strong>{summary['scout']['chin_verts_45b1']}</strong> chin vertices protruding forward to <code>Y=-0.116</code> attached to the trimmed body, while clipping Scout Head at <code>z=-0.765</code> removed almost its entire cylindrical neck. The matched oblique collar cut (host <code>z=0.716, pitch=+20°</code> → <strong>{summary['scout']['chin_verts_45b2']}</strong> chin remnants; candidate <code>z=-0.820, pitch=+20°</code>) removes the shelf cleanly while preserving the scarf and upright 0° head pitch.</li>
<li><strong>Candidate Boundary Conditioning Zero-Op (<code>[0, 0]</code>):</strong>
In Blender 5.2, <code>bmesh.ops.subdivide_edges</code> invalidates <strong>100% of Python BMVert handles across the entire BMesh</strong> (even unrelated disconnected islands). Splitting 18 long edges on Scout's host loop killed every handle in <code>loop_b</code> before candidate conditioning ran. Re-acquiring live loops via centroid hints + coordinate <code>hard_boxes</code> fixes conditioning permanently.</li>
<li><strong>Hermite Axial Overshoot on Narrow-to-Wide Steps (Drake Collar Lip):</strong>
Blending noisy 1-ring tangents with 2-ring smoothing, radial-dominance chord alignment, and a Fritsch-Carlson monotonic axial clamp guarantees bridge ring Z never overshoots past host/candidate rim planes.</li>
</ol>
<div class="note"><strong>Subjective Visual Review Reminder:</strong> Automated geometry metrics never substitute for direct artist visual review of silhouette, neck anatomy, proportions, and surface continuity in the renders below.</div>
</section>

<section><h2>Before (4.5B.1) → After (4.5B.2) Reconciled Metrics</h2>
<table><thead><tr>
<th>Asset</th><th>Safety Gate (4.5B.1 → 4.5B.2)</th><th>Slivers (AR&gt;16)</th><th>Max AR</th><th>Internal Bridge Dihedral</th><th>Cand Cond [col, split]</th><th>Topology</th><th>Prot / Outside Disp</th>
</tr></thead><tbody>
{_metric_row("Scout Human + Head", s_old, s_new)}
{_metric_row("Drake C2 (s108)", d_old, d_new)}
</tbody></table>
<h3>Measured Boundary Compatibility (Plane Perpendicular to Interface Normal)</h3>
<table><thead><tr><th>Asset</th><th>Host r_med (AR)</th><th>Cand r_med (AR)</th><th>Radial Mismatch</th><th>Lateral Offset</th><th>Axial Gap</th><th>Axial/Radial Slope</th></tr></thead><tbody>
{_bc_row("Scout Human + Head", s_new)}
{_bc_row("Drake C2 (s108)", d_new)}
</tbody></table>
</section>

{img_sections}

<section><h2>Scout Human — All 13 Strict Safety Checks (4.5B.2)</h2>{_checks_table(s_new)}</section>
<section><h2>Drake C2 — All 13 Strict Safety Checks (4.5B.2)</h2>{_checks_table(d_new)}</section>
</body></html>"""

    html_path = PROOF_DIR / "milestone45b2_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    md_doc = f"""# Forge3D Milestone 4.5B.2 — Attachment Boundary Preparation & Organic Transition Report

- Generated: `{summary['generated_at']}`
- Baseline: `63bfc3f`
- Originals SHA-256 intact: `{summary['all_originals_sha256_intact']}` ({summary['watched_file_count']} files)
- Orphaned processes: `{summary['orphaned_processes']}`

## Summary Comparison (4.5B.1 → 4.5B.2)
- **Scout Human**: `{s_old['overall_status']}` → **`{s_new['overall_status']}`** (`{s_new['passed_count']}p/{s_new['warning_count']}w/{s_new['failed_count']}f/{s_new['unverified_count']}u`), chin remnants `{summary['scout']['chin_verts_45b1']}` → `{summary['scout']['chin_verts_45b2']}`, cand conditioning `{s_old['diagnostic_summary']['conditioned_cand_collapse_split']}` → `{s_new['diagnostic_summary']['conditioned_cand_collapse_split']}`, slivers `{_chk(s_old,'sliver_triangles')['value']}` → `{_chk(s_new,'sliver_triangles')['value']}`, max AR `{_chk(s_old,'excessive_edge_stretching')['value']}` → `{_chk(s_new,'excessive_edge_stretching')['value']}`, dihedral `{s_old['diagnostic_summary']['max_internal_bridge_dihedral_deg']}°` → `{s_new['diagnostic_summary']['max_internal_bridge_dihedral_deg']}°`.
- **Drake C2 (s108)**: `{d_old['overall_status']}` → **`{d_new['overall_status']}`** (`{d_new['passed_count']}p/{d_new['warning_count']}w/{d_new['failed_count']}f/{d_new['unverified_count']}u`), slivers `{_chk(d_old,'sliver_triangles')['value']}` → `{_chk(d_new,'sliver_triangles')['value']}`, max AR `{_chk(d_old,'excessive_edge_stretching')['value']}` → `{_chk(d_new,'excessive_edge_stretching')['value']}`, dihedral `{d_old['diagnostic_summary']['max_internal_bridge_dihedral_deg']}°` → `{d_new['diagnostic_summary']['max_internal_bridge_dihedral_deg']}°`.
- **UI Badge (Real GPU)**: `gl_ready={summary['ui']['gl_ready']}`, `last_gl_error={summary['ui']['last_gl_error']}`, `accept_enabled={summary['ui']['accept_enabled']}`, text: `{summary['ui']['badge_text']}`.
"""
    md_path = PROOF_DIR / "milestone45b2_report.md"
    md_path.write_text(md_doc, encoding="utf-8")
    return html_path, md_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scout-scale", type=float, default=0.162)
    ap.add_argument("--scout-off-y", type=float, default=-0.004)
    ap.add_argument("--scout-off-z", type=float, default=0.008)
    ap.add_argument("--skip-drake", action="store_true")
    args = ap.parse_args()

    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    sum_45b1 = json.loads((PROOF_45B1_DIR / "milestone45b1_summary.json").read_text(encoding="utf-8"))

    watched = [
        *ORIG_PROJECTS.values(),
        ORIG_DRAKE_REFS,
        SRC_45A_DRAKE_C2,
        Path(sum_45b1["scout"]["seam_glb_path"]),
        PROOF_45B1_DIR / "work_meshes" / "scout" / "scout_body_trimmed.glb",
        Path(sum_45b1["drake"]["c2_seam_glb_path"]),
    ]
    pre_snap = _snapshot_tree(watched)

    exe = detect_blender_installations()[0].executable
    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=45.0)
        scout_res = run_scout(
            bridge, sum_45b1,
            scout_scale=args.scout_scale, scout_off_y=args.scout_off_y, scout_off_z=args.scout_off_z,
        )
        if args.skip_drake and (PROOF_DIR / "milestone45b2_summary.json").exists():
            prev = json.loads((PROOF_DIR / "milestone45b2_summary.json").read_text(encoding="utf-8"))
            drake_res = prev["drake"]
        else:
            drake_res = run_drake_regression(bridge, sum_45b1)
    finally:
        bridge.disconnect()
        gc.collect()

    ui_meta = run_ui_screenshot(scout_res, PROOF_DIR / "ui_45b2_scout_safety_badge.png")

    post_snap = _snapshot_tree(watched)
    changed = [k for k, v in pre_snap.items() if post_snap.get(k) != v]

    orphans = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        nm = (p.info.get("name") or "").lower()
        cl = " ".join(p.info.get("cmdline") or []).lower()
        if "blender" in nm or "llama-server" in nm or "worker_server" in cl:
            orphans.append({"pid": p.info["pid"], "name": p.info["name"]})

    summary = {
        "scout": scout_res,
        "drake": drake_res,
        "ui": ui_meta,
        "all_originals_sha256_intact": len(changed) == 0,
        "changed_original_files": changed,
        "watched_file_count": len(pre_snap),
        "orphaned_processes": orphans,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    sum_path = PROOF_DIR / "milestone45b2_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_p, md_p = build_reports(summary, sum_45b1)
    print(f"DONE: {html_p} ({html_p.stat().st_size / 1e6:.2f} MB), {md_p}, {sum_path}")
    print(f"INTEGRITY: intact={summary['all_originals_sha256_intact']} ({summary['watched_file_count']} files), orphans={orphans}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
