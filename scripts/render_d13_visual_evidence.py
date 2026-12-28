"""Phase 4 Locked-Camera Visual Evidence Renderer for D13 Visual Quality Investigation.

Uses ONE strictly locked camera target, distance, yaw, pitch, lighting preset, exposure (1.18x),
and viewport resolution across ALL 3D variants so every comparison pixel is scientifically valid!

Produces 8 sheets under H:\\Forge3D\\Evaluation\\d13_visual_investigation\\sheets\\:
  1. sheet_01_master_8way_comparison.png (Ref | D12 | Current D13 | A Raw 640³ | B 70K | C Marigold 70K | D Proc | E Hybrid)
  2. sheet_02_polybudget_30k_70k_150k_raw.png (Raw 640³ | 150K | 70K | 30K — clay, wireframe & textured)
  3. sheet_03_closeups_stone_wood_roof.png (Full-res tight close-ups across Ref, D12, D13, B, C, E)
  4. sheet_04_closeups_bucket_rope_crank.png (Full-res tight close-ups across Ref, D12, D13, B, C, E)
  5. sheet_05_diagnostic_channels.png (Solid Clay | Wireframe | Normals | BaseColor | NormalMap | Final PBR)
  6. sheet_06_variant_e_isolated_and_empty_parent.png
  7. sheet_07_variant_e_linked_motion.png (0°/90°/180°/270° coaxial shaft+crank + bucket/rope motion)
  8. sheet_08_variant_e_godot_3x3.png (Godot 4.7.2 Vulkan Forward+ AgX Sky-IBL 3x3 inspection)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")
os.environ["FORGE3D_CONFIG_DIR"] = tempfile.mkdtemp(prefix="forge3d_render_inv_")

ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_visual_investigation")
SHEETS_DIR = EVAL_ROOT / "sheets"
SHOTS_DIR = EVAL_ROOT / "shots"
NEUTRAL_REFS = Path(r"H:\Forge3D\Evaluation\d13_production\neutral_test_u02_refs")
ORIG_D12_GLB = Path(r"H:\Forge3D\Projects\Test_U02\exports\Test_U02_wf_20261227_235627.glb")
CUR_D13_GLB = next(
    (p for p in Path(r"H:\Forge3D\Evaluation\d13_production\test_b_fresh\project_parent").rglob("exports/NeutralAsset_B01_wf_*.glb") if "source_highres" not in p.name),
    Path(""),
)
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

LOCKED_EXPOSURE = 1.18


def _shot(vp, out_p: Path, *, yaw: float, pitch: float, dist: float, target: list[float], mode: str = "material") -> Path:
    from PySide6.QtWidgets import QApplication

    vp.set_exposure(LOCKED_EXPOSURE)
    vp.set_shading_mode(mode)
    vp.camera.yaw_deg = yaw
    vp.camera.pitch_deg = pitch
    vp.camera.distance = dist
    vp.camera.target = list(target)
    vp.update()
    QApplication.processEvents()
    vp.repaint()
    QApplication.processEvents()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    vp.grabFramebuffer().save(str(out_p))
    return out_p


def _grid_sheet(items: list[tuple[Path | Image.Image, str]], out_p: Path, *, cols: int, tw: int = 640, th: int = 400, title: str = "") -> None:
    valid = []
    for src, lbl in items:
        if isinstance(src, Image.Image):
            valid.append((src.convert("RGB"), lbl))
        elif Path(src).exists():
            valid.append((Image.open(src).convert("RGB"), lbl))
    if not valid:
        return
    header = 38 if title else 0
    rows = (len(valid) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, header + rows * (th + 28)), (18, 20, 24))
    dr = ImageDraw.Draw(sheet)
    if title:
        dr.text((14, 11), title, fill=(245, 248, 252))
    for i, (im, lbl) in enumerate(valid):
        r, c = divmod(i, cols)
        y0 = header + r * (th + 28)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (c * tw, y0 + 28))
        dr.text((c * tw + 10, y0 + 7), lbl, fill=(225, 232, 240))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_p))
    print(f"  [Sheet] {out_p.name} ({sheet.size[0]}x{sheet.size[1]})")


def _crop_rel(img_p: Path, box_norm: tuple[float, float, float, float]) -> Image.Image:
    im = Image.open(img_p).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = int(box_norm[0] * w), int(box_norm[1] * h), int(box_norm[2] * w), int(box_norm[3] * h)
    return im.crop((max(0, x0), max(0, y0), min(w, x1), min(h, y1)))


def _img_diff_pct(a_p: Path, b_p: Path) -> float:
    a = np.asarray(Image.open(a_p).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(b_p).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        return 100.0
    return round(float(np.mean(np.mean(np.abs(a - b), axis=2) > 8.0) * 100.0), 2)


def main() -> int:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads((EVAL_ROOT / "investigation_manifest.json").read_text(encoding="utf-8"))
    arts = man["artifacts"]

    from PySide6.QtWidgets import QApplication, QMessageBox
    from forge3d.components.assembly_graph import ComponentWorkspaceManager, resolve_component_glb_nodes
    from forge3d.components.fidelity_texturing import extract_glb_embedded_textures
    from forge3d.evaluation.inspection_sheet import generate_inspection_sheet
    from forge3d.project.manager import ProjectManager
    from forge3d.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        win = MainWindow()
        win.resize(1440, 900)
        win.show()
        QApplication.processEvents()
        vp = win.viewport_panel.viewport
        vp.shutdown_async_loaders()
        vp.set_show_pivots(False)
        vp.set_explode_factor(0.0)
        vp.set_submesh_visibility(None)
        vp.set_submesh_transforms(None)

        # Lock ONE canonical camera rig from Original D12 mesh bounds!
        vp.load_model(str(ORIG_D12_GLB))
        vp.frame_model()
        locked_target = list(vp.camera.target)
        locked_dist = float(vp.camera.distance)
        print(f"[Render] LOCKED RIG: target={locked_target}, dist={locked_dist:.3f}, exposure={LOCKED_EXPOSURE}")

        # Helper to pad reference front image on dark studio backdrop matching viewport tone
        ref_front_im = Image.open(NEUTRAL_REFS / "view_front.png").convert("RGB")
        ref_canvas = Image.new("RGB", (1440, 900), (24, 26, 30))
        scale = min(840.0 / ref_front_im.height, 840.0 / ref_front_im.width)
        rw, rh = int(ref_front_im.width * scale), int(ref_front_im.height * scale)
        ref_canvas.paste(ref_front_im.resize((rw, rh), Image.Resampling.LANCZOS), ((1440 - rw) // 2, (900 - rh) // 2))

        # ------------------------------------------------------------------
        # SHEET 01 — Master 8-Way Identical-Camera Comparison (3/4 + Front)
        # ------------------------------------------------------------------
        e_primary = arts.get("variant_e_hybrid_b70k", "")
        e_c70 = arts.get("variant_e_hybrid_c70k", "")
        e_b150 = arts.get("variant_e_hybrid_b150k", "")
        eight_models = [
            ("d12", "2. Original D12 (2-node, 70K)", ORIG_D12_GLB, "material"),
            ("d13", "3. Current D13 Proc (30s/380^3, 22K)", CUR_D13_GLB, "material"),
            ("a_raw", "4. Var A Raw 640^3 Clay (~4M)", Path(arts["variant_a_raw"]), "clay"),
            ("b70", "5. Var B Max AI Tex 70K (No Marigold)", Path(arts["variant_b_70k"]), "material"),
            ("c70", "6. Var C Marigold Tex 70K (L+A)", Path(arts["variant_c_70k"]), "material"),
            ("d70", "7. Var D Max Procedural (from 640^3)", Path(arts["variant_d_proc_70k"]), "material"),
            ("e_b70", "8. Var E Fidelity Hybrid (B-70K)", Path(e_primary), "material"),
            ("e_c70", "8b. Var E Fidelity Hybrid (C-70K)", Path(e_c70), "material"),
            ("e_b150", "8c. Var E Fidelity Hybrid (B-150K)", Path(e_b150), "material"),
        ]
        s1_3q: list[tuple[Path | Image.Image, str]] = [(ref_canvas, "1. Original Front Reference")]
        s1_fr: dict[str, Path] = {}
        for tag, lbl, gp, md in eight_models:
            if not gp.exists():
                continue
            print(f"  Rendering {tag} ({gp.name})...")
            vp.load_model(str(gp))
            p3q = _shot(vp, SHOTS_DIR / f"s1_{tag}_3q.png", yaw=35.0, pitch=18.0, dist=locked_dist, target=locked_target, mode=md)
            pfr = _shot(vp, SHOTS_DIR / f"s1_{tag}_front.png", yaw=0.0, pitch=6.0, dist=locked_dist, target=locked_target, mode=md)
            s1_fr[tag] = pfr
            if tag != "e_c70" and tag != "e_b150":
                s1_3q.append((p3q, lbl))
        _grid_sheet(s1_3q, SHEETS_DIR / "sheet_01_master_8way_comparison.png", cols=4, tw=640, th=400, title="D13 Visual Quality Investigation — Master 8-Way Locked-Camera Comparison (3/4 View, Exposure 1.18x)")

        # Bonus front-view comparison of B-70K vs C-70K vs E-B70K vs E-C70K vs E-B150K vs Ref
        _grid_sheet(
            [
                (ref_canvas, "Original Front Reference"),
                (s1_fr.get("d12", Path("")), "Original D12 (Front)"),
                (s1_fr.get("d13", Path("")), "Current D13 Proc (Front)"),
                (s1_fr.get("b70", Path("")), "Var B-70K No Marigold (Front)"),
                (s1_fr.get("c70", Path("")), "Var C-70K Marigold L+A (Front)"),
                (s1_fr.get("e_b70", Path("")), "Var E-B70K Hybrid (Front)"),
                (s1_fr.get("e_c70", Path("")), "Var E-C70K Hybrid+MG (Front)"),
                (s1_fr.get("e_b150", Path("")), "Var E-B150K Hybrid (Front)"),
            ],
            SHEETS_DIR / "sheet_01b_master_front_comparison.png",
            cols=4,
            tw=640,
            th=400,
            title="D13 Visual Quality Investigation — Front Ortho-Matched Comparison (Ref vs D12 vs D13 vs B/C/E)",
        )

        # ------------------------------------------------------------------
        # SHEET 02 — Poly Budget: Raw 640³ vs 150K vs 70K vs 30K
        # ------------------------------------------------------------------
        s2_items: list[tuple[Path | Image.Image, str]] = []
        for lbl, gp in [
            ("Raw 640^3 (~4M)", Path(arts["variant_a_raw"])),
            ("150K Proxy", Path(arts["variant_b_150k"])),
            ("70K Proxy", Path(arts["variant_b_70k"])),
            ("30K Proxy", Path(arts["variant_b_30k"])),
        ]:
            if not gp.exists():
                continue
            vp.load_model(str(gp))
            tag = lbl.lower().replace(" ", "_").replace("^", "").replace("(", "").replace(")", "").replace("~", "")
            pc = _shot(vp, SHOTS_DIR / f"s2_{tag}_clay.png", yaw=35.0, pitch=18.0, dist=locked_dist * 0.88, target=locked_target, mode="clay")
            s2_items.append((pc, f"{lbl} — Clay"))
        for lbl, gp in [
            ("150K Textured", Path(arts["variant_b_150k"])),
            ("70K Textured", Path(arts["variant_b_70k"])),
            ("30K Textured", Path(arts["variant_b_30k"])),
            ("70K Wireframe", Path(arts["variant_b_70k"])),
        ]:
            if not gp.exists():
                continue
            vp.load_model(str(gp))
            md = "wireframe" if "Wire" in lbl else "material"
            tag = lbl.lower().replace(" ", "_")
            pt = _shot(vp, SHOTS_DIR / f"s2_{tag}.png", yaw=35.0, pitch=18.0, dist=locked_dist * 0.88, target=locked_target, mode=md)
            s2_items.append((pt, lbl))
        _grid_sheet(s2_items, SHEETS_DIR / "sheet_02_polybudget_30k_70k_150k_raw.png", cols=4, tw=640, th=400, title="Phase 1 Poly-Budget Comparison — Raw 640^3 vs 150K vs 70K vs 30K")

        # ------------------------------------------------------------------
        # SHEETS 03 & 04 — Full-Resolution Tight Close-Ups (6 Regions)
        # ------------------------------------------------------------------
        cu_targets = [
            ("Ref", None),
            ("D12", ORIG_D12_GLB),
            ("D13_Proc", CUR_D13_GLB),
            ("VarB_70K", Path(arts["variant_b_70k"])),
            ("VarC_70K_MG", Path(arts["variant_c_70k"])),
            ("VarE_B70K", Path(e_primary)),
        ]
        # Compute locked close-up camera offsets relative to locked_target (front +Y-up in glTF!)
        tx, ty, tz = locked_target
        cu_specs_s3 = [
            ("Stone Base", 12.0, 8.0, locked_dist * 0.56, [tx, ty - 0.52, tz]),
            ("Wood Supports", 42.0, 12.0, locked_dist * 0.58, [tx + 0.35, ty + 0.05, tz]),
            ("Roof Shingles", 28.0, 26.0, locked_dist * 0.62, [tx, ty + 0.55, tz]),
        ]
        cu_specs_s4 = [
            ("Bucket", 8.0, 18.0, locked_dist * 0.44, [tx, ty - 0.14, tz]),
            ("Rope", 18.0, 8.0, locked_dist * 0.44, [tx, ty + 0.05, tz]),
            ("Crank & Brackets", 28.0, 10.0, locked_dist * 0.48, [tx + 0.58, ty + 0.02, tz]),
        ]
        ref_crops = {
            "Stone Base": (0.20, 0.58, 0.80, 0.96),
            "Wood Supports": (0.52, 0.32, 0.92, 0.72),
            "Roof Shingles": (0.18, 0.04, 0.82, 0.42),
            "Bucket": (0.34, 0.38, 0.66, 0.68),
            "Rope": (0.34, 0.28, 0.66, 0.56),
            "Crank & Brackets": (0.60, 0.28, 0.96, 0.68),
        }
        s3_items: list[tuple[Path | Image.Image, str]] = []
        s4_items: list[tuple[Path | Image.Image, str]] = []
        for cname, yaw, pitch, dist, tgt in cu_specs_s3:
            s3_items.append((_crop_rel(NEUTRAL_REFS / "view_front.png", ref_crops[cname]), f"{cname} — Ref"))
        for cname, yaw, pitch, dist, tgt in cu_specs_s4:
            s4_items.append((_crop_rel(NEUTRAL_REFS / "view_front.png", ref_crops[cname]), f"{cname} — Ref"))
        # Build row-major sheets (6 cols = Ref, D12, D13, B, C, E)
        s3_rows: list[tuple[Path | Image.Image, str]] = []
        s4_rows: list[tuple[Path | Image.Image, str]] = []
        loaded_cu_cache: dict[str, dict[str, Path]] = {}
        for mname, gp in cu_targets[1:]:
            vp.load_model(str(gp))
            loaded_cu_cache[mname] = {}
            for cname, yaw, pitch, dist, tgt in cu_specs_s3 + cu_specs_s4:
                fn = f"cu_{mname}_{cname.lower().replace(' ', '_').replace('&', 'and')}.png"
                loaded_cu_cache[mname][cname] = _shot(vp, SHOTS_DIR / fn, yaw=yaw, pitch=pitch, dist=dist, target=tgt, mode="material")
        for cname, *_ in cu_specs_s3:
            s3_rows.append((_crop_rel(NEUTRAL_REFS / "view_front.png", ref_crops[cname]), f"{cname}: Ref"))
            for mname, _ in cu_targets[1:]:
                s3_rows.append((loaded_cu_cache[mname][cname], f"{cname}: {mname}"))
        for cname, *_ in cu_specs_s4:
            s4_rows.append((_crop_rel(NEUTRAL_REFS / "view_front.png", ref_crops[cname]), f"{cname}: Ref"))
            for mname, _ in cu_targets[1:]:
                s4_rows.append((loaded_cu_cache[mname][cname], f"{cname}: {mname}"))
        _grid_sheet(s3_rows, SHEETS_DIR / "sheet_03_closeups_stone_wood_roof.png", cols=6, tw=440, th=340, title="Close-Ups: Stone Base / Wood Supports / Roof Shingles (Ref | D12 | D13 Proc | Var B-70K | Var C-70K MG | Var E-B70K)")
        _grid_sheet(s4_rows, SHEETS_DIR / "sheet_04_closeups_bucket_rope_crank.png", cols=6, tw=440, th=340, title="Close-Ups: Bucket / Rope / Crank & Brackets (Ref | D12 | D13 Proc | Var B-70K | Var C-70K MG | Var E-B70K)")

        # ------------------------------------------------------------------
        # SHEET 05 — Diagnostic Channels (B-70K, C-70K, E-B70K + Embedded Maps)
        # ------------------------------------------------------------------
        s5_items: list[tuple[Path | Image.Image, str]] = []
        for lbl, gp in [("B-70K (No MG)", Path(arts["variant_b_70k"])), ("C-70K (Marigold L+A)", Path(arts["variant_c_70k"])), ("E-B70K (Hybrid)", Path(e_primary))]:
            vp.load_model(str(gp))
            tag = lbl.split()[0].lower().replace("-", "_")
            s5_items.append((_shot(vp, SHOTS_DIR / f"s5_{tag}_clay.png", yaw=35.0, pitch=18.0, dist=locked_dist, target=locked_target, mode="clay"), f"{lbl} — Clay"))
            s5_items.append((_shot(vp, SHOTS_DIR / f"s5_{tag}_nrm.png", yaw=35.0, pitch=18.0, dist=locked_dist, target=locked_target, mode="normals"), f"{lbl} — World Normals"))
            texs = extract_glb_embedded_textures(gp)
            if "base_color" in texs:
                s5_items.append((Image.fromarray(texs["base_color"]), f"{lbl} — Base Color Atlas"))
            if "normal_tangent" in texs:
                s5_items.append((Image.fromarray(texs["normal_tangent"]), f"{lbl} — Tangent Normal Map"))
            if "orm" in texs:
                s5_items.append((Image.fromarray(texs["orm"]), f"{lbl} — ORM (R=AO G=Rough B=Met)"))
        _grid_sheet(s5_items, SHEETS_DIR / "sheet_05_diagnostic_channels.png", cols=5, tw=460, th=360, title="Phase 4 Diagnostic Channels: Clay | Normals | Base Color | Tangent Normal | ORM")

        # ------------------------------------------------------------------
        # SHEET 06 & 07 — Variant E Isolation, Empty Parent & Linked Motion
        # ------------------------------------------------------------------
        pm = ProjectManager.open(EVAL_ROOT / "project_parent" / "VisualInv_Neutral")
        asm_files = sorted((pm.root_dir / "assemblies").glob("*/assembly.json"), key=lambda p: p.stat().st_mtime)
        if not asm_files:
            asm_files = sorted((pm.root_dir / "assemblies").glob("*.json"), key=lambda p: p.stat().st_mtime)
        asm_graph = ComponentWorkspaceManager(pm).load_assembly(asm_files[-1]) if asm_files else None
        win._assembly_graph = asm_graph

        vp.load_model(str(e_primary))
        full_e_p = _shot(vp, SHOTS_DIR / "s6_e_full.png", yaw=35.0, pitch=18.0, dist=locked_dist, target=locked_target, mode="material")
        s6_items: list[tuple[Path | Image.Image, str]] = [(full_e_p, "Var E-B70K Full Assembled")]
        ep_p = Path(arts.get("variant_e_hybrid_b70k_empty_parent", ""))
        if ep_p.exists():
            vp.load_model(str(ep_p))
            s6_items.append((_shot(vp, SHOTS_DIR / "s6_e_empty_parent.png", yaw=35.0, pitch=18.0, dist=locked_dist, target=locked_target, mode="material"), "Clean Empty Parent (Static AI Preserved)"))
            vp.load_model(str(e_primary))
        vp.set_explode_factor(0.42)
        s6_items.append((_shot(vp, SHOTS_DIR / "s6_e_exploded.png", yaw=35.0, pitch=18.0, dist=locked_dist * 1.25, target=locked_target, mode="material"), "Exploded 42% (Sculpted AI Parts)"))
        vp.set_explode_factor(0.0)
        if asm_graph is not None:
            for cid, node in list(asm_graph.nodes.items())[:7]:
                owned = resolve_component_glb_nodes(asm_graph, cid, vp.submesh_names, include_descendants=False)
                if not owned:
                    continue
                vp.set_submesh_visibility(set(owned))
                ip = _shot(vp, SHOTS_DIR / f"s6_iso_{node.name.lower().replace(' ', '_')[:18]}.png", yaw=35.0, pitch=18.0, dist=locked_dist, target=locked_target, mode="material")
                df = _img_diff_pct(full_e_p, ip)
                s6_items.append((ip, f"{node.name} ({node.triangle_count:,}t, diff={df:.1f}%)"))
            vp.set_submesh_visibility(None)
        _grid_sheet(s6_items, SHEETS_DIR / "sheet_06_variant_e_isolated_and_empty_parent.png", cols=4, tw=560, th=360, title="Variant E (Fidelity-First Hybrid) — Isolation, Exploded & Clean Empty Parent")

        # Linked motion 0/90/180/270
        s7_items: list[tuple[Path | Image.Image, str]] = []
        for deg in (0, 90, 180, 270):
            win._on_articulation_preview_requested(deg / 360.0)
            mp = _shot(vp, SHOTS_DIR / f"s7_motion_{deg:03d}.png", yaw=22.0, pitch=14.0, dist=locked_dist * 0.95, target=locked_target, mode="material")
            s7_items.append((mp, f"Var E Shaft+Crank {deg} deg"))
        vp.set_submesh_transforms(None)
        _grid_sheet(s7_items, SHEETS_DIR / "sheet_07_variant_e_linked_motion.png", cols=4, tw=560, th=360, title="Variant E (Fidelity-First Hybrid) — Linked Coaxial Motion (0/90/180/270 deg)")
        win.close()

    # ------------------------------------------------------------------
    # SHEET 08 — Godot 4.7.2 Vulkan Forward+ 3x3 Inspection of Variant E
    # ------------------------------------------------------------------
    if GODOT_EXE.exists() and Path(e_primary).exists():
        generate_inspection_sheet(
            e_primary,
            SHEETS_DIR / "sheet_08_variant_e_godot_3x3.png",
            asset_name="Variant E — Fidelity-First Hybrid (B-70K from 640^3)",
            subtitle="Preserved Sculpted AI Geometry & 2K PBR | Clean Component Separation & Linked Motion",
            godot_exe=GODOT_EXE,
            tile_size=640,
        )
        print("  [Sheet] sheet_08_variant_e_godot_3x3.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
