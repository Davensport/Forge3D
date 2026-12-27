"""Unified evaluation harness extension for Milestone R2-A Drake V0-V4 blind & technical comparison.

Renders ALL successful candidates on 100% identical Blender `neutral_calibrated` and
Godot 4.7.2 Vulkan Forward+ AgX + Sky-IBL cameras, generating:
  - Blind comparison sheets (`H:\\Forge3D\\Evaluation\\<tag>\\blind\\*.png`) with zero tech labels
  - Separate labeled technical sheets (`technical\\*.png`)
  - Separate answer key + technical report (`technical\\blind_answer_key.json`, `R2_ANSWER_KEY_AND_TECHNICAL_REPORT.md`)
  - Standalone interactive blind Godot 4.7.2 showcase (`H:\\Forge3D\\GodotShowcase_R2\\`)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image, ImageDraw

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, build_r2_comparison_showcase
from forge3d.evaluation.harness import (
    EVAL_ROOT_DEFAULT,
    PROJECTS,
    _compute_masked_ssim,
    _find_ref,
    _load_font,
    _measure_calibration_spheres,
    _measure_foreground_brightness,
    _probe_vram_used_mb,
    _render_bl,
    _snapshot_immutable_hashes,
)
from forge3d.texturing.godot_smoke import render_godot_pbr_screenshots, run_godot_headless_import_smoke

DRAKE_PROJ = PROJECTS["drake"]
SHOWCASE_R2_DIR = Path(r"H:\Forge3D\GodotShowcase_R2")

VARIANT_SPECS = [
    ("V0", "Historical 5A.2.1 Baseline", DRAKE_PROJ / r"exports\phase5a2_1_v01\Drake_C2_70k_PBR_4K_v5a2_1.glb", DRAKE_PROJ / r"textures\phase5a2_1_v01\drake_70k_4k", 1.0, 0.0, 0.5),
    ("V1", "R1 Stylized Deterministic", DRAKE_PROJ / r"exports\r1_v01\Drake_C2_70k_PBR_4K_r1_v01.glb", DRAKE_PROJ / r"textures\r1_v01\drake_70k_4k", 0.82, 0.0, 0.44),
    ("V2", "Marigold-IID Lighting + Appearance", DRAKE_PROJ / r"exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V2.glb", DRAKE_PROJ / r"textures\r2_v01\V2_marigold", 0.82, 0.0, 0.44),
    ("V3", "MV-Adapter IG2MV SDXL (6-View)", DRAKE_PROJ / r"exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V3.glb", DRAKE_PROJ / r"textures\r2_v01\V3_mvadapter", 0.82, 0.0, 0.44),
    ("V4", "Hybrid (V2 Ref + V3 AI Fill)", DRAKE_PROJ / r"exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V4.glb", DRAKE_PROJ / r"textures\r2_v01\V4_hybrid", 0.82, 0.0, 0.44),
]


def build_blind_mapping(variant_ids: list[str], *, seed: int = 20261227) -> dict[str, str]:
    """Deterministically shuffle successful variant IDs onto blind labels 'Candidate A'..'E'."""
    rng = random.Random(int(seed))
    shuffled = list(variant_ids)
    rng.shuffle(shuffled)
    letters = "ABCDE"
    return {f"Candidate {letters[i]}": vid for i, vid in enumerate(shuffled[: len(letters)])}


def _make_grid_sheet(
    rows_spec: list[tuple[str, list[tuple[str, str | Path]]]],
    out_path: Path,
    *,
    tile: int = 340,
    title: str = "",
) -> Path:
    """Build a crisp row-aligned comparison sheet (one row per candidate or view group)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows_spec:
        raise ValueError("Empty rows_spec for grid sheet.")
    max_cols = max(len(r[1]) for r in rows_spec)
    pad = 8
    row_lbl_w = 136
    hdr_h = 46 if title else 10
    col_hdr_h = 26
    cw = row_lbl_w + pad + max_cols * (tile + pad) + pad
    ch = hdr_h + col_hdr_h + len(rows_spec) * (tile + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (18, 21, 27))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad + 4, 10), title, fill=(240, 244, 250), font=_load_font(20))
    f_row = _load_font(16)
    f_col = _load_font(13)

    # Column headers from first row
    for ci, (clbl, _) in enumerate(rows_spec[0][1]):
        cx = row_lbl_w + pad + ci * (tile + pad)
        draw.text((cx + 4, hdr_h + 3), clbl, fill=(205, 215, 232), font=f_col)

    for ri, (rlbl, items) in enumerate(rows_spec):
        ry = hdr_h + col_hdr_h + ri * (tile + pad)
        draw.rectangle([pad, ry, row_lbl_w, ry + tile], fill=(28, 32, 40))
        draw.text((pad + 10, ry + tile // 2 - 10), rlbl, fill=(242, 236, 214), font=f_row)
        for ci, (_, p) in enumerate(items):
            cx = row_lbl_w + pad + ci * (tile + pad)
            draw.rectangle([cx, ry, cx + tile, ry + tile], fill=(32, 36, 44))
            if p and Path(p).exists():
                with Image.open(p) as im:
                    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                        bg = Image.new("RGBA", im.size, (58, 62, 70, 255))
                        bg.alpha_composite(im.convert("RGBA"))
                        rgb = bg.convert("RGB")
                    else:
                        rgb = im.convert("RGB")
                    rgb.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                    canvas.paste(rgb, (cx + (tile - rgb.width) // 2, ry + (tile - rgb.height) // 2))
    canvas.save(str(out_path))
    return out_path


def run_r2_drake_evaluation(
    *,
    tag: str = "r2_v01",
    eval_root: Path = EVAL_ROOT_DEFAULT,
    godot_exe: Path = GODOT_DEFAULT_EXE,
    blind_seed: int = 20261227,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eval_dir = eval_root / tag
    blind_dir = eval_dir / "blind"
    tech_dir = eval_dir / "technical"
    ren_dir = eval_dir / "renders"
    gd_dir = eval_dir / "godot_shots"
    for d in (blind_dir, tech_dir, ren_dir, gd_dir):
        d.mkdir(parents=True, exist_ok=True)

    pre_hashes = _snapshot_immutable_hashes()

    # Discover all successfully generated variants (never substitute failed variants!)
    uv_glb = DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"
    bake_m = json.loads((DRAKE_PROJ / r"textures\phase5a2_1_v01\bakes_clean_4k\bake_clean_manifest.json").read_text(encoding="utf-8"))
    nrm_clean = bake_m["components"][0]["maps"]["normal_tangent"]

    refs = {
        "front": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Front.png"),
        "back": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Back.png"),
        "left": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Left.png"),
        "right": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Right.png"),
        "head_front": _find_ref(DRAKE_PROJ, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Front.png"),
        "head_left": _find_ref(DRAKE_PROJ, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Left.png"),
    }

    active_variants: list[dict[str, Any]] = []
    omitted_variants: list[str] = []
    for vid, desc, glb_p, tex_dir, n_str, ao_prev, spec_ior in VARIANT_SPECS:
        bc_p = tex_dir / "base_color.png"
        orm_p = tex_dir / "orm.png"
        if glb_p.exists() and bc_p.exists() and orm_p.exists():
            active_variants.append(
                {
                    "variant_id": vid,
                    "description": desc,
                    "glb_path": str(glb_p),
                    "glb_bytes": int(glb_p.stat().st_size),
                    "tex_dir": str(tex_dir),
                    "bc_path": str(bc_p),
                    "orm_path": str(orm_p),
                    "nrm_path": nrm_clean,
                    "normal_strength": n_str,
                    "ao_preview_strength": ao_prev,
                    "specular_ior_level": spec_ior,
                }
            )
        else:
            omitted_variants.append(f"{vid} ({desc}): missing GLB or textures")

    print(f"[R2 Eval] Active variants: {[v['variant_id'] for v in active_variants]} | Omitted: {omitted_variants}", flush=True)
    if not active_variants:
        raise RuntimeError("No Drake variants found for R2 evaluation.")

    # Blind mapping A..E (kept strictly secret from blind sheets & Godot showcase!)
    blind_map = build_blind_mapping([v["variant_id"] for v in active_variants], seed=blind_seed)
    rev_map = {vid: bl for bl, vid in blind_map.items()}
    (tech_dir / "blind_answer_key.json").write_text(
        json.dumps({"seed": blind_seed, "blind_to_variant": blind_map, "variant_to_blind": rev_map, "omitted": omitted_variants}, indent=2),
        encoding="utf-8",
    )

    # Render all active variants under 100% IDENTICAL Blender neutral_calibrated cameras!
    full_views = [
        "front", "back", "left", "right",
        "front_left_3q", "front_right_3q", "rear_left_3q", "rear_right_3q",
        "elevated_3q", "low_angle_3q", "gameplay_distance",
    ]
    closeups = [
        {"name": "face_eyes", "bbox_min": [-0.30, -0.82, 0.56], "bbox_max": [0.30, -0.22, 1.18], "views": ["front", "front_left_3q"], "margin": 1.22},
        {"name": "horns_scales", "bbox_min": [-0.34, -0.78, 0.62], "bbox_max": [0.34, -0.02, 1.28], "views": ["left", "front_left_3q"], "margin": 1.24},
        {"name": "armor", "bbox_min": [-0.08, -0.46, 0.14], "bbox_max": [0.62, 0.30, 0.68], "views": ["front", "left"], "margin": 1.22},
        {"name": "claws", "bbox_min": [0.34, -0.35, -0.62], "bbox_max": [0.85, 0.25, -0.10], "views": ["front", "left"], "margin": 1.24},
        {"name": "neck", "bbox_min": [-0.30, -0.62, 0.38], "bbox_max": [0.30, -0.05, 0.78], "views": ["left", "front_left_3q"], "margin": 1.24},
        {"name": "tail", "bbox_min": [-0.45, 0.10, -0.85], "bbox_max": [0.45, 1.05, 0.15], "views": ["back", "rear_left_3q"], "margin": 1.24},
    ]

    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    bl_renders: dict[str, dict[str, str]] = {}
    fbmin = None
    fbmax = None
    try:
        for v in active_variants:
            vid = v["variant_id"]
            print(f"  [Blender] Rendering {vid} ({len(full_views)} full + 12 close-ups)...", flush=True)
            res = _render_bl(
                bridge, uv_glb, ren_dir / vid, "pbr_shaded", full_views, 640,
                prefix=vid, bc=v["bc_path"], nrm=v["nrm_path"], orm=v["orm_path"],
                normal_strength=v["normal_strength"], ao_preview_strength=v["ao_preview_strength"],
                specular_ior_level=v["specular_ior_level"], closeups=closeups,
                fmin=fbmin, fmax=fbmax, swatches=True,
            )
            if fbmin is None:
                fbmin, fbmax = res["bbox_min"], res["bbox_max"]
            bl_renders[vid] = res["renders"]
    finally:
        bridge.disconnect(graceful=True)

    # Render actual Godot 4.7.2 Vulkan Forward+ AgX + Sky-IBL screenshots for all active variants
    godot_data: dict[str, dict[str, Any]] = {}
    gd_views = [{"name": "front"}, {"name": "front_left_3q"}, {"name": "rear_left_3q"}, {"name": "gameplay_distance"}]
    for v in active_variants:
        vid = v["variant_id"]
        print(f"  [Godot 4.7.2] Import verify + Vulkan screenshots for {vid}...", flush=True)
        gv = run_godot_headless_import_smoke(v["glb_path"], godot_exe, expected_components=["Assembled_head"])
        shots = render_godot_pbr_screenshots(
            v["glb_path"], godot_exe, gd_dir / vid,
            views=gd_views, resolution=640, neutral_calibrated=True, include_calibration_swatches=True,
        )
        godot_data[vid] = {"import": gv.model_dump(mode="json"), "shots": shots}

    # Build 5 compact BLIND high-resolution comparison sheets (ZERO tech/variant labels!)
    blind_order = sorted(blind_map.keys())  # Candidate A, B, C, D, E
    blind_sheets: dict[str, str] = {}

    s1_rows = [("Original Refs", [("Front Ref", refs["front"]), ("Back Ref", refs["back"]), ("Left Ref", refs["left"]), ("Right Ref", refs["right"])])]
    for bl in blind_order:
        vid = blind_map[bl]
        r = bl_renders[vid]
        s1_rows.append((bl, [("Front", r["front"]), ("Back", r["back"]), ("Left", r["left"]), ("Right", r["right"])]))
    blind_sheets["01_blind_refs_cardinal"] = str(_make_grid_sheet(
        s1_rows, blind_dir / "01_blind_refs_and_cardinal_views.png", tile=310,
        title="Blind Comparison 01 — Original References & Cardinal Views (Identical Geometry & Lighting)",
    ))

    s2_rows = []
    for bl in blind_order:
        r = bl_renders[blind_map[bl]]
        s2_rows.append((bl, [
            ("Front-Left 3/4", r["front_left_3q"]),
            ("Rear-Left 3/4", r["rear_left_3q"]),
            ("Elevated 3/4", r["elevated_3q"]),
            ("Low-Angle 3/4", r["low_angle_3q"]),
            ("Gameplay Dist", r["gameplay_distance"]),
        ]))
    blind_sheets["02_blind_novel_views"] = str(_make_grid_sheet(
        s2_rows, blind_dir / "02_blind_novel_3q_elevated_low_gameplay.png", tile=290,
        title="Blind Comparison 02 — Novel 3/4, Elevated, Low-Angle & Gameplay Distance Views",
    ))

    s3_rows = [("Head Ref", [("Front Head", refs["head_front"]), ("Front-Left 3/4", refs["head_front"]), ("Left Head", refs["head_left"]), ("Side Scales", refs["head_left"])])]
    for bl in blind_order:
        r = bl_renders[blind_map[bl]]
        s3_rows.append((bl, [
            ("Face/Eyes Front", r["cu_face_eyes_front"]),
            ("Face/Eyes 3/4", r["cu_face_eyes_front_left_3q"]),
            ("Horns/Scales L", r["cu_horns_scales_left"]),
            ("Horns/Scales 3/4", r["cu_horns_scales_front_left_3q"]),
        ]))
    blind_sheets["03_blind_face_horns_scales"] = str(_make_grid_sheet(
        s3_rows, blind_dir / "03_blind_closeups_face_eyes_horns_scales.png", tile=320,
        title="Blind Comparison 03 — Close-Ups: Face, Eyes, Horns & Scales",
    ))

    s4_rows = []
    for bl in blind_order:
        r = bl_renders[blind_map[bl]]
        s4_rows.append((bl, [
            ("Armor Front", r["cu_armor_front"]),
            ("Armor Left", r["cu_armor_left"]),
            ("Claws Front", r["cu_claws_front"]),
            ("Neck Trans.", r["cu_neck_left"]),
            ("Tail / Unseen", r["cu_tail_rear_left_3q"]),
        ]))
    blind_sheets["04_blind_armor_hands_neck_tail"] = str(_make_grid_sheet(
        s4_rows, blind_dir / "04_blind_closeups_armor_hands_neck_tail.png", tile=290,
        title="Blind Comparison 04 — Close-Ups: Armor/Leather/Buckles, Claws, Neck Transition & Tail/Unseen",
    ))

    s5_rows = []
    for bl in blind_order:
        gs = godot_data[blind_map[bl]]["shots"].get("screenshots", {})
        s5_rows.append((bl, [
            ("Godot Front", gs.get("front", "")),
            ("Godot Front 3/4", gs.get("front_left_3q", "")),
            ("Godot Rear 3/4", gs.get("rear_left_3q", "")),
            ("Godot Gameplay", gs.get("gameplay_distance", "")),
        ]))
    blind_sheets["05_blind_godot"] = str(_make_grid_sheet(
        s5_rows, blind_dir / "05_blind_godot_4_7_2_renders.png", tile=320,
        title="Blind Comparison 05 — Actual Godot 4.7.2 Vulkan Forward+ Renders (AgX + Sky IBL)",
    ))

    # Build SEPARATE LABELED TECHNICAL SHEETS
    tech_sheets: dict[str, str] = {}
    t_rows = []
    for v in active_variants:
        vid = v["variant_id"]
        bl = rev_map[vid]
        r = bl_renders[vid]
        gs = godot_data[vid]["shots"].get("screenshots", {})
        t_rows.append((f"{vid} ({bl})", [
            ("Blender Front", r["front"]),
            ("Face Close-Up", r["cu_face_eyes_front"]),
            ("Armor Close-Up", r["cu_armor_front"]),
            ("Rear 3/4", r["rear_left_3q"]),
            ("Godot Front", gs.get("front", "")),
        ]))
    tech_sheets["03_tech_labeled_overview"] = str(_make_grid_sheet(
        t_rows, tech_dir / "03_tech_v0_to_v4_labeled_overview.png", tile=290,
        title="TECHNICAL (LABELED) — Drake V0–V4 Overview + Blind Mapping",
    ))

    # Copy/compile raw AI checkpoint sheets into technical folder if present
    ai_cache = DRAKE_PROJ / r"textures\r2_v01\_ai_cache"
    cp1 = ai_cache / "checkpoint1_marigold_raw.png"
    cp2 = ai_cache / "checkpoint2_mvadapter_cond.png"
    cp3 = ai_cache / "checkpoint3_mvadapter_run1.png"
    if cp1.exists():
        dst = tech_dir / "01_tech_marigold_intrinsic_ablation.png"
        Image.open(cp1).save(str(dst))
        tech_sheets["01_tech_marigold"] = str(dst)
    if cp2.exists() and cp3.exists():
        # Combine conditioning + 6-view generated outputs cleanly
        rows_mv = [
            ("POS Cond", [(vn, ai_cache / "mvadapter_cond" / f"pos_{vn}.png") for vn in ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"]]),
            ("NRM Cond", [(vn, ai_cache / "mvadapter_cond" / f"normal_{vn}.png") for vn in ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"]]),
            ("MV Output", [(vn, ai_cache / "mvadapter_run1" / f"mv_{i}_{vn}.png") for i, vn in enumerate(["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"])]),
        ]
        tech_sheets["02_tech_mvadapter"] = str(_make_grid_sheet(
            rows_mv, tech_dir / "02_tech_mvadapter_conditioning_and_6views.png", tile=256,
            title="TECHNICAL (LABELED) — MV-Adapter IG2MV SDXL 6-View Conditioning & Generated Outputs",
        ))
    v4_prov = DRAKE_PROJ / r"textures\r2_v01\V4_hybrid\provenance_v4.png"
    v4_trust = DRAKE_PROJ / r"textures\r2_v01\V4_hybrid\trust_v2_mask.png"
    v2_alb = DRAKE_PROJ / r"textures\r2_v01\V2_marigold\base_color.png"
    v3_alb = DRAKE_PROJ / r"textures\r2_v01\V3_mvadapter\base_color.png"
    if v4_prov.exists() and v4_trust.exists():
        tech_sheets["04_tech_v4_provenance"] = str(_make_grid_sheet(
            [("V4 Atlas Maps", [
                ("V2 Albedo", v2_alb),
                ("V3 Albedo", v3_alb),
                ("V4 Provenance", v4_prov),
                ("V4 Trust Mask", v4_trust),
            ])],
            tech_dir / "04_tech_v4_provenance_and_trust.png", tile=380,
            title="TECHNICAL — V4 Provenance Map (Green=Ded, Blue=Glob, Teal=AI-Corr, Orange=AI-Gen, Gold=Blend, Purple=Fill)",
        ))

    # Build Quantitative Metrics per Variant
    metrics: dict[str, Any] = {}
    for v in active_variants:
        vid = v["variant_id"]
        bl_f = bl_renders[vid]["front"]
        gd_f = godot_data[vid]["shots"].get("screenshots", {}).get("front", "")
        b_br = _measure_foreground_brightness(bl_f)
        g_br = _measure_foreground_brightness(gd_f) if gd_f else {}
        metrics[vid] = {
            "blind_label": rev_map[vid],
            "description": v["description"],
            "glb_path": v["glb_path"],
            "glb_mib": round(v["glb_bytes"] / (1024**2), 2),
            "ssim_front_vs_ref": _compute_masked_ssim(refs["front"], bl_f),
            "ssim_face_vs_ref": _compute_masked_ssim(refs["head_front"], bl_renders[vid]["cu_face_eyes_front"]),
            "blender_front_brightness": b_br,
            "godot_front_brightness": g_br,
            "bg_luma_delta": round(abs(b_br.get("bg_luma", 0) - g_br.get("bg_luma", 0)), 1) if g_br else None,
            "fg_luma_delta": round(abs(b_br.get("fg_luma_mean", 0) - g_br.get("fg_luma_mean", 0)), 1) if g_br else None,
            "blender_swatches": _measure_calibration_spheres(bl_f),
            "godot_swatches": _measure_calibration_spheres(gd_f) if gd_f else {},
            "godot_import_ok": bool(godot_data[vid]["import"].get("godot_engine_import_ok")),
            "godot_errors": godot_data[vid]["import"].get("godot_errors", []) + godot_data[vid]["shots"].get("errors", []),
        }

    # Build interactive BLIND Godot 4.7.2 R2 Comparison Showcase
    showcase_entries = [
        {
            "label": bl,
            "file_stem": bl.replace(" ", "_"),
            "glb_path": next(v["glb_path"] for v in active_variants if v["variant_id"] == blind_map[bl]),
        }
        for bl in blind_order
    ]
    showcase_res = build_r2_comparison_showcase(SHOWCASE_R2_DIR, showcase_entries, godot_exe)

    post_hashes = _snapshot_immutable_hashes()
    summary = {
        "tag": tag,
        "active_variants": [v["variant_id"] for v in active_variants],
        "omitted_variants": omitted_variants,
        "blind_sheets": blind_sheets,
        "tech_sheets": tech_sheets,
        "metrics": metrics,
        "showcase_r2": showcase_res,
        "immutable_hashes_intact": (pre_hashes == post_hashes),
        "immutable_checked_count": len(pre_hashes),
        "peak_vram_mb": _probe_vram_used_mb(),
        "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (tech_dir / f"eval_metrics_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[R2 Eval] DONE in {summary['elapsed_seconds']}s | immutable_intact={summary['immutable_hashes_intact']} | showcase_ok={showcase_res['import_verification'].get('ok')}", flush=True)
    return summary
