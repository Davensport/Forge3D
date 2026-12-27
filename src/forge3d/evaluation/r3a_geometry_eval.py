"""Unified evaluation harness extension for Milestone R3-A: Untextured Regional Geometry.

Produces 4 compact high-resolution PNG comparison sheets under `H:\\Forge3D\\Evaluation\\<tag>\\sheets\\`:
  1. `01_r3a_clay_ref_vs_existing_vs_new.png` — Head refs + B0 (orig full-body head), B1 (380^3 C2),
     R1 (512^3 b=0.15), R2 (512^3 b=0.07 g=6.5), R3 (512^3 s=2026) in neutral clay & silhouette.
  2. `02_r3a_face_eyes_snout_horns_macro.png` — Eye socket, snout/nostrils, mouth, brow, horns & cheek
     spikes close-ups across B0, B1, R1, R2, R3 + normal-map visualization.
  3. `03_r3a_wireframe_topology_detail.png` — Neutral clay + wireframe + normal visualization comparing
     B1 assembled master (2.37M), existing 70k uniform proxy, and R3-A region-budget 70k proxy.
  4. `04_r3a_assembly_neck_and_cross_asset.png` — Derived R3-A head assembly vs existing master neck
     transition + cross-asset Scout Human & Treasure Chest clay proofs.

Also builds and verifies interactive neutral-clay `H:\\Forge3D\\GodotShowcase_R3A\\`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, build_r3a_geometry_showcase
from forge3d.evaluation.harness import EVAL_ROOT_DEFAULT, PROJECTS, _snapshot_immutable_hashes
from forge3d.evaluation.r2_drake_eval import _make_grid_sheet
from forge3d.refinement.sandbox import compute_file_sha256

DRAKE_PROJ = PROJECTS["drake"]
R3A_ROOT = DRAKE_PROJ / "r3a_v01"
SHOWCASE_R3A_DIR = Path(r"H:\Forge3D\GodotShowcase_R3A")


def _make_flat_silhouette_png(rgba_path: str, out_path: Path, bg_rgb=(42, 46, 54), fg_rgb=(215, 222, 232)) -> str:
    """Derive a crisp flat unlit silhouette PNG directly from a transparent clay render alpha mask."""
    import numpy as np
    from PIL import Image
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(rgba_path) as im:
        a = np.asarray(im.convert("RGBA"))[:, :, 3] > 127
    canvas = np.zeros((*a.shape, 3), dtype=np.uint8)
    canvas[:, :] = bg_rgb
    canvas[a] = fg_rgb
    Image.fromarray(canvas).save(str(out_path))
    return str(out_path)


def _render_untextured_views(
    bridge: BlenderBridge,
    glb_path: Path,
    out_dir: Path,
    *,
    mode: str = "clay",
    views: list[str],
    resolution: int = 512,
    prefix: str = "m",
    closeups: list[dict[str, Any]] | None = None,
    fmin: list[float] | None = None,
    fmax: list[float] | None = None,
    transparent_bg: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "glb_path": str(glb_path),
        "output_dir": str(out_dir),
        "mode": mode,
        "views": views,
        "resolution": int(resolution),
        "lighting_env": "neutral_calibrated",
        "transparent_bg": bool(transparent_bg),
        "file_prefix": prefix,
    }
    if closeups:
        payload["closeup_regions"] = closeups
    if fmin is not None and fmax is not None:
        payload["fixed_bbox_min"] = fmin
        payload["fixed_bbox_max"] = fmax
    return bridge.execute_tool("render_texture_proof_views", payload, timeout=300.0)


def _snapshot_r3a_protected_hashes() -> dict[str, str]:
    h = _snapshot_immutable_hashes()
    for p in (
        DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d_assembled_master.glb",
        DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb",
        DRAKE_PROJ / r"exports\r1_v01\Drake_C2_70k_PBR_4K_r1_v01.glb",
        DRAKE_PROJ / r"exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V3.glb",
        DRAKE_PROJ / r"exports\r2b_v01\Drake_C2_70k_PBR_4K_r2b_V5.glb",
        Path(r"H:\Forge3D\GodotShowcase_R2B\candidates.json"),
    ):
        if p.exists():
            h[str(p)] = compute_file_sha256(p)
    return h


def _head_closeups_from_glb(glb_path: Path) -> list[dict[str, Any]]:
    """Compute consistent eye/snout/horn macro boxes in Blender Z-up from any head GLB's AABB."""
    import numpy as np
    import trimesh
    m = trimesh.load(str(glb_path), force="mesh", process=False)
    gv = np.asarray(m.vertices, dtype=np.float64)
    # glTF Y-up -> Blender Z-up: (bx, by, bz) = (gx, -gz, gy)
    bv = np.stack([gv[:, 0], -gv[:, 2], gv[:, 1]], axis=1)
    lo = bv.min(axis=0)
    hi = bv.max(axis=0)
    span = hi - lo

    def _box(fx0, fx1, fy0, fy1, fz0, fz1):
        b0 = [round(float(lo[0] + fx0 * span[0]), 4), round(float(lo[1] + fy0 * span[1]), 4), round(float(lo[2] + fz0 * span[2]), 4)]
        b1 = [round(float(lo[0] + fx1 * span[0]), 4), round(float(lo[1] + fy1 * span[1]), 4), round(float(lo[2] + fz1 * span[2]), 4)]
        return b0, b1

    e0, e1 = _box(0.24, 0.76, 0.02, 0.48, 0.46, 0.76)
    s0, s1 = _box(0.28, 0.72, 0.00, 0.42, 0.25, 0.62)
    h0, h1 = _box(0.02, 0.98, 0.12, 0.90, 0.50, 1.00)
    return [
        {"name": "eyes", "bbox_min": e0, "bbox_max": e1, "views": ["front", "front_left_3q"], "margin": 1.18},
        {"name": "snout", "bbox_min": s0, "bbox_max": s1, "views": ["front", "left"], "margin": 1.18},
        {"name": "horns", "bbox_min": h0, "bbox_max": h1, "views": ["left", "front_left_3q"], "margin": 1.16},
    ]


def run_r3a_geometry_evaluation(
    *,
    tag: str = "r3a_v01",
    eval_root: Path = EVAL_ROOT_DEFAULT,
    godot_exe: Path = GODOT_DEFAULT_EXE,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eval_dir = eval_root / tag
    sheets_dir = eval_dir / "sheets"
    ren_dir = eval_dir / "renders"
    for d in (sheets_dir, ren_dir):
        d.mkdir(parents=True, exist_ok=True)

    pre_hashes = _snapshot_r3a_protected_hashes()
    gen_rep_p = R3A_ROOT / "r3a_generation_report.json"
    asm_rep_p = R3A_ROOT / "r3a_derived_assembly_report.json"
    xasset_p = eval_dir / "cross_asset_validation_report.json"

    gen_rep = json.loads(gen_rep_p.read_text(encoding="utf-8")) if gen_rep_p.exists() else {"candidates": {}}
    asm_rep = json.loads(asm_rep_p.read_text(encoding="utf-8")) if asm_rep_p.exists() else {}
    xasset = json.loads(xasset_p.read_text(encoding="utf-8")) if xasset_p.exists() else {}

    ded_dir = DRAKE_PROJ / r"components\comp_d7339e554c7d\refs\dedicated"
    refs = {
        "front": ded_dir / "Drake_Front.png",
        "left": ded_dir / "Drake_Left.png",
        "right": ded_dir / "Drake_Right.png",
        "back": ded_dir / "Drake_Back.png",
    }

    # Standalone head candidates to compare untextured
    head_entries: list[tuple[str, str, Path]] = [
        ("B0", "B0 — Orig Full-Body Head (221k)", DRAKE_PROJ / r"components\comp_d7339e554c7d\raw\drake_orig_head_extracted.glb"),
        ("B1", "B1 — Existing C2 380^3 (1.16M)", DRAKE_PROJ / r"components\comp_d7339e554c7d\candidates\20261226_204957_Drake Head_c1_s108_r380_3e336c.glb"),
    ]
    for ctag, crec in (gen_rep.get("candidates") or {}).items():
        if crec.get("ok") and Path(crec["glb_path"]).exists():
            tris_m = crec["triangle_count"] / 1e6
            head_entries.append((ctag[:2], f"{ctag} ({tris_m:.2f}M)", Path(crec["glb_path"])))

    head_views = ["front", "left", "right", "front_left_3q", "front_right_3q", "rear_left_3q", "elevated_3q"]

    full_views = ["front", "left", "front_left_3q", "rear_left_3q", "elevated_3q"]
    full_closeups = [
        {"name": "head_neck", "bbox_min": [-0.34, -0.82, 0.36], "bbox_max": [0.34, -0.05, 1.24], "views": ["front", "left", "front_left_3q"], "margin": 1.20},
        {"name": "eyes_macro", "bbox_min": [-0.20, -0.80, 0.64], "bbox_max": [0.20, -0.42, 0.96], "views": ["front"], "margin": 1.15},
    ]

    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    head_clay: dict[str, dict[str, str]] = {}
    head_sil: dict[str, dict[str, str]] = {}
    head_wire: dict[str, dict[str, str]] = {}
    full_clay: dict[str, dict[str, str]] = {}
    full_wire: dict[str, dict[str, str]] = {}
    try:
        # Render standalone head candidates identically in clay, silhouette & wireframe
        for hid, _lbl, glb_p in head_entries:
            print(f"  [Blender] Head clay/wire: {hid}...", flush=True)
            h_cu = _head_closeups_from_glb(glb_p)
            rc = _render_untextured_views(
                bridge, glb_p, ren_dir / f"head_{hid}_clay",
                mode="clay", views=head_views, resolution=512, prefix=hid, closeups=h_cu,
                transparent_bg=True,
            )
            head_clay[hid] = rc["renders"]
            front_rgba = rc["renders"].get("front", "")
            head_sil[hid] = {
                "front": _make_flat_silhouette_png(front_rgba, ren_dir / f"head_{hid}_sil" / f"{hid}_sil_front.png")
                if front_rgba else ""
            }
            rw = _render_untextured_views(
                bridge, glb_p, ren_dir / f"head_{hid}_wire",
                mode="wireframe", views=["front_left_3q"], resolution=512, prefix=f"{hid}w",
                closeups=[h_cu[0]],
            )
            head_wire[hid] = rw["renders"]

        # Render full assemblies & proxies (identical world bbox!)
        full_entries: list[tuple[str, Path]] = [
            ("master_380", DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d_assembled_master.glb"),
            ("proxy_70k_old", DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"),
        ]
        if asm_rep.get("derived_master_glb") and Path(asm_rep["derived_master_glb"]).exists():
            full_entries.append(("master_r3a", Path(asm_rep["derived_master_glb"])))
        if asm_rep.get("budget_70k_proxy_glb") and Path(asm_rep["budget_70k_proxy_glb"]).exists():
            full_entries.append(("proxy_70k_r3a", Path(asm_rep["budget_70k_proxy_glb"])))

        fbmin, fbmax = None, None
        for fid, glb_p in full_entries:
            print(f"  [Blender] Full assembly clay/wire: {fid}...", flush=True)
            fc = _render_untextured_views(
                bridge, glb_p, ren_dir / f"full_{fid}_clay",
                mode="clay", views=full_views, resolution=640, prefix=fid,
                closeups=full_closeups, fmin=fbmin, fmax=fbmax,
            )
            if fbmin is None:
                fbmin, fbmax = fc["bbox_min"], fc["bbox_max"]
            full_clay[fid] = fc["renders"]
            fw = _render_untextured_views(
                bridge, glb_p, ren_dir / f"full_{fid}_wire",
                mode="wireframe", views=["front"], resolution=640, prefix=f"{fid}w",
                closeups=[full_closeups[0]], fmin=fbmin, fmax=fbmax,
            )
            full_wire[fid] = fw["renders"]
    finally:
        bridge.disconnect(graceful=True)

    # Sheet 01: Reference vs existing vs new clay geometry (full head views + silhouette)
    s1_rows = [
        ("Dedicated Ref", [
            ("Front Ref", refs["front"]),
            ("Left Ref", refs["left"]),
            ("Right Ref", refs["right"]),
            ("Front Ref", refs["front"]),
            ("Back Ref", refs["back"]),
            ("Front Ref", refs["front"]),
        ])
    ]
    for hid, lbl, _ in head_entries:
        r = head_clay[hid]
        rs = head_sil[hid]
        s1_rows.append((hid, [
            ("Front Clay", r.get("front", "")),
            ("Left Clay", r.get("left", "")),
            ("Right Clay", r.get("right", "")),
            ("Front-L 3/4", r.get("front_left_3q", "")),
            ("Rear-L 3/4", r.get("rear_left_3q", "")),
            ("Silhouette", rs.get("front", "")),
        ]))
    s1 = _make_grid_sheet(
        s1_rows, sheets_dir / "01_r3a_clay_ref_vs_existing_vs_new.png", tile=280,
        title="R3-A Sheet 01 — Untextured Neutral Clay: Ref vs Existing (B0/B1) vs New 512^3 Heads (R1/R2/R3)",
    )

    # Sheet 02: Eye sockets, snout/nostrils, horns & cheek spikes close-ups
    s2_rows = []
    for hid, _lbl, _ in head_entries:
        r = head_clay[hid]
        rw = head_wire[hid]
        s2_rows.append((hid, [
            ("Eyes Front", r.get("cu_eyes_front", "")),
            ("Eyes 3/4", r.get("cu_eyes_front_left_3q", "")),
            ("Snout Front", r.get("cu_snout_front", "")),
            ("Snout Side", r.get("cu_snout_left", "")),
            ("Horns 3/4", r.get("cu_horns_front_left_3q", "")),
            ("Eyes Wire", rw.get("cu_eyes_front", "")),
        ]))
    s2 = _make_grid_sheet(
        s2_rows, sheets_dir / "02_r3a_face_eyes_snout_horns_macro.png", tile=290,
        title="R3-A Sheet 02 — Macro Untextured Geometry: Eye Sockets, Snout/Nostrils, Horns & Wireframe",
    )

    # Sheet 03: Wireframe, topology & simplification loss (master vs old 70k vs budget 70k)
    s3_rows = []
    for fid, flbl in (
        ("master_380", "380 Master 2.37M"),
        ("proxy_70k_old", "Old 70k Uniform"),
        ("master_r3a", "R3-A Master"),
        ("proxy_70k_r3a", "R3-A Budget 70k"),
    ):
        if fid not in full_clay:
            continue
        rc = full_clay[fid]
        rw = full_wire[fid]
        s3_rows.append((flbl, [
            ("Head Clay", rc.get("cu_head_neck_front", "")),
            ("Head Wire", rw.get("cu_head_neck_front", "")),
            ("Eyes Macro", rc.get("cu_eyes_macro_front", "")),
            ("Side Neck", rc.get("cu_head_neck_left", "")),
            ("Full Wire", rw.get("front", "")),
        ]))
    s3 = _make_grid_sheet(
        s3_rows, sheets_dir / "03_r3a_wireframe_topology_detail.png", tile=310,
        title="R3-A Sheet 03 — Simplification Loss & Region-Budget Preservation (Untextured Clay & Wireframe)",
    )

    # Sheet 04: Derived assembly neck transition + cross-asset Scout & Chest proofs
    s4_rows = []
    if "master_380" in full_clay:
        rc = full_clay["master_380"]
        s4_rows.append(("Orig 380 Asm", [
            ("Front Full", rc.get("front", "")),
            ("Neck Front", rc.get("cu_head_neck_front", "")),
            ("Neck Left", rc.get("cu_head_neck_left", "")),
            ("Neck 3/4", rc.get("cu_head_neck_front_left_3q", "")),
            ("Rear 3/4", rc.get("rear_left_3q", "")),
        ]))
    if "master_r3a" in full_clay:
        rc = full_clay["master_r3a"]
        s4_rows.append(("R3-A Derived", [
            ("Front Full", rc.get("front", "")),
            ("Neck Front", rc.get("cu_head_neck_front", "")),
            ("Neck Left", rc.get("cu_head_neck_left", "")),
            ("Neck 3/4", rc.get("cu_head_neck_front_left_3q", "")),
            ("Rear 3/4", rc.get("rear_left_3q", "")),
        ]))
    xp = xasset.get("proof_renders") or {}
    if xp:
        s4_rows.append(("Cross-Asset", [
            ("Scout Head", xp.get("scout_ext_front", "")),
            ("Scout Head 3/4", xp.get("scout_ext_3q", "")),
            ("Scout Body Rem", xp.get("scout_rem_front", "")),
            ("Chest Asm Front", xp.get("chest_front", "")),
            ("Chest Asm 3/4", xp.get("chest_3q", "")),
        ]))
    s4 = _make_grid_sheet(
        s4_rows, sheets_dir / "04_r3a_assembly_neck_and_cross_asset.png", tile=310,
        title="R3-A Sheet 04 — Derived Regional Assembly Neck Transition & Cross-Asset Validation (Scout + Chest)",
    )

    # Interactive Godot 4.7.2 neutral-clay comparison showcase
    sc_variants = [
        {"label": "1 — Existing 70k Uniform Proxy (28.8k head)", "file_stem": "Existing_70k_Proxy", "glb_path": str(DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb")},
        {"label": "2 — Existing High-Res Master (380^3, 2.37M)", "file_stem": "Existing_Master_380", "glb_path": str(DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d_assembled_master.glb")},
    ]
    if asm_rep.get("derived_master_glb") and Path(asm_rep["derived_master_glb"]).exists():
        sc_variants.append({"label": f"3 — R3-A Derived Master ({asm_rep.get('selected_tag', '512^3')})", "file_stem": "R3A_Derived_Master", "glb_path": str(asm_rep["derived_master_glb"])})
    if asm_rep.get("budget_70k_proxy_glb") and Path(asm_rep["budget_70k_proxy_glb"]).exists():
        sc_variants.append({"label": "4 — R3-A Region-Budget 70k Proxy", "file_stem": "R3A_Budget_70k_Proxy", "glb_path": str(asm_rep["budget_70k_proxy_glb"])})

    showcase_res = build_r3a_geometry_showcase(SHOWCASE_R3A_DIR, sc_variants, godot_exe)
    post_hashes = _snapshot_r3a_protected_hashes()

    summary = {
        "tag": tag,
        "sheets": {
            "01_clay_ref_vs_existing_vs_new": str(s1),
            "02_face_eyes_snout_horns_macro": str(s2),
            "03_wireframe_topology_detail": str(s3),
            "04_assembly_neck_and_cross_asset": str(s4),
        },
        "showcase_r3a": showcase_res,
        "immutable_hashes_intact": (pre_hashes == post_hashes),
        "immutable_checked_count": len(pre_hashes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (eval_dir / f"eval_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R3-A Eval] DONE in {summary['elapsed_seconds']}s | intact={summary['immutable_hashes_intact']} | showcase_ok={showcase_res['import_verification'].get('ok')}", flush=True)
    return summary
