"""Visual before/after proof generator for Milestone 4A (HTML + Markdown + PNG comparison panels).

Uses identical Blender inspection cameras & pipeline_version=3 clay lighting for honest comparisons.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from forge3d.inspection.comparison import extract_foreground_mask
from forge3d.inspection.renderer import (
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)


def _load_rgb_on_bg(path: Path, size: int = 384, bg: tuple[int, int, int] = (46, 50, 58)) -> Image.Image:
    if not path.exists():
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        draw.text((16, size // 2 - 8), "N/A", fill=(200, 200, 200))
        return img
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*bg, 255))
        comp = Image.alpha_composite(canvas, rgba).convert("RGB")
        if comp.size != (size, size):
            comp = comp.resize((size, size), Image.Resampling.LANCZOS)
        return comp


def _draw_box(
    img: Image.Image,
    bbox_norm: list[float],
    color: tuple[int, int, int],
    label: str = "",
    width: int = 3,
) -> None:
    w, h = img.size
    x0, y0, x1, y1 = bbox_norm
    rect = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
    draw = ImageDraw.Draw(img)
    draw.rectangle(rect, outline=color, width=width)
    if label:
        draw.rectangle((rect[0], max(0, rect[1] - 18), rect[0] + len(label) * 7 + 8, max(18, rect[1])), fill=color)
        draw.text((rect[0] + 4, max(2, rect[1] - 15)), label, fill=(15, 18, 22))


def _make_diff_overlay(before_clay: Path, after_clay: Path, size: int = 384) -> Image.Image:
    """Highlight pixel differences between Before and After renders (Green=new/restored, Red=removed)."""
    b_im = np.asarray(_load_rgb_on_bg(before_clay, size=size), dtype=np.int16)
    a_im = np.asarray(_load_rgb_on_bg(after_clay, size=size), dtype=np.int16)
    diff = np.max(np.abs(a_im - b_im), axis=2)
    out = (a_im * 0.65).astype(np.uint8)
    # Removed/changed pixels highlighted cleanly
    changed = diff > 14
    out[changed] = (255, 140, 48)
    if before_clay.exists() and after_clay.exists():
        mb = cv2.resize(extract_foreground_mask(before_clay).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST) > 127
        ma = cv2.resize(extract_foreground_mask(after_clay).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST) > 127
        removed = mb & (~ma)
        added = ma & (~mb)
        out[removed] = (235, 72, 62)   # Red = removed solid
        out[added] = (62, 215, 128)    # Green = added/filled solid
    return Image.fromarray(out)


def _compose_panel(
    title: str,
    subtitle: str,
    tiles: list[tuple[str, Image.Image]],
    out_path: Path,
    tile_size: int = 360,
) -> Path:
    pad = 14
    hdr_h = 56
    lbl_h = 26
    cols = len(tiles)
    w = cols * tile_size + (cols + 1) * pad
    h = hdr_h + lbl_h + tile_size + pad * 2
    canvas = Image.new("RGB", (w, h), (28, 31, 37))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("arial.ttf", 18)
        font_sub = ImageFont.truetype("arial.ttf", 13)
        font_lbl = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = font_title
        font_lbl = font_title

    draw.text((pad, 10), title, fill=(238, 242, 247), font=font_title)
    draw.text((pad, 33), subtitle, fill=(165, 178, 196), font=font_sub)
    for i, (lbl, im) in enumerate(tiles):
        x = pad + i * (tile_size + pad)
        y = hdr_h
        draw.text((x + 2, y), lbl, fill=(215, 224, 236), font=font_lbl)
        if im.size != (tile_size, tile_size):
            im = im.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))
        draw.rectangle((x - 1, y + lbl_h - 1, x + tile_size, y + lbl_h + tile_size), outline=(65, 72, 86), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_comparison_pair(
    *,
    blender_executable: str,
    before_mesh: Path,
    after_mesh: Path,
    cache_root: Path,
    views: list[str] | None = None,
    resolution: int = 512,
) -> tuple[InspectionRenderResult, InspectionRenderResult]:
    """Render before & after meshes with identical camera setup and lighting."""
    req_views = views or ["front", "back", "left", "right", "front_left_3q"]
    cfg = InspectionRenderConfig(
        views=req_views,
        passes=["clay", "silhouette"],
        resolution=resolution,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    b_ren = render_inspection_for_mesh(before_mesh, blender_executable, cache_root / "before", config=cfg)
    a_ren = render_inspection_for_mesh(after_mesh, blender_executable, cache_root / "after", config=cfg)
    return b_ren, a_ren


def build_repair_comparison_panel(
    *,
    title: str,
    subtitle: str,
    view: str,
    before_ren: InspectionRenderResult,
    after_ren: InspectionRenderResult,
    out_path: Path,
    reference_image: Path | None = None,
    target_bbox_norm: list[float] | None = None,
    protected_bboxes_norm: list[tuple[str, list[float]]] | None = None,
    tile_size: int = 360,
) -> Path:
    """Create side-by-side proof: [Reference?] | Original | Proposed & Protected | Repaired | Diff Overlay."""
    b_clay = before_ren.get_pass(view, "clay") or Path("")
    a_clay = after_ren.get_pass(view, "clay") or Path("")

    tiles: list[tuple[str, Image.Image]] = []
    if reference_image is not None and reference_image.exists():
        tiles.append((f"Reference ({view})", _load_rgb_on_bg(reference_image, tile_size)))

    tiles.append((f"Before / Defective ({view})", _load_rgb_on_bg(b_clay, tile_size)))

    annotated = _load_rgb_on_bg(b_clay, tile_size)
    if target_bbox_norm and len(target_bbox_norm) == 4:
        _draw_box(annotated, target_bbox_norm, (245, 175, 45), "TARGET")
    for plbl, pb in protected_bboxes_norm or []:
        if len(pb) == 4:
            _draw_box(annotated, pb, (60, 210, 125), plbl[:10])
    tiles.append(("Target (Amber) & Protected (Green)", annotated))

    tiles.append((f"After / Repaired ({view})", _load_rgb_on_bg(a_clay, tile_size)))
    tiles.append(("Diff Overlay (Red=Removed, Green=Added)", _make_diff_overlay(b_clay, a_clay, tile_size)))

    return _compose_panel(title, subtitle, tiles, out_path, tile_size=tile_size)


def build_rollback_comparison_panel(
    *,
    title: str,
    subtitle: str,
    view: str,
    pre_edit_ren: InspectionRenderResult,
    bad_attempt_ren: InspectionRenderResult | None,
    restored_ren: InspectionRenderResult,
    out_path: Path,
    protected_bboxes_norm: list[tuple[str, list[float]]] | None = None,
    tile_size: int = 360,
) -> Path:
    """Visual proof of automatic rollback: Pre-Edit | Rejected Bad Attempt | Restored | Pre-vs-Restored Diff."""
    pre_p = pre_edit_ren.get_pass(view, "clay") or Path("")
    res_p = restored_ren.get_pass(view, "clay") or Path("")

    tiles: list[tuple[str, Image.Image]] = [
        (f"Pre-Edit Checkpoint ({view})", _load_rgb_on_bg(pre_p, tile_size))
    ]
    if bad_attempt_ren is not None:
        bad_p = bad_attempt_ren.get_pass(view, "clay") or Path("")
        bad_im = _load_rgb_on_bg(bad_p, tile_size)
        for plbl, pb in protected_bboxes_norm or []:
            if len(pb) == 4:
                _draw_box(bad_im, pb, (235, 72, 62), f"HIT:{plbl[:8]}")
        tiles.append(("Rejected Bad Repair (Rolled Back)", bad_im))
    tiles.append((f"Restored After Rollback ({view})", _load_rgb_on_bg(res_p, tile_size)))
    tiles.append(("Pre vs Restored Diff (0-Change Proof)", _make_diff_overlay(pre_p, res_p, tile_size)))
    return _compose_panel(title, subtitle, tiles, out_path, tile_size=tile_size)


def export_milestone4a_reports(
    *,
    out_dir: Path,
    summary_data: dict[str, Any],
    panels: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Export both HTML and Markdown Milestone 4A visual proof reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "milestone4a_report.md"
    html_path = out_dir / "milestone4a_report.html"

    # Markdown report
    lines = [
        "# Forge3D — Milestone 4A Visual Proof & Validation Report",
        "",
        f"**Overall Status**: `{summary_data.get('overall_status', 'unknown')}`  ",
        f"**Original Asset Integrity**: `{summary_data.get('all_originals_intact', False)}`  ",
        f"**AI-Only Autonomous Edits Authorized**: `{summary_data.get('ai_only_authorized_count', 0)}`  ",
        f"**Negative Control False Edits**: `{summary_data.get('negative_control_edits', 0)}`  ",
        "",
        "## Fixture Results Summary",
        "",
        "| Case | Category | Mode | Status | Accepted | Rejected | Declined | Rollbacks | Orig SHA-256 | Key Delta |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    for r in summary_data.get("cases", []):
        lines.append(
            f"| `{r['name']}` | {r['kind']} | `{r['mode']}` | **{r['status']}** | "
            f"{r['accepted']} | {r['rejected']} | {r['declined']} | {r['rollbacks']} | "
            f"{'PASS' if r['orig_intact'] else 'FAIL'} | {r['delta_text']} |"
        )
    lines.extend(["", "## Visual Before/After Comparisons", ""])
    for p in panels:
        rel = Path(p["path"]).name
        lines.extend([
            f"### {p['title']}",
            "",
            f"{p.get('caption', '')}",
            "",
            f"![{p['title']}]({rel})",
            "",
        ])
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Self-contained HTML report with relative PNG links
    rows_html = []
    for r in summary_data.get("cases", []):
        badge_cls = "ok" if r["orig_intact"] and r["status"] in ("PASS", "completed", "suggest_only_complete") else "warn"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(r['name'])}</code></td>"
            f"<td>{html.escape(r['kind'])}</td>"
            f"<td><code>{html.escape(r['mode'])}</code></td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(r['status'])}</span></td>"
            f"<td class='num'>{r['accepted']}</td>"
            f"<td class='num'>{r['rejected']}</td>"
            f"<td class='num'>{r['declined']}</td>"
            f"<td class='num'>{r['rollbacks']}</td>"
            f"<td>{'PASS' if r['orig_intact'] else 'FAIL'}</td>"
            f"<td>{html.escape(r['delta_text'])}</td>"
            "</tr>"
        )
    panels_html = []
    for p in panels:
        rel = Path(p["path"]).name
        panels_html.append(
            "<section class='card'>"
            f"<h3>{html.escape(p['title'])}</h3>"
            f"<p class='cap'>{html.escape(p.get('caption', ''))}</p>"
            f"<img src='{html.escape(rel)}' alt='{html.escape(p['title'])}' />"
            "</section>"
        )
    perf = summary_data.get("performance", {})
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Forge3D Milestone 4A Proof Report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; background:#15181d; color:#e5eaf0; margin:24px; }}
  h1 {{ margin-bottom:4px; }}
  .meta {{ color:#9aa7b8; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; margin-bottom:24px; font-size:13px; }}
  th, td {{ border:1px solid #2b313c; padding:8px 10px; text-align:left; }}
  th {{ background:#1f242d; }}
  td.num {{ text-align:right; }}
  .badge {{ padding:2px 8px; border-radius:4px; font-weight:600; font-size:12px; }}
  .badge.ok {{ background:#1f4d35; color:#9af0be; }}
  .badge.warn {{ background:#5c3a1a; color:#ffd09a; }}
  .card {{ background:#1c2027; border:1px solid #2b313c; border-radius:8px; padding:14px; margin-bottom:18px; }}
  .card img {{ max-width:100%; border-radius:4px; }}
  .cap {{ color:#a9b6c7; font-size:13px; margin-top:4px; }}
  code {{ background:#232833; padding:1px 5px; border-radius:3px; }}
</style>
</head>
<body>
  <h1>Forge3D — Milestone 4A Transactional Refinement Proof</h1>
  <div class="meta">
    Status: <b>{html.escape(str(summary_data.get('overall_status')))}</b> ·
    Originals Intact: <b>{summary_data.get('all_originals_intact')}</b> ·
    AI-Only Authorized: <b>{summary_data.get('ai_only_authorized_count', 0)}</b> ·
    Negative Control Edits: <b>{summary_data.get('negative_control_edits', 0)}</b> ·
    Total Wall: <b>{perf.get('total_wall_seconds', 0)}s</b>
  </div>
  <table>
    <thead>
      <tr>
        <th>Case</th><th>Kind</th><th>Mode</th><th>Status</th>
        <th>Acc</th><th>Rej</th><th>Decl</th><th>Rollbacks</th><th>Orig SHA</th><th>Key Delta</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  {"".join(panels_html)}
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path, md_path
