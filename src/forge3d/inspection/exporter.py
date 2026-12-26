"""JSON and self-contained HTML inspection report exporters."""

from __future__ import annotations

import html
import json
from pathlib import Path

from forge3d.config.settings import atomic_write_text
from forge3d.inspection.schemas import FindingSeverity, InspectionReport


def export_report_json(report: InspectionReport, output_path: str | Path) -> Path:
    target = Path(output_path).resolve()
    payload = json.dumps(report.model_dump(mode="json"), indent=2)
    atomic_write_text(target, payload, keep_backup=False)
    return target


def _sev_color(sev: FindingSeverity) -> str:
    return {
        FindingSeverity.CRITICAL: "#E05252",
        FindingSeverity.HIGH: "#E88B48",
        FindingSeverity.MEDIUM: "#E2C058",
        FindingSeverity.LOW: "#5DA9E9",
        FindingSeverity.INFORMATIONAL: "#8A95A5",
    }.get(sev, "#8A95A5")


def _rel_or_file_uri(img_path: str, base_dir: Path) -> str:
    if not img_path:
        return ""
    p = Path(img_path)
    if not p.exists():
        return ""
    try:
        rel = p.resolve().relative_to(base_dir.resolve())
        return rel.as_posix()
    except Exception:
        return p.resolve().as_uri()


def export_report_html(report: InspectionReport, output_path: str | Path) -> Path:
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    esc = html.escape

    indicator_rows = []
    for ind in report.scorecard.indicators:
        pct = f"{ind.value:.0f}%" if ind.value is not None else "—"
        bar_w = max(0, min(100, int(round(ind.value)))) if ind.value is not None else 0
        indicator_rows.append(
            f"<tr>"
            f"<td><strong>{esc(ind.label)}</strong></td>"
            f"<td>{esc(ind.display_text)}</td>"
            f"<td><span class='badge'>{esc(ind.basis)}</span></td>"
            f"<td><div class='bar'><div class='fill' style='width:{bar_w}%'></div></div></td>"
            f"<td class='muted'>{esc(ind.explanation)}</td>"
            f"</tr>"
        )

    finding_cards = []
    for f in report.findings:
        col = _sev_color(f.severity)
        imgs_html = []
        for lbl, p_str in (
            ("Reference", f.relevant_reference_image),
            ("Rendered View", f.relevant_rendered_view),
            ("Overlay (Red=Missing, Blue=Excess)", f.overlay_image),
        ):
            uri = _rel_or_file_uri(p_str, target.parent)
            if uri:
                imgs_html.append(
                    f"<figure><img src='{esc(uri)}' alt='{esc(lbl)}' /><figcaption>{esc(lbl)}</figcaption></figure>"
                )
        ev_list = "".join(f"<li>{esc(e)}</li>" for e in f.supporting_evidence)
        imgs_block = f"<div class='img-row'>{''.join(imgs_html)}</div>" if imgs_html else ""
        rec_block = f"<p><strong>Advisory Recommendation:</strong> {esc(f.recommended_correction)}</p>" if f.recommended_correction else ""
        tool_block = f"<span class='chip'>Suggested Future Tool: {esc(f.suggested_blender_tool)}</span>" if f.suggested_blender_tool else ""
        finding_cards.append(
            f"<article class='card' style='border-left:4px solid {col}'>"
            f"<div class='card-hdr'>"
            f"<span class='sev' style='background:{col}'>{esc(f.severity.value.upper())}</span>"
            f"<strong>{esc(f.region_label)}</strong>"
            f"<span class='chip'>{esc(f.source_type.value)}</span>"
            f"<span class='chip'>Conf: {f.confidence:.0%}</span>"
            f"<span class='chip'>Status: {esc(f.status.value)}</span>"
            f"{tool_block}"
            f"</div>"
            f"<p>{esc(f.description)}</p>"
            f"{rec_block}"
            f"{('<ul>' + ev_list + '</ul>') if ev_list else ''}"
            f"{imgs_block}"
            f"</article>"
        )

    geo_block = ""
    if report.geometry:
        g = report.geometry
        geo_block = (
            f"<div class='stats-grid'>"
            f"<div><span>Vertices</span><strong>{g.vertex_count:,}</strong></div>"
            f"<div><span>Triangles</span><strong>{g.triangle_count:,}</strong></div>"
            f"<div><span>Components</span><strong>{g.disconnected_components}</strong></div>"
            f"<div><span>Non-Manifold</span><strong>{g.non_manifold_edge_count}</strong></div>"
            f"<div><span>Boundary Edges</span><strong>{g.boundary_edge_count}</strong></div>"
            f"<div><span>Degenerate Tris</span><strong>{g.degenerate_triangle_count}</strong></div>"
            f"<div><span>Watertight</span><strong>{'Yes' if g.watertight else 'No'}</strong></div>"
            f"<div><span>Volume</span><strong>{f'{g.volume:.4f}' if g.volume is not None else 'N/A'}</strong></div>"
            f"</div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Forge3D Inspection Report — {esc(report.project_name or Path(report.mesh_path).name)}</title>
<style>
  body {{ background:#121519; color:#DCE3EB; font-family:'Segoe UI',sans-serif; margin:0; padding:24px 32px; line-height:1.45; }}
  h1 {{ margin:0 0 6px 0; color:#35B3A4; font-size:22px; }}
  h2 {{ margin:24px 0 10px 0; font-size:15px; text-transform:uppercase; letter-spacing:0.8px; color:#9FB0C2; border-bottom:1px solid #2A313A; padding-bottom:4px; }}
  .meta {{ color:#8F9EAD; font-size:13px; margin-bottom:16px; }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; }}
  .stats-grid div {{ background:#1A1F25; border:1px solid #2B333D; border-radius:6px; padding:10px; }}
  .stats-grid span {{ display:block; font-size:11px; color:#8A98A8; }}
  .stats-grid strong {{ font-size:16px; color:#E7EDF3; }}
  table {{ width:100%; border-collapse:collapse; background:#1A1F25; border:1px solid #2B333D; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #252C35; font-size:13px; vertical-align:top; }}
  .bar {{ width:110px; height:8px; background:#2B333D; border-radius:4px; overflow:hidden; margin-top:4px; }}
  .fill {{ height:100%; background:#2D9C8F; }}
  .badge, .chip {{ display:inline-block; background:#232A33; border:1px solid #35404E; border-radius:4px; padding:1px 6px; font-size:11px; color:#B9C7D6; margin-right:6px; }}
  .sev {{ display:inline-block; color:#111; font-weight:700; border-radius:3px; padding:1px 6px; font-size:11px; margin-right:8px; }}
  .card {{ background:#1A1F25; border:1px solid #2B333D; border-radius:6px; padding:12px 14px; margin-bottom:12px; }}
  .card-hdr {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:8px; }}
  .muted {{ color:#8F9EAD; font-size:12px; }}
  .img-row {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:8px; }}
  figure {{ margin:0; background:#121519; border:1px solid #2B333D; border-radius:4px; padding:6px; }}
  figure img {{ max-width:240px; max-height:240px; display:block; }}
  figcaption {{ font-size:11px; color:#8F9EAD; text-align:center; margin-top:4px; }}
  ul {{ margin:6px 0; padding-left:20px; font-size:12px; color:#B3C0CE; }}
</style>
</head>
<body>
  <h1>Forge3D Inspection Report</h1>
  <div class="meta">
    Report ID: {esc(report.report_id)} &nbsp;|&nbsp;
    Project: {esc(report.project_name or 'N/A')} &nbsp;|&nbsp;
    Asset: {esc(Path(report.mesh_path).name)} &nbsp;|&nbsp;
    Category: {esc(report.asset_category.value.title())} &nbsp;|&nbsp;
    Mode: {esc(report.inspection_mode)} &nbsp;|&nbsp;
    VLM: {esc(report.vision_model_id or 'Not run')} ({esc(report.vision_status)}) &nbsp;|&nbsp;
    Generated: {esc(report.created_at)}
  </div>
  <h2>Geometry Summary</h2>
  {geo_block or '<p class="muted">No geometry inspection data recorded.</p>'}
  <h2>Quality Indicators</h2>
  <table>
    <thead><tr><th>Indicator</th><th>Value</th><th>Basis</th><th>Score</th><th>Explanation</th></tr></thead>
    <tbody>{''.join(indicator_rows)}</tbody>
  </table>
  <h2>Findings ({len(report.findings)})</h2>
  {''.join(finding_cards) or '<p class="muted">No findings reported.</p>'}
</body>
</html>
"""
    atomic_write_text(target, doc, keep_backup=False)
    return target
