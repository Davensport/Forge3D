"""Recursive hierarchical component decomposition engine (bounded, asset-agnostic).

Transforms flat detected component candidates into a nested editable tree honoring:
  - `basic`: major visible masses, minimal subdivision
  - `functional`: independent moving/gameplay parts with proper pivots & sockets
  - `detailed`: individual construction elements (spokes, rims, tires, hubs, caps, rivets, drawer sub-parts, bottle glass/liquid/cork, book covers/pages)
  - `maximum`: deepest practical reconstruction including inferred brackets/fasteners/sub-assemblies

Enforces hard recursion depth bound (`MAX_DEPTH = 4`) and terminates cleanly at
parametric reusable construction units (never invokes AI inference per rivet!).
"""

from __future__ import annotations

import math
from typing import Any

from forge3d.components.schemas import (
    ArticulationSpec,
    ComponentDetectionReport,
    ComponentHierarchySpec,
    ComponentMaterialProfile,
    ConstructionDetailLevel,
    DetectedComponentCandidate,
)

MAX_DECOMPOSITION_DEPTH = 4


def _dims_from_bounds(bmin: list[float], bmax: list[float]) -> list[float]:
    return [round(abs(float(bmax[i]) - float(bmin[i])), 5) for i in range(3)]


def _expand_wheel_children(
    cand: DetectedComponentCandidate,
    detail: ConstructionDetailLevel,
    depth: int,
) -> list[ComponentHierarchySpec]:
    """Expand a wheel into rim, tire, hub sub-assembly, individual spokes, and individual fasteners."""
    if detail in ("basic", "functional") or depth >= MAX_DECOMPOSITION_DEPTH:
        return []
    ep = cand.extra_params or {}
    radius = float(ep.get("radius", 0.40))
    width = float(ep.get("width", 0.09))
    spoke_count = max(4, min(16, int(ep.get("spoke_count", 8))))
    rim_t = float(ep.get("rim_thickness", radius * 0.15))
    tire_t = float(ep.get("iron_tire_thickness", radius * 0.04))
    hub_r = float(ep.get("hub_radius", radius * 0.22))
    side = str(ep.get("side", "left"))
    pk = cand.candidate_key

    children: list[ComponentHierarchySpec] = [
        ComponentHierarchySpec(
            key=f"{pk}_wooden_rim",
            name="Wooden Rim",
            role_tag="wheel_rim",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Mathematically circular chamfered felloe ring with tangential timber grain UVs.",
            alternative_strategy="hybrid_ai_procedural",
            dimensions_est=[round(width, 4), round(radius * 2.0, 4), round(radius * 2.0, 4)],
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wheel_wood"),
            provenance="automatic_detected",
            confidence=cand.confidence,
        ),
        ComponentHierarchySpec(
            key=f"{pk}_iron_tire",
            name="Iron Tire",
            role_tag="iron_tire",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Precision circular beveled forged-iron band wrapping wooden rim.",
            alternative_strategy="procedural_precision",
            dimensions_est=[round(width * 1.09, 4), round(radius * 2.0, 4), round(radius * 2.0, 4)],
            material_profile=ComponentMaterialProfile(material_kind="forged_iron", shared_material_id="mat_iron"),
            provenance="automatic_detected",
            confidence=cand.confidence,
        ),
        ComponentHierarchySpec(
            key=f"{pk}_hub_assembly",
            name="Hub Assembly",
            role_tag="wheel_hub",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Multi-tier turned wooden hub barrel with iron compression bands, outward cap & inward axle socket.",
            dimensions_est=[round(width * 1.9, 4), round(hub_r * 2.1, 4), round(hub_r * 2.1, 4)],
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood_dark"),
            provenance="automatic_detected",
            confidence=cand.confidence,
            children=[
                ComponentHierarchySpec(
                    key=f"{pk}_hub_barrel",
                    name="Hub Barrel",
                    role_tag="hub_barrel",
                    parent_key=f"{pk}_hub_assembly",
                    depth=min(MAX_DECOMPOSITION_DEPTH, depth + 2),
                    detail_tier=detail,
                    strategy="parametric_component",
                    strategy_reason="Lathed barrel profile matching axle radius and spoke tenons.",
                    dimensions_est=[round(width * 1.88, 4), round(hub_r * 2.1, 4), round(hub_r * 2.1, 4)],
                    material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood_dark"),
                    provenance="automatic_detected",
                ),
                ComponentHierarchySpec(
                    key=f"{pk}_outer_cap",
                    name="Outer Metal Cap",
                    role_tag="hub_cap",
                    parent_key=f"{pk}_hub_assembly",
                    depth=min(MAX_DECOMPOSITION_DEPTH, depth + 2),
                    detail_tier=detail,
                    strategy="parametric_component",
                    strategy_reason=f"Forged domed cap facing outward ({'+X' if side == 'left' else '-X'}).",
                    dimensions_est=[round(0.045, 4), round(hub_r * 1.4, 4), round(hub_r * 1.4, 4)],
                    material_profile=ComponentMaterialProfile(material_kind="forged_iron", shared_material_id="mat_iron"),
                    provenance="inferred",
                ),
                ComponentHierarchySpec(
                    key=f"{pk}_axle_socket",
                    name="Inner Axle Socket",
                    role_tag="axle_socket",
                    parent_key=f"{pk}_hub_assembly",
                    depth=min(MAX_DECOMPOSITION_DEPTH, depth + 2),
                    detail_tier=detail,
                    strategy="parametric_component",
                    strategy_reason=f"Inward-facing recessed axle bore collar ({'-X' if side == 'left' else '+X'}).",
                    dimensions_est=[round(0.040, 4), round(hub_r * 1.15, 4), round(hub_r * 1.15, 4)],
                    material_profile=ComponentMaterialProfile(material_kind="forged_iron", shared_material_id="mat_iron"),
                    provenance="inferred",
                ),
            ],
        ),
    ]

    # Spokes group (1 shared beveled spoke definition × spoke_count instances!)
    spoke_len = max(0.08, (radius - tire_t - rim_t) - hub_r * 0.85)
    spokes_children = [
        ComponentHierarchySpec(
            key=f"{pk}_spoke_{i + 1:02d}",
            name=f"Spoke {i + 1:02d}",
            role_tag="spoke",
            parent_key=f"{pk}_spokes",
            depth=min(MAX_DECOMPOSITION_DEPTH, depth + 2),
            detail_tier=detail,
            strategy="instanced_repetition",
            strategy_reason="Shared sculpted beveled spoke definition instanced radially with subtle per-instance UV variation.",
            alternative_strategy="parametric_component",
            instance_group=f"spoke_def_{pk}",
            instance_count=1,
            dimensions_est=[round(width * 0.52, 4), round(radius * 0.072, 4), round(spoke_len, 4)],
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wheel_wood"),
            provenance="automatic_detected" if ep.get("spoke_provenance") == "automatic_detected" else "inferred",
            confidence=cand.confidence,
        )
        for i in range(spoke_count)
    ]
    children.append(
        ComponentHierarchySpec(
            key=f"{pk}_spokes",
            name=f"Spokes ({spoke_count})",
            role_tag="spoke_group",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="instanced_repetition",
            strategy_reason=f"Radial array of {spoke_count} individually selectable linked spoke instances.",
            instance_group=f"spoke_def_{pk}",
            instance_count=spoke_count,
            dimensions_est=[round(width * 0.52, 4), round(radius * 1.6, 4), round(radius * 1.6, 4)],
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wheel_wood"),
            provenance="automatic_detected" if ep.get("spoke_provenance") == "automatic_detected" else "inferred",
            children=spokes_children,
        )
    )

    # Fasteners / Rivets group (1 shared domed forged rivet mesh × N instances!)
    rivet_count = spoke_count * 2
    rivet_children = [
        ComponentHierarchySpec(
            key=f"{pk}_rivet_{i + 1:02d}",
            name=f"Rivet {i + 1:02d}",
            role_tag="rivet",
            parent_key=f"{pk}_fasteners",
            depth=min(MAX_DECOMPOSITION_DEPTH, depth + 2),
            detail_tier=detail,
            strategy="instanced_repetition",
            strategy_reason="Parametric domed forged rivet instanced around iron tire (zero AI inference cost per rivet).",
            instance_group="rivet_def_shared",
            instance_count=1,
            dimensions_est=[0.016, 0.016, 0.010],
            material_profile=ComponentMaterialProfile(material_kind="forged_iron", shared_material_id="mat_iron"),
            provenance="inferred",
            confidence=0.80,
        )
        for i in range(rivet_count)
    ]
    children.append(
        ComponentHierarchySpec(
            key=f"{pk}_fasteners",
            name=f"Fasteners ({rivet_count} Rivets)",
            role_tag="fastener_group",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="instanced_repetition",
            strategy_reason=f"{rivet_count} individually selectable linked forged-iron rivet instances.",
            instance_group="rivet_def_shared",
            instance_count=rivet_count,
            dimensions_est=[round(width, 4), round(radius * 2.02, 4), round(radius * 2.02, 4)],
            material_profile=ComponentMaterialProfile(material_kind="forged_iron", shared_material_id="mat_iron"),
            provenance="inferred",
            children=rivet_children,
        )
    )
    return children


def _expand_drawer_children(
    cand: DetectedComponentCandidate,
    detail: ConstructionDetailLevel,
    depth: int,
) -> list[ComponentHierarchySpec]:
    if detail in ("basic", "functional") or depth >= MAX_DECOMPOSITION_DEPTH:
        return []
    pk = cand.candidate_key
    dims = _dims_from_bounds(cand.bounds_min_blender, cand.bounds_max_blender)
    return [
        ComponentHierarchySpec(
            key=f"{pk}_box",
            name="Hollow Drawer Box",
            role_tag="drawer_box",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="5-sided hollow wooden interior visible when drawer slides open.",
            dimensions_est=dims,
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood_dark"),
            provenance="inferred",
        ),
        ComponentHierarchySpec(
            key=f"{pk}_front",
            name="Drawer Front Panel",
            role_tag="drawer_front",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Beveled oak front panel harmonized with main workbench structure.",
            dimensions_est=[dims[0], 0.04, dims[2]],
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood"),
            provenance="inferred",
        ),
        ComponentHierarchySpec(
            key=f"{pk}_handle",
            name="Brass Bail Handle",
            role_tag="drawer_handle",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Proud antique-brass backplate and bail pull handle.",
            dimensions_est=[round(dims[0] * 0.25, 4), 0.036, round(dims[2] * 0.35, 4)],
            material_profile=ComponentMaterialProfile(material_kind="brass_gold", shared_material_id="mat_brass"),
            provenance="inferred",
        ),
    ]


def _expand_bottle_children(
    cand: DetectedComponentCandidate,
    detail: ConstructionDetailLevel,
    depth: int,
) -> list[ComponentHierarchySpec]:
    if detail in ("basic", "functional") or depth >= MAX_DECOMPOSITION_DEPTH:
        return []
    pk = cand.candidate_key
    dims = _dims_from_bounds(cand.bounds_min_blender, cand.bounds_max_blender)
    lrgb = list((cand.extra_params or {}).get("liquid_rgb") or [0.2, 0.7, 0.3])
    return [
        ComponentHierarchySpec(
            key=f"{pk}_glass",
            name="Glass Vessel",
            role_tag="bottle_glass",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Lathed translucent glass bottle shell.",
            dimensions_est=dims,
            material_profile=ComponentMaterialProfile(material_kind="glass_transparent", transmission=0.88, alpha=0.18, ior=1.50),
            provenance="inferred",
        ),
        ComponentHierarchySpec(
            key=f"{pk}_liquid",
            name="Liquid Volume",
            role_tag="bottle_liquid",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Separate interior colored liquid volume for physically distinct shading.",
            dimensions_est=[round(dims[0] * 0.85, 4), round(dims[1] * 0.85, 4), round(dims[2] * 0.55, 4)],
            material_profile=ComponentMaterialProfile(material_kind="liquid_colored", base_color_rgb=lrgb, emission_rgb=lrgb, emission_strength=0.35),
            provenance="inferred",
        ),
        ComponentHierarchySpec(
            key=f"{pk}_cork",
            name="Cork Stopper",
            role_tag="bottle_cork",
            parent_key=pk,
            depth=depth + 1,
            detail_tier=detail,
            strategy="parametric_component",
            strategy_reason="Tapered matte cork stopper seated in bottle neck.",
            dimensions_est=[round(dims[0] * 0.35, 4), round(dims[1] * 0.35, 4), round(dims[2] * 0.14, 4)],
            material_profile=ComponentMaterialProfile(material_kind="wood", base_color_rgb=[0.58, 0.42, 0.24], roughness=0.92),
            provenance="inferred",
        ),
    ]


def _expand_role_children(
    cand: DetectedComponentCandidate,
    detail: ConstructionDetailLevel,
    depth: int,
) -> list[ComponentHierarchySpec]:
    r = cand.role_tag.lower()
    if r == "wheel":
        return _expand_wheel_children(cand, detail, depth)
    if r == "drawer":
        return _expand_drawer_children(cand, detail, depth)
    if r == "bottle":
        return _expand_bottle_children(cand, detail, depth)
    if r == "mortar" and detail in ("detailed", "maximum") and depth < MAX_DECOMPOSITION_DEPTH:
        pk = cand.candidate_key
        dims = _dims_from_bounds(cand.bounds_min_blender, cand.bounds_max_blender)
        return [
            ComponentHierarchySpec(
                key=f"{pk}_bowl", name="Stone Mortar Bowl", role_tag="mortar_bowl", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Lathed carved granite bowl.", dimensions_est=dims,
                material_profile=ComponentMaterialProfile(material_kind="stone"), provenance="inferred",
            ),
            ComponentHierarchySpec(
                key=f"{pk}_pestle", name="Stone Pestle", role_tag="pestle", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Independent movable stone pestle.", dimensions_est=[0.04, 0.04, round(dims[2] * 1.15, 4)],
                material_profile=ComponentMaterialProfile(material_kind="stone"), provenance="inferred",
            ),
        ]
    if r == "book" and detail in ("detailed", "maximum") and depth < MAX_DECOMPOSITION_DEPTH:
        pk = cand.candidate_key
        dims = _dims_from_bounds(cand.bounds_min_blender, cand.bounds_max_blender)
        return [
            ComponentHierarchySpec(
                key=f"{pk}_cover", name="Book Covers", role_tag="book_cover", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Bound leather cover resting flat on desk.", dimensions_est=dims,
                material_profile=ComponentMaterialProfile(material_kind="leather"), provenance="inferred",
            ),
            ComponentHierarchySpec(
                key=f"{pk}_pages", name="Page Block", role_tag="book_pages", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Open arched parchment page block with clean manuscript texture.",
                dimensions_est=[round(dims[0] * 0.92, 4), round(dims[1] * 0.90, 4), round(dims[2] * 0.72, 4)],
                material_profile=ComponentMaterialProfile(material_kind="parchment"), provenance="inferred",
            ),
        ]
    if r == "candleholder" and detail in ("detailed", "maximum") and depth < MAX_DECOMPOSITION_DEPTH:
        pk = cand.candidate_key
        dims = _dims_from_bounds(cand.bounds_min_blender, cand.bounds_max_blender)
        return [
            ComponentHierarchySpec(
                key=f"{pk}_holder", name="Brass Holder", role_tag="candle_holder", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Turned brass saucer and stem.", dimensions_est=dims,
                material_profile=ComponentMaterialProfile(material_kind="brass_gold"), provenance="inferred",
            ),
            ComponentHierarchySpec(
                key=f"{pk}_wax", name="Wax Candle", role_tag="candle_wax", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Ivory beeswax cylinder.", dimensions_est=[0.04, 0.04, round(dims[2] * 0.55, 4)],
                material_profile=ComponentMaterialProfile(material_kind="parchment", base_color_rgb=[0.94, 0.89, 0.76]), provenance="inferred",
            ),
            ComponentHierarchySpec(
                key=f"{pk}_flame", name="Candle Flame", role_tag="candle_flame", parent_key=pk,
                depth=depth + 1, detail_tier=detail, strategy="parametric_component",
                strategy_reason="Warm emissive flame teardrop.", dimensions_est=[0.02, 0.02, 0.045],
                material_profile=ComponentMaterialProfile(material_kind="emissive_flame", emission_rgb=[1.0, 0.62, 0.16], emission_strength=6.0), provenance="inferred",
            ),
        ]
    return []


def build_recursive_hierarchy(
    detection: ComponentDetectionReport,
    *,
    construction_detail: ConstructionDetailLevel = "detailed",
    detail_overrides_by_key: dict[str, ConstructionDetailLevel] | None = None,
) -> list[ComponentHierarchySpec]:
    """Convert flat detection candidates into a bounded recursive ComponentHierarchySpec tree."""
    overrides = detail_overrides_by_key or {}
    nodes_by_key: dict[str, ComponentHierarchySpec] = {}
    root_keys: list[str] = []

    for cand in detection.candidates:
        if not cand.selected_for_reconstruction:
            continue
        eff_detail = overrides.get(cand.candidate_key, construction_detail)
        # Map basic mode to minimal subdivision (still keep root + major moving masses)
        if eff_detail == "basic" and cand.role_tag in ("frame", "scroll", "book_stack"):
            continue
        spec = ComponentHierarchySpec(
            key=cand.candidate_key,
            name=cand.name,
            role_tag=cand.role_tag,
            parent_key=cand.parent_key,
            depth=0 if not cand.parent_key else 1,
            detail_tier=eff_detail,
            strategy="selective_extraction" if cand.suggested_method == "mesh_extraction" else (
                "symmetry_replication" if cand.suggested_method == "symmetric_instance" else "parametric_component"
            ),
            strategy_reason=cand.strategy_justification or f"Selected for {cand.role_tag} construction.",
            symmetry_pair_key=cand.symmetry_pair_key,
            dimensions_est=_dims_from_bounds(cand.bounds_min_blender, cand.bounds_max_blender),
            dimensions_is_inferred=True,
            articulation=cand.articulation.model_copy(deep=True),
            material_profile=cand.material_profile.model_copy(deep=True),
            reference_evidence=list(cand.evidence),
            confidence=cand.confidence,
            provenance=cand.provenance,
            extra_params=dict(cand.extra_params or {}),
        )
        # Avoid expanding symmetric right-wheel duplicate as a second unique definition when instanced;
        # still mirror selectable child nodes referencing shared spoke/rivet definitions!
        spec.children = _expand_role_children(cand, eff_detail, spec.depth)
        nodes_by_key[cand.candidate_key] = spec

    # Link parent-child tree safely (guard against cycles & missing parents)
    for k, node in nodes_by_key.items():
        pk = node.parent_key
        if pk and pk in nodes_by_key and pk != k:
            parent = nodes_by_key[pk]
            # Normalize depth cleanly without exceeding MAX_DECOMPOSITION_DEPTH
            if parent.depth + 1 <= MAX_DECOMPOSITION_DEPTH:
                parent.children.append(node)
            else:
                root_keys.append(k)
        else:
            root_keys.append(k)

    def _fix_depths(node: ComponentHierarchySpec, d: int) -> None:
        node.depth = min(MAX_DECOMPOSITION_DEPTH, d)
        for ch in node.children:
            _fix_depths(ch, d + 1)

    roots = [nodes_by_key[k] for k in root_keys]
    for r in roots:
        _fix_depths(r, 0)
    return roots


def flatten_hierarchy(roots: list[ComponentHierarchySpec]) -> list[ComponentHierarchySpec]:
    """Depth-first flattened view of a ComponentHierarchySpec tree."""
    out: list[ComponentHierarchySpec] = []
    stack = list(reversed(roots))
    while stack:
        cur = stack.pop()
        out.append(cur)
        for ch in reversed(cur.children):
            stack.append(ch)
    return out
