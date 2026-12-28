"""Component generation strategy selector & assembly-wide triangle/texture budget engine.

Honors:
  - Allocates a global triangle budget across UNIQUE component definitions (instanced parts
    add zero unique cost, while reporting both UNIQUE and RENDERED totals honestly!)
  - Never assigns 2048/4096 standalone texture maps to rivets/bolts/tiny fasteners
  - Flags budget vs construction-detail conflicts clearly without silently dropping required parts
"""

from __future__ import annotations

from forge3d.components.decomposition import flatten_hierarchy
from forge3d.components.schemas import (
    ComponentHierarchySpec,
    ComponentStrategyKind,
    ConstructionDetailLevel,
    QualityPriority,
)

# Relative triangle-allocation weights per construction role
_ROLE_WEIGHTS: dict[str, float] = {
    "cargo_body": 10.0,
    "structure": 10.0,
    "upper_body": 5.0,
    "base": 4.0,
    "lid": 3.5,
    "wheel": 2.4,
    "wheel_rim": 1.2,
    "iron_tire": 0.8,
    "wheel_hub": 0.8,
    "hub_barrel": 0.5,
    "hub_cap": 0.25,
    "axle_socket": 0.20,
    "spoke": 0.22,
    "rivet": 0.04,
    "axle": 0.65,
    "frame": 0.70,
    "handle": 0.45,
    "drawer": 0.75,
    "drawer_box": 0.35,
    "drawer_front": 0.25,
    "drawer_handle": 0.12,
    "blade": 1.4,
    "crossguard": 1.6,
    "grip": 1.2,
    "pommel": 1.0,
    "gemstone": 0.18,
    "bottle": 0.55,
    "bottle_glass": 0.30,
    "bottle_liquid": 0.15,
    "bottle_cork": 0.08,
    "mortar": 0.50,
    "mortar_bowl": 0.35,
    "pestle": 0.15,
    "book": 0.65,
    "book_cover": 0.25,
    "book_pages": 0.40,
    "candleholder": 0.40,
    "candle_holder": 0.22,
    "candle_wax": 0.12,
    "candle_flame": 0.05,
    "scroll": 0.35,
    "chest": 0.85,
    "book_stack": 0.45,
}

_SMALL_FASTENER_ROLES = {"rivet", "bolt", "pin", "fastener", "fastener_group", "spoke_group"}
_GROUP_CONTAINER_ROLES = {"spoke_group", "fastener_group", "wheel_hub"}


def select_component_strategy(node: ComponentHierarchySpec) -> tuple[ComponentStrategyKind, str, str]:
    """Select the optimal generation strategy, justification, and alternative strategy."""
    r = node.role_tag.lower()
    if node.provenance == "user_defined":
        return "user_replacement", "Explicitly overridden or supplied by the user.", "selective_extraction"
    if node.provenance == "library_reused":
        return "library_reuse", "Retrieved from reusable local ComponentLibrary.", "parametric_component"
    if node.symmetry_pair_key and node.key.endswith("_right") and r == "wheel":
        return "symmetry_replication", "Symmetrical linked counterpart sharing unique wheel mesh & materials.", "independent_ai"
    if r in ("rivet", "bolt", "pin"):
        return "instanced_repetition", "Parametric domed fastener instanced cleanly (zero AI inference per rivet).", "parametric_component"
    if r == "spoke":
        return "instanced_repetition", "Single high-detail beveled spoke definition instanced radially with subtle UV variation.", "parametric_component"
    if r in ("wheel_rim", "iron_tire", "hub_barrel", "hub_cap", "axle_socket", "axle", "drawer_box", "drawer_front", "drawer_handle"):
        return "parametric_component", "Precision mathematically exact profile guarantees circularity, fit & clean UVs.", "hybrid_ai_procedural"
    if r in ("bottle_glass", "bottle_liquid", "bottle_cork", "mortar_bowl", "pestle", "candle_holder", "candle_wax", "candle_flame"):
        return "parametric_component", "Clean revolved/lathed silhouette enables physically distinct glass/liquid/stone/wax materials.", "independent_ai"
    if r in ("cargo_body", "structure", "crossguard", "grip", "pommel", "base", "upper_body", "lid"):
        return "selective_extraction", "Preserves rich original AI surface detail, bevels, wood grain & 2K PBR while cleanly repairing exposed mounts.", "hybrid_ai_procedural"
    if r == "wheel":
        return "hybrid_ai_procedural", "Assembled from precision parametric rim/tire/hub plus radially instanced spokes & rivets matching master palette.", "independent_ai"
    if r == "blade":
        return "hybrid_ai_procedural", "Sharp straight fullered diamond blade harmonized with original hilt metal palette.", "selective_extraction"
    return "procedural_precision", "Clean beveled construction matching measured 3D proportions & master material palette.", "independent_ai"


def allocate_hierarchy_budgets_and_strategies(
    roots: list[ComponentHierarchySpec],
    *,
    total_target_triangles: int = 70000,
    base_texture_resolution: int = 2048,
    quality_priority: QualityPriority = "balanced",
    construction_detail: ConstructionDetailLevel = "detailed",
) -> tuple[int, int, list[str]]:
    """Assign strategies, unique triangle budgets, and sensible texture resolutions across tree.

    Returns `(unique_triangle_total, rendered_triangle_total, warnings)`.
    """
    all_nodes = flatten_hierarchy(roots)
    warnings: list[str] = []
    if not all_nodes:
        return 0, 0, warnings

    # Step 1: Assign strategies & sensible texture resolution caps (never 2K/4K per rivet!)
    seen_instance_defs: set[str] = set()
    unique_leaves: list[ComponentHierarchySpec] = []
    for node in all_nodes:
        strat, reason, alt = select_component_strategy(node)
        if not node.strategy_reason:
            node.strategy_reason = reason
        node.strategy = strat
        node.alternative_strategy = alt
        r = node.role_tag.lower()
        if r in _SMALL_FASTENER_ROLES:
            node.texture_resolution = min(512, base_texture_resolution)
        elif r in ("spoke", "hub_cap", "axle_socket", "drawer_handle", "bottle_cork", "candle_flame", "gemstone"):
            node.texture_resolution = min(1024, base_texture_resolution)
        else:
            node.texture_resolution = int(base_texture_resolution)

        # Skip pure container groups when summing unique leaf geometry budgets
        if node.children and r not in ("wheel", "cargo_body", "structure"):
            continue
        if node.children and r == "wheel":
            continue
        if node.strategy == "symmetry_replication":
            continue
        if node.instance_group:
            if node.instance_group in seen_instance_defs:
                continue
            seen_instance_defs.add(node.instance_group)
        unique_leaves.append(node)

    # Step 2: Allocate unique triangle budget proportionally
    budget = max(4000, int(total_target_triangles))
    if quality_priority == "visual_fidelity":
        eff_budget = int(round(budget * 1.15))
    elif quality_priority == "strict_budget":
        eff_budget = int(round(budget * 0.96))
    else:
        eff_budget = budget

    weights = {n.key: _ROLE_WEIGHTS.get(n.role_tag.lower(), 0.6) for n in unique_leaves}
    w_sum = max(sum(weights.values()), 1e-6)
    unique_total = 0
    for n in unique_leaves:
        r = n.role_tag.lower()
        min_tri = 48 if r in _SMALL_FASTENER_ROLES else (180 if r == "spoke" else 240)
        alloc = max(min_tri, int(round(eff_budget * weights[n.key] / w_sum)))
        n.triangle_budget = alloc
        unique_total += alloc

    # Propagate unique definition budgets to matching instanced siblings & compute rendered total
    def_budgets = {n.instance_group: n.triangle_budget for n in unique_leaves if n.instance_group}
    rendered_total = 0
    for node in all_nodes:
        r = node.role_tag.lower()
        if node.children and r in _GROUP_CONTAINER_ROLES:
            continue
        if node.children and r == "wheel":
            continue
        if node.instance_group and node.triangle_budget == 0:
            node.triangle_budget = def_budgets.get(node.instance_group, 80)
        rendered_total += int(node.triangle_budget)

    # Account for right wheel symmetry copy in rendered triangle count
    wheel_left_nodes = [n for n in all_nodes if n.key == "wheel_left"]
    if wheel_left_nodes:
        wl_tris = sum(ch.triangle_budget for ch in flatten_hierarchy(wheel_left_nodes[0].children) if not ch.children)
        rendered_total += wl_tris

    if construction_detail in ("detailed", "maximum") and total_target_triangles < 18000:
        warnings.append(
            f"Budget conflict: {construction_detail.title()} mode with individual spokes/rivets/sub-parts "
            f"needs >= 18,000 tris to avoid degrading silhouettes (requested {total_target_triangles:,}). "
            f"Preserved required individual components; consider raising budget to 45,000–80,000."
        )
    elif rendered_total > int(total_target_triangles * 1.35):
        warnings.append(
            f"Rendered instanced triangles ({rendered_total:,}) exceed target budget ({total_target_triangles:,}) "
            f"while unique geometry stays at {unique_total:,}."
        )

    return unique_total, rendered_total, warnings
