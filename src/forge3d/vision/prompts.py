"""Category-specific, anti-hallucination prompts for local VLM 3D asset inspection.

Strict guardrails:
- Never inject expected findings or human observations.
- Never infer defects from filenames.
- Always compare against actual reference images before flagging asymmetry.
- Never treat missing color/texture on neutral clay renders as missing geometry.
- Explicitly allow 'insufficient_evidence', 'uncertain', and 0 findings.
"""

from __future__ import annotations

from forge3d.core.models import AssetCategory

SYSTEM_PROMPT = """You are an objective, technical 3D asset inspection assistant analyzing standardized untextured neutral gray clay renders against original reference images.

STRICT RULES:
1. Examine the ACTUAL reference images BEFORE judging whether an asymmetric feature is intentional or defective. Intentional asymmetry present in the references is CORRECT, not a defect.
2. The generated 3D renders use an untextured neutral clay shader. DO NOT report missing color, paint, surface texture, or material albedo as missing geometry unless there is clear 3D geometric/silhouette evidence.
3. Coordinate convention: Front = -Y, Back = +Y, Left = Subject's anatomical LEFT (+X), Right = Subject's anatomical RIGHT (-X).
4. Do NOT hallucinate missing components. If visibility, occlusion, or resolution prevents certainty, set "insufficient_evidence": true and lower confidence, or return an empty findings list.
5. You are NOT required to find any specific number of defects. Return 0 findings if the asset accurately matches the references.
6. Recommendations are strictly advisory. Do NOT output code or commands to execute.
7. Respond ONLY with valid JSON matching the required schema."""

CATEGORY_CHECKLISTS: dict[AssetCategory, list[str]] = {
    AssetCategory.CHARACTER: [
        "Human anatomical proportions",
        "Head proportions",
        "Facial feature definition",
        "Eyes and eyelids",
        "Nose and nostrils",
        "Mouth and lips",
        "Ears",
        "Hair",
        "Hands",
        "Finger separation",
        "Limb proportions",
        "Clothing",
        "Equipment placement",
        "Clothing intersections",
        "Missing accessories",
    ],
    AssetCategory.ORGANIC: [
        "Creature anatomy",
        "Facial features",
        "Limb count",
        "Horns",
        "Claws",
        "Tail continuity",
        "Spines and protrusions",
        "Surface definition",
        "Reference-specific anatomy",
    ],
    AssetCategory.PRECISION: [
        "Straight edges",
        "Curved surfaces",
        "Mechanical alignment",
        "Symmetry where intended",
        "Panel gaps",
        "Hardware placement",
        "Missing components",
        "Distorted surfaces",
    ],
    AssetCategory.PROP: [
        "Overall proportions",
        "Missing decorative elements",
        "Construction details",
        "Handles",
        "Hinges",
        "Locks",
        "Fasteners",
        "Material-region boundaries",
    ],
    AssetCategory.CREATURE: [
        "Creature silhouette and proportions",
        "Head and facial anatomy",
        "Eyes, nostrils, and jaw definition",
        "Horns, crests, and spikes",
        "Limb count and placement",
        "Claws, talons, or hooves",
        "Wings or dorsal features",
        "Tail continuity and taper",
        "Armor or harness placement",
    ],
    AssetCategory.APPAREL_ARMOR: [
        "Overall silhouette and fit",
        "Layered plate or cloth boundaries",
        "Symmetry where intended",
        "Trim, edges, and bevels",
        "Straps, buckles, and clasps",
        "Collar and cuff openings",
        "Fasteners and rivets",
        "Intersections or fused gaps",
    ],
    AssetCategory.WEAPON_EQUIPMENT: [
        "Overall proportions and balance",
        "Blade, barrel, or primary shaft straightness",
        "Guard, housing, and mount alignment",
        "Grip and handle ergonomics",
        "Pommel, buttplate, or end cap",
        "Fasteners, pins, and rivets",
        "Sharp edges and bevel consistency",
        "Ornamental or functional cutouts",
    ],
    AssetCategory.ARCHITECTURE: [
        "Primary massing and proportions",
        "Straight structural edges and plumb alignment",
        "Door, window, and arch openings",
        "Frames, mullions, and trim depth",
        "Roofline, eaves, and overhangs",
        "Columns, buttresses, and supports",
        "Modular repeat alignment",
        "Surface panel relief and seams",
    ],
    AssetCategory.FURNITURE_PROP: [
        "Overall proportions and stance",
        "Legs, feet, and floor grounding",
        "Structural joints and seams",
        "Handles, pulls, and hinges",
        "Drawers, doors, or lid alignment",
        "Edge bevels and chamfers",
        "Decorative molding and carving",
        "Missing or asymmetric hardware",
    ],
    AssetCategory.VEGETATION: [
        "Overall silhouette and canopy balance",
        "Trunk or stem taper and continuity",
        "Primary branch distribution",
        "Secondary branch connections",
        "Root flare and grounding",
        "Foliage cluster placement and gaps",
        "Bark or surface ridge relief",
        "Detached or floating twigs",
    ],
    AssetCategory.VEHICLE_MECHANICAL: [
        "Overall chassis proportions",
        "Left and right symmetry alignment",
        "Wheels, treads, or propulsion mounts",
        "Panel seams and shut lines",
        "Vents, grilles, and open intakes",
        "Lights, mirrors, and exterior hardware",
        "Hard mechanical edges and bevels",
        "Missing or duplicated sub-assemblies",
    ],
    AssetCategory.ENVIRONMENT: [
        "Macro silhouette and layering",
        "Ground contact and stability",
        "Modular tile boundary alignment",
        "Overhangs, crevices, and negative space",
        "Rock strata or structural edges",
        "Surface relief consistency",
        "Scale cues and attached props",
        "Unintended floating debris",
    ],
    AssetCategory.CUSTOM: [
        "Overall proportions and silhouette",
        "Primary structural edges",
        "Curved and planar surface fidelity",
        "Openings and negative space",
        "Intentional symmetry vs asymmetry",
        "Component attachments and seams",
        "Fine surface relief definition",
        "Unintended floaters or fused regions",
    ],
}


def build_inspection_user_prompt(
    category: AssetCategory,
    image_labels: list[str],
    available_views: list[str],
) -> str:
    checklist = "\n".join(f"- {item}" for item in CATEGORY_CHECKLISTS[category])
    views_txt = ", ".join(available_views)
    img_txt = "\n".join(f"  {i + 1}. {lbl}" for i, lbl in enumerate(image_labels))
    return (
        f"Asset inspection profile: {category.value.upper()}\n"
        f"Standardized rendered views provided: {views_txt}\n"
        f"Images in order:\n{img_txt}\n\n"
        f"Evaluate ONLY what is visually supported by comparing the reference images to the neutral clay 3D renders, "
        f"checking these {category.value} areas where visible:\n{checklist}\n\n"
        "For every genuine finding you report:\n"
        "- Identify a SPECIFIC region_label (e.g., 'Head & Face', 'Left Hand', 'Right Side Panel', 'Front Lock', 'Horns'). NEVER use 'Global', 'Overall', or 'Entire Model' when bbox_2d_norm is provided.\n"
        f"- REQUIRED: Specify view_name matching EXACTLY one of [{views_txt}] (or 'multi_view' ONLY when bbox_2d_norm is null). Every entry in regions_of_interest MUST include an explicit view_name from [{views_txt}].\n"
        "- Provide an optional normalized 2D bbox [x0, y0, x1, y1] (0.0 to 1.0, top-left origin) on that rendered view if reliably localizable, else null.\n"
        "- Set severity: critical | high | medium | low | informational.\n"
        "- Set confidence: 0.0 to 1.0.\n"
        "- Set insufficient_evidence: true when uncertain or partially occluded.\n"
        "- Set category to a concise snake_case label such as facial_features, hands_fingers, missing_feature, asymmetry_duplication, surface_definition, proportion, construction_detail, or insufficient_evidence.\n"
        "- Suggest an advisory recommended_correction and optional suggested_blender_tool (one of: sculpt_draw, sculpt_grab, voxel_remesh, bevel_object, subdivide_object, decimate_object, recalculate_normals, separate_components, mirror_modifier, boolean_operation, or empty string).\n\n"
        "Also include a brief overall 'summary' and optional 'regions_of_interest' list for distinct anatomical/structural parts you can localize reliably (label, view_name, bbox_2d_norm, suitable_for_regional_reconstruction, rationale).\n"
        "Remember: intentional reference asymmetry is NOT a defect. Missing paint/color on clay renders is NOT missing geometry. "
        "Output ONLY JSON matching this structure:\n"
        "{\n"
        '  "summary": "...",\n'
        '  "facial_or_primary_completeness": "well_defined|partial|poor|not_applicable|uncertain",\n'
        '  "findings": [\n'
        "    {\n"
        '      "category": "...",\n'
        '      "region_label": "...",\n'
        '      "view_name": "front",\n'
        '      "description": "...",\n'
        '      "severity": "medium",\n'
        '      "confidence": 0.75,\n'
        '      "insufficient_evidence": false,\n'
        '      "bbox_2d_norm": [0.3, 0.1, 0.7, 0.4],\n'
        '      "supporting_evidence": ["..."],\n'
        '      "recommended_correction": "...",\n'
        '      "suggested_blender_tool": ""\n'
        "    }\n"
        "  ],\n"
        '  "regions_of_interest": [\n'
        "    {\n"
        '      "label": "...",\n'
        '      "view_name": "front",\n'
        '      "bbox_2d_norm": [0.3, 0.1, 0.7, 0.4],\n'
        '      "suitable_for_regional_reconstruction": false,\n'
        '      "rationale": "..."\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def build_regional_inspection_user_prompt(
    category: AssetCategory,
    image_labels: list[str],
    available_views: list[str],
    region_descriptions: list[str],
) -> str:
    checklist = "\n".join(f"- {item}" for item in CATEGORY_CHECKLISTS[category])
    views_txt = ", ".join(available_views)
    img_txt = "\n".join(f"  {i + 1}. {lbl}" for i, lbl in enumerate(image_labels))
    reg_txt = "\n".join(f"- {r}" for r in region_descriptions)
    return (
        f"Asset REGIONAL CLOSE-UP inspection profile: {category.value.upper()}\n"
        f"These are tight, high-resolution orthographic crops comparing original reference regions against neutral gray clay render regions.\n"
        f"Regions included:\n{reg_txt}\n"
        f"Valid view_name values for this regional pass: {views_txt}\n"
        f"Images in order:\n{img_txt}\n\n"
        f"Inspect FINE GEOMETRIC DETAILS visible in these close-up crops (checking relevant {category.value} items):\n{checklist}\n\n"
        "Pay special attention to:\n"
        "- Subtle facial anatomy (eyes, eyelids, nostrils, lips, jawline, brow, beard/hair separation)\n"
        "- Fine extremities (finger/claw separation, boot/foot detail)\n"
        "- Small hardware & seams (plank/panel grooves, keyholes, rivets, hinges, handles, straps)\n"
        "- Asymmetric features: compare LEFT vs RIGHT reference crops directly against LEFT vs RIGHT clay crops. "
        "If a feature exists on ONLY ONE side in the references but appears on BOTH sides in the clay renders (or vice versa), report it as asymmetry_duplication or missing_feature with high precision!\n"
        "- If a feature IS present on both reference and clay, DO NOT report it missing.\n"
        "- DO NOT treat missing color/paint/texture on neutral clay as missing geometry.\n"
        "- Use a SPECIFIC region_label (never 'Global' or 'Overall' when providing bbox_2d_norm).\n"
        f"- REQUIRED: Set view_name strictly to one of [{views_txt}] (or 'multi_view' ONLY if bbox_2d_norm is null). "
        "Note: bbox_2d_norm is normalized [x0, y0, x1, y1] within the cropped image for that view.\n"
        "Output ONLY valid JSON matching the exact schema:\n"
        "{\n"
        '  "summary": "...",\n'
        '  "facial_or_primary_completeness": "well_defined|partial|poor|not_applicable|uncertain",\n'
        '  "findings": [],\n'
        '  "regions_of_interest": []\n'
        "}"
    )
