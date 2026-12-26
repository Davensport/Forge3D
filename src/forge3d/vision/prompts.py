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
        "- Identify the specific region_label (e.g., 'Head & Face', 'Left Hand', 'Left Side', 'Front Lock').\n"
        "- Specify view_name matching one of the provided views.\n"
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
        '  "regions_of_interest": []\n'
        "}"
    )
