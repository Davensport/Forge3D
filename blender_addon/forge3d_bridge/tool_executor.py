"""Strict allowlist tool dispatcher inside Blender (zero arbitrary exec/eval)."""

from __future__ import annotations

import os
from typing import Any, Callable

import bpy

from . import assembly_ops_bl, asymmetric_test_asset, component_ops, deform_ops, geometry_ops, inspection_render, potion_bottle, repair_ops, texture_ops


def _handle_ping(_params: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "ok",
        "blender_version": bpy.app.version_string,
        "pid": os.getpid(),
        "background": bool(bpy.app.background),
        "scene_name": bpy.context.scene.name,
        "filepath": bpy.data.filepath,
    }


def _handle_get_scene_info(_params: dict[str, Any]) -> dict[str, Any]:
    stats = geometry_ops.inspect_scene_mesh_stats()
    active = bpy.context.view_layer.objects.active
    return {
        "scene_name": bpy.context.scene.name,
        "filepath": bpy.data.filepath,
        "active_object": active.name if active else "",
        **stats,
    }


def _handle_shutdown(_params: dict[str, Any]) -> dict[str, Any]:
    from . import server

    server.request_shutdown()
    return {"shutting_down": True}


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "ping": _handle_ping,
    "get_scene_info": _handle_get_scene_info,
    "reset_scene": lambda p: geometry_ops.reset_scene(),
    "import_model": lambda p: geometry_ops.import_model(
        p["path"],
        bool(p.get("merge_vertices", False)),
        str(p.get("import_shading", "NORMALS")),
    ),
    "import_generated_asset": lambda p: geometry_ops.import_generated_asset(
        p["path"],
        p.get("collection_name", "Forge3D_Generated"),
        bool(p.get("assign_clay_material", True)),
        p.get("location_offset"),
    ),
    "get_collection_fingerprint": lambda p: geometry_ops.get_collection_fingerprint(
        p.get("collection_name", "Forge3D_Refined"),
    ),
    "sync_refined_collection": lambda p: geometry_ops.sync_refined_collection(
        p["path"],
        p.get("collection_name", "Forge3D_Refined"),
        bool(p.get("assign_clay_material", False)),
        bool(p.get("preserve_transforms", True)),
        bool(p.get("hide_generated", False)),
    ),
    "export_collection_glb": lambda p: geometry_ops.export_collection_glb(
        p["path"],
        p.get("collection_name", "Forge3D_Refined"),
        bool(p.get("apply_modifiers", True)),
        bool(p.get("export_normals", True)),
    ),
    "preview_region_selection": lambda p: component_ops.preview_region_selection(
        p.get("object_name", ""),
        p.get("cut_spec"),
        p.get("preview_glb_path", ""),
        bool(p.get("export_normals", False)),
    ),
    "extract_component_region": lambda p: component_ops.extract_component_region(
        p.get("object_name", ""),
        p.get("cut_spec"),
        p["extracted_glb_path"],
        p["trimmed_base_glb_path"],
        bool(p.get("export_normals", False)),
        bool(p.get("repair_mount_surface", False)),
    ),
    "prepare_component_candidate": lambda p: assembly_ops_bl.prepare_component_candidate(
        p["input_glb_path"],
        p["output_glb_path"],
        p.get("prep_spec"),
        bool(p.get("export_normals", False)),
    ),
    "fit_component_to_socket": lambda p: assembly_ops_bl.fit_component_to_socket(
        p["host_glb_path"],
        p["candidate_glb_path"],
        p["socket_origin_blender"],
        p["socket_normal_blender"],
        host_interface_diameter=float(p.get("host_interface_diameter", 0.0)),
        fit_spec=p.get("fit_spec"),
        explicit_transform=p.get("explicit_transform"),
        original_extracted_glb_path=p.get("original_extracted_glb_path", ""),
        fitted_preview_glb_path=p.get("fitted_preview_glb_path", ""),
        export_normals=bool(p.get("export_normals", False)),
    ),
    "assemble_rigid_sockets": lambda p: assembly_ops_bl.assemble_rigid_sockets(
        p["root_glb_path"],
        p.get("root_name", "Asset"),
        p.get("attachments") or [],
        collection_name=p.get("collection_name", "Forge3D_Assembly"),
        output_glb_path=p.get("output_glb_path", ""),
        export_normals=bool(p.get("export_normals", False)),
    ),
    "integrate_component_seam": lambda p: assembly_ops_bl.integrate_component_seam(
        p["host_glb_path"],
        p["candidate_glb_path"],
        fit_transform=p.get("fit_transform"),
        collar_width_frac=float(p.get("collar_width_frac", 0.04)),
        taubin_iterations=int(p.get("taubin_iterations", 3)),
        protected_aabbs=p.get("protected_aabbs"),
        expected_scale_range=tuple(p.get("expected_scale_range") or (0.05, 6.0)),
        output_glb_path=p.get("output_glb_path", ""),
        export_normals=bool(p.get("export_normals", False)),
        component_label=p.get("component_label", "component"),
    ),
    "export_assembly_glb": lambda p: assembly_ops_bl.export_assembly_glb(
        p["path"],
        collection_name=p.get("collection_name", "Forge3D_Assembly"),
        export_normals=bool(p.get("export_normals", False)),
    ),
    "analyze_component_interface": lambda p: component_ops.analyze_component_interface(
        p.get("object_name", ""),
        p.get("interface_plane_origin"),
        p.get("interface_plane_normal"),
        int(p.get("num_z_bins", 20)),
        int(p.get("max_components", 40)),
    ),
    "create_asymmetric_test_asset": lambda p: asymmetric_test_asset.create_asymmetric_test_asset(),
    "render_orthographic_references": lambda p: asymmetric_test_asset.render_orthographic_references(
        p["output_dir"],
        int(p.get("resolution", 1024)),
    ),
    "render_inspection_suite": lambda p: inspection_render.render_inspection_suite(
        p["output_dir"],
        p.get("views"),
        p.get("passes"),
        int(p.get("resolution", 512)),
        str(p.get("camera_type", "ORTHO")),
        bool(p.get("transparent_bg", True)),
        p.get("object_names"),
        p.get("fixed_normalization"),
    ),
    "render_region_closeup": lambda p: inspection_render.render_region_closeup(
        p["output_dir"],
        p["bbox_min"],
        p["bbox_max"],
        p.get("views"),
        p.get("passes"),
        int(p.get("resolution", 1024)),
        float(p.get("margin", 1.35)),
        str(p.get("camera_type", "ORTHO")),
        bool(p.get("transparent_bg", True)),
        p.get("object_names"),
    ),
    "export_glb": lambda p: geometry_ops.export_glb(
        p["path"],
        p.get("apply_modifiers", True),
        bool(p.get("export_normals", True)),
    ),
    "export_blend": lambda p: geometry_ops.export_blend(p["path"]),
    "export_obj": lambda p: geometry_ops.export_obj(p["path"], p.get("apply_modifiers", True)),
    "save_checkpoint": lambda p: geometry_ops.save_checkpoint(p["path"], p.get("preview_glb_path", "")),
    "restore_checkpoint": lambda p: geometry_ops.restore_checkpoint(p["path"], p.get("preview_glb_path", "")),
    "inspect_mesh": lambda p: geometry_ops.inspect_scene_mesh_stats(),
    "potion_step": lambda p: potion_bottle.execute_potion_step(
        int(p["step"]),
        p.get("preview_glb_path", ""),
        bool(p.get("reset_if_step_1", True)),
    ),
    "create_primitive": lambda p: geometry_ops.create_primitive(
        p["kind"],
        p.get("name", "ForgePrimitive"),
        float(p.get("size", 1.0)),
        p.get("location"),
    ),
    "bevel_object": lambda p: geometry_ops.bevel_object(
        p.get("object_name", ""),
        float(p.get("width", 0.02)),
        int(p.get("segments", 2)),
    ),
    "subdivide_object": lambda p: geometry_ops.subdivide_object(
        p.get("object_name", ""),
        int(p.get("levels", 1)),
    ),
    "decimate_object": lambda p: geometry_ops.decimate_object(
        p.get("object_name", ""),
        float(p.get("ratio", 0.5)),
    ),
    "smooth_normals": lambda p: geometry_ops.smooth_normals(p.get("object_name", "")),
    "recalculate_normals": lambda p: repair_ops.recalculate_normals_safe(
        p.get("object_name", ""),
        bool(p.get("skip_open_thin_shells", True)),
    ),
    "clean_degenerate_geometry": lambda p: repair_ops.clean_degenerate_geometry(
        p.get("object_name", ""),
        float(p.get("area_eps", 1e-10)),
        float(p.get("edge_eps", 1e-7)),
        float(p.get("max_face_drop_ratio", 0.01)),
        p.get("target_face_indices"),
    ),
    "remove_doubles_safe": lambda p: repair_ops.remove_doubles_safe(
        p.get("object_name", ""),
        float(p.get("distance", 0.0)),
        bool(p.get("preserve_uv_seams", True)),
        bool(p.get("preserve_sharp_edges", True)),
        bool(p.get("preserve_material_boundaries", True)),
        bool(p.get("preserve_separate_closed_components", True)),
    ),
    "fill_small_holes": lambda p: repair_ops.fill_small_holes(
        p.get("object_name", ""),
        int(p.get("max_sides", 16)),
        float(p.get("max_hole_area_ratio", 0.02)),
        bool(p.get("require_predominantly_closed", True)),
        float(p.get("max_boundary_edge_ratio", 0.15)),
        int(p.get("max_loops_to_fill", 8)),
        p.get("protected_bounds_blender"),
    ),
    "remove_small_floaters_guarded": lambda p: repair_ops.remove_small_floaters_guarded(
        p.get("object_name", ""),
        float(p.get("max_face_ratio", 0.005)),
        float(p.get("max_span_ratio", 0.08)),
        float(p.get("max_area_ratio", 0.005)),
        bool(p.get("preserve_symmetric_pairs", True)),
        p.get("protected_bounds_blender"),
        p.get("allowed_component_bboxes_blender"),
    ),
    "boolean_carve_region": lambda p: repair_ops.boolean_carve_region(
        p.get("object_name", ""),
        str(p.get("cutter_kind", "contour_prism")),
        p.get("polygon_3d_blender"),
        p.get("extrude_vector_blender"),
        p.get("center_blender"),
        p.get("extents_blender"),
        p.get("axis_blender"),
        str(p.get("solver", "EXACT")),
        p.get("protected_bounds_blender"),
        bool(p.get("clean_local_degenerates", True)),
    ),
    "clean_boolean_residual_fragments": lambda p: repair_ops.clean_boolean_residual_fragments(
        p.get("object_name", ""),
        p.get("allowed_fragment_bboxes_blender"),
        p.get("protected_bounds_blender"),
        float(p.get("max_fragment_area_ratio", 0.08)),
    ),
    "build_deformation_mask": lambda p: deform_ops.build_deformation_mask(
        p.get("object_name", ""),
        p.get("mask_spec"),
    ),
    "deform_localized_region": lambda p: deform_ops.deform_localized_region(
        p.get("object_name", ""),
        str(p.get("mode", "contour_pull")),
        p.get("mask_spec"),
        float(p.get("displacement_scale_norm", 0.03)),
        float(p.get("max_displacement_norm", 0.12)),
        p.get("direction_blender"),
        p.get("control_points_blender"),
        int(p.get("transition_smoothing_passes", 1)),
        float(p.get("smoothing_factor", 0.25)),
        bool(p.get("enforce_internal_safety", True)),
        p.get("slice_targets"),
        bool(p.get("adaptive_subdivide", False)),
    ),
    "relax_and_smooth_region": lambda p: deform_ops.relax_and_smooth_region(
        p.get("object_name", ""),
        p.get("mask_spec"),
        int(p.get("passes", 2)),
        float(p.get("smoothing_factor", 0.25)),
    ),
    "blend_seam_and_cleanup_residual": lambda p: deform_ops.blend_seam_and_cleanup_residual(
        p.get("object_name", ""),
        str(p.get("mode", "remove_embedded_carved_stub")),
        p.get("allowed_stub_bboxes_blender"),
        p.get("protected_bounds_blender"),
        p.get("mask_spec"),
        float(p.get("max_stub_area_ratio", 0.12)),
        float(p.get("blend_strength", 0.65)),
        int(p.get("smoothing_passes", 2)),
    ),
    "assign_pbr_material": lambda p: geometry_ops.assign_pbr_material(
        p.get("object_name", ""),
        p.get("material_name", "ForgeMaterial"),
        p.get("base_color"),
        float(p.get("metallic", 0.0)),
        float(p.get("roughness", 0.45)),
        float(p.get("transmission", 0.0)),
        float(p.get("ior", 1.45)),
    ),
    "generate_decimated_proxy": lambda p: texture_ops.generate_decimated_proxy(
        p["source_glb_path"],
        p["output_glb_path"],
        target_triangles=int(p.get("target_triangles", 70000)),
        per_object_targets=p.get("per_object_targets"),
        min_object_triangles=int(p.get("min_object_triangles", 250)),
        feature_protection_zones=p.get("feature_protection_zones"),
        socket_positions_blender=p.get("socket_positions_blender"),
        vg_factor=float(p.get("vg_factor", 0.25)),
        curvature_weight=float(p.get("curvature_weight", 0.25)),
        sharp_edge_weight=float(p.get("sharp_edge_weight", 0.45)),
        boundary_weight=float(p.get("boundary_weight", 0.75)),
        dist_diag_glb_path=str(p.get("dist_diag_glb_path", "")),
        heat_max_dist_ratio=float(p.get("heat_max_dist_ratio", 0.006)),
        merge_source_vertices=bool(p.get("merge_source_vertices", True)),
    ),
    "unwrap_proxy_smart_uv": lambda p: texture_ops.unwrap_proxy_smart_uv(
        p["proxy_glb_path"],
        p["output_glb_path"],
        resolution=int(p.get("resolution", 2048)),
        padding_px=int(p.get("padding_px", 8)),
        angle_limit_deg=float(p.get("angle_limit_deg", 66.0)),
        feature_priority_zones=p.get("feature_priority_zones"),
        priority_scale=float(p.get("priority_scale", 1.6)),
    ),
    "bake_high_to_low_maps": lambda p: texture_ops.bake_high_to_low_maps(
        p["high_glb_path"],
        p["low_uv_glb_path"],
        p["output_dir"],
        exported_baked_glb_path=str(p.get("exported_baked_glb_path", "")),
        resolution=int(p.get("resolution", 2048)),
        padding_px=int(p.get("padding_px", 8)),
        cage_extrusion_ratio=float(p.get("cage_extrusion_ratio", 0.012)),
        max_ray_distance_ratio=float(p.get("max_ray_distance_ratio", 0.035)),
        ao_distance_ratio=float(p.get("ao_distance_ratio", 0.14)),
        cavity_distance_ratio=float(p.get("cavity_distance_ratio", 0.018)),
        ao_samples=int(p.get("ao_samples", 32)),
        prefer_gpu=bool(p.get("prefer_gpu", True)),
        retry_miss_threshold=float(p.get("retry_miss_threshold", 0.015)),
        component_id_prefix=str(p.get("component_id_prefix", "")),
        adaptive_cage=bool(p.get("adaptive_cage", False)),
    ),
    "render_texture_proof_views": lambda p: texture_ops.render_texture_proof_views(
        p["glb_path"],
        p["output_dir"],
        mode=str(p.get("mode", "clay")),
        views=p.get("views"),
        resolution=int(p.get("resolution", 768)),
        normal_map_path=str(p.get("normal_map_path", "")),
        ao_map_path=str(p.get("ao_map_path", "")),
        base_color_map_path=str(p.get("base_color_map_path", "")),
        orm_map_path=str(p.get("orm_map_path", "")),
        emission_map_path=str(p.get("emission_map_path", "")),
        overlay_map_path=str(p.get("overlay_map_path", "")),
        lighting_env=str(p.get("lighting_env", "neutral_studio")),
        per_object_maps=p.get("per_object_maps"),
        closeup_regions=p.get("closeup_regions"),
        articulation_overrides=p.get("articulation_overrides"),
        fixed_bbox_min=p.get("fixed_bbox_min"),
        fixed_bbox_max=p.get("fixed_bbox_max"),
        file_prefix=str(p.get("file_prefix", "")),
        transparent_bg=bool(p.get("transparent_bg", False)),
        include_calibration_swatches=bool(p.get("include_calibration_swatches", False)),
        normal_strength=float(p.get("normal_strength", 1.0)),
        ao_preview_strength=float(p.get("ao_preview_strength", 0.0)),
        use_normal_map=bool(p.get("use_normal_map", True)),
        use_orm_map=bool(p.get("use_orm_map", True)),
        specular_ior_level=float(p.get("specular_ior_level", 0.5)),
    ),
    "export_exr_to_raw_f32": lambda p: texture_ops.export_exr_to_raw_f32(
        p["exr_path"],
        p["out_f32_path"],
    ),
    "render_projection_views": lambda p: texture_ops.render_projection_views(
        p["glb_path"],
        p["output_dir"],
        views=p.get("views"),
        resolution=int(p.get("resolution", 1024)),
        clip_plane=p.get("clip_plane"),
        object_filter=p.get("object_filter"),
        exclude_aabbs=p.get("exclude_aabbs"),
        keep_primary_island_only=bool(p.get("keep_primary_island_only", False)),
        occluder_objects=p.get("occluder_objects"),
        padding_factor=float(p.get("padding_factor", 1.12)),
        include_pos_normal_maps=bool(p.get("include_pos_normal_maps", False)),
    ),
    "export_textured_pbr_glb": lambda p: texture_ops.export_textured_pbr_glb(
        p["uv_proxy_glb_path"],
        p["output_glb_path"],
        per_object_textures=p["per_object_textures"],
        export_format=str(p.get("export_format", "GLB")),
        articulation_overrides=p.get("articulation_overrides"),
    ),
    "shutdown": _handle_shutdown,
}


def dispatch_tool(tool_name: str, params: dict[str, Any] | None) -> dict[str, Any]:
    handler = TOOL_HANDLERS.get(tool_name)
    if handler is None:
        raise ValueError(f"Tool '{tool_name}' is not in the Forge3D Blender allowlist.")
    return handler(params or {})
