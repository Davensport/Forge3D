"""Tier 1 unit tests for Milestone 5A.2.1 analytical UV rasterizer, dominant-view projection,
removable-attachment occlusion, socket alignment, bake hygiene & region-coherent materials."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from forge3d.texturing.assembly_align import align_rigid_attachment_to_socket, export_detached_or_hidden_variant
from forge3d.texturing.baking import sanitize_baked_normal_and_ao
from forge3d.texturing.materials import classify_material_zones
from forge3d.texturing.projection import project_multiview_references, register_reference_to_render_silhouette
from forge3d.texturing.schemas import (
    FeatureProtectionZone,
    MaterialZoneConfig,
    MaterialZoneSpec,
    ProjectionConfig,
    ReferenceViewSpec,
)
from forge3d.texturing.uv_raster import rasterize_uv_position_normal, verify_uv_position_against_mesh


def test_analytical_uv_raster_zero_position_error(tmp_path: Path) -> None:
    # Build a simple UV-mapped quad (2 tris) lying on y=-0.2 (glTF z=+0.2)
    verts = np.array([
        [-0.5, -0.5, 0.2],
        [ 0.5, -0.5, 0.2],
        [ 0.5,  0.5, 0.2],
        [-0.5,  0.5, 0.2],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, visual=trimesh.visual.TextureVisuals(uv=uvs), process=False)
    glb = tmp_path / "quad_uv.glb"
    mesh.export(str(glb), file_type="glb")

    pos, nrm, mask = rasterize_uv_position_normal(glb, 256)
    assert mask.any()
    stats = verify_uv_position_against_mesh(glb, pos)
    assert stats["max_m"] < 0.005
    assert stats["pct_over_5mm"] == 0.0
    # Interpolated normals must be unit-length
    lens = np.linalg.norm(nrm[mask], axis=1)
    assert np.allclose(lens, 1.0, atol=1e-3)


def test_dominant_view_rejects_disagreeing_secondary_and_occluder_blocks_ghost(tmp_path: Path) -> None:
    H = W = 64
    pos = np.zeros((H, W, 3), dtype=np.float32)
    nrm = np.zeros((H, W, 3), dtype=np.float32)
    isl = np.ones((H, W), dtype=bool)
    xs = np.linspace(-0.5, 0.5, W, dtype=np.float32)
    zs = np.linspace(1.0, 0.0, H, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    pos[:, :, 0] = gx
    pos[:, :, 1] = -0.2
    pos[:, :, 2] = gz
    # Slight tilt toward +X so front & left are both in transition band
    nrm[:, :, 0] = 0.45
    nrm[:, :, 1] = -0.89

    # Front ref = pure SKIN tone (warm beige)
    f_rgba = np.full((64, 64, 4), (0, 0, 0, 0), dtype=np.uint8)
    f_rgba[4:60, 4:60] = (210, 165, 135, 255)
    fp = tmp_path / "front.png"
    Image.fromarray(f_rgba).save(fp)

    # Left ref = pure DARK HAIR (huge ΔE disagreement — must NOT smear onto front skin!)
    l_rgba = np.full((64, 64, 4), (0, 0, 0, 0), dtype=np.uint8)
    l_rgba[4:60, 4:60] = (35, 25, 20, 255)
    lp = tmp_path / "left.png"
    Image.fromarray(l_rgba).save(lp)

    sil = np.zeros((64, 64, 3), dtype=np.uint8)
    sil[4:60, 4:60] = 255
    sp = tmp_path / "sil.png"
    Image.fromarray(sil).save(sp)

    # Occluder mask covering center square (simulates mounted removable Front_Lock!)
    occ = np.zeros((64, 64, 3), dtype=np.uint8)
    occ[24:40, 24:40] = 255
    op = tmp_path / "occ.png"
    Image.fromarray(occ).save(op)

    dep = np.zeros((64, 64, 4), dtype=np.float32)
    dep[4:60, 4:60, :3] = 1.8
    dep[4:60, 4:60, 3] = 1.0
    dp = tmp_path / "dep.f32"
    dep.tofile(dp)

    mwi_front = [[1, 0, 0, 0], [0, 0, 1, -0.5], [0, -1, 0, -2.0], [0, 0, 0, 1]]
    mwi_left = [[0, 1, 0, 0], [0, 0, 1, -0.5], [-1, 0, 0, -2.0], [0, 0, 0, 1]]
    cams = {
        "global": {
            "resolution": 64,
            "bbox_min": [-0.5, -0.5, 0.0],
            "bbox_max": [0.5, 0.5, 1.0],
            "cameras": {
                "front": {
                    "view_name": "front", "resolution": 64, "ortho_scale": 1.2,
                    "view_dir_ws": [0.0, -1.0, 0.0], "matrix_world_inv": mwi_front,
                    "depth_f32_path": str(dp), "silhouette_png_path": str(sp),
                    "occluder_mask_png_path": str(op),
                },
                "left": {
                    "view_name": "left", "resolution": 64, "ortho_scale": 1.2,
                    "view_dir_ws": [1.0, 0.0, 0.0], "matrix_world_inv": mwi_left,
                    "depth_f32_path": str(dp), "silhouette_png_path": str(sp),
                    "occluder_mask_png_path": "",
                },
            },
        }
    }
    pcfg = ProjectionConfig(
        views=[
            ReferenceViewSpec(view_name="front", image_path=str(fp), priority="global", domain_id="global"),
            ReferenceViewSpec(view_name="left", image_path=str(lp), priority="global", domain_id="global"),
        ],
        projection_mode="dominant_view",
        max_secondary_de=15.0,
        occluder_dilate_px=2,
        enable_color_balancing=False,
        use_edge_aware_registration=False,
    )
    res = project_multiview_references(pos, nrm, isl, pcfg, cams, bbox_diag=1.4)
    alb = res["albedo_f32"]
    obs = res["observed_mask"]
    # 1. Center behind occluder MUST be rejected (zero ghost lock!)
    assert not obs[32, 32]
    # 2. Front-dominated outer skin MUST stay pure warm beige (ZERO dark hair smearing!)
    assert obs[16, 16]
    assert alb[16, 16, 0] > 0.72 and alb[16, 16, 1] > 0.55


def test_specular_invariant_metal_and_speckle_cleanup() -> None:
    H = W = 64
    isl = np.ones((H, W), dtype=bool)
    pos = np.zeros((H, W, 3), dtype=np.float32)
    nrm = np.zeros((H, W, 3), dtype=np.float32)
    nrm[:, :, 2] = 1.0
    # Distinct neutral/cool-brown wood background + isolated 3x3 copper speckle + large copper plate w/ bright specular highlight
    alb = np.full((H, W, 3), (0.34, 0.25, 0.17), dtype=np.float32)
    alb[10:13, 10:13] = (0.76, 0.43, 0.24)  # tiny 9px stray island
    alb[28:52, 28:52] = (0.76, 0.43, 0.24)  # real copper armor plate
    alb[36:44, 36:44] = (0.95, 0.68, 0.48)  # bright specular highlight on copper

    zcfg = MaterialZoneConfig(
        asset_name="test_mat",
        default_preset_id="wood",
        min_region_px=48,
        specular_invariant_metals=True,
        metal_luma_weight=0.45,
        zones=[
            MaterialZoneSpec(
                zone_id="copper", label="Copper", preset_id="weathered_metal",
                color_prototypes_rgb=[[194, 110, 61]], color_tolerance_de=22.0, priority=40,
            ),
            MaterialZoneSpec(
                zone_id="wood", label="Wood", preset_id="wood",
                color_prototypes_rgb=[[87, 64, 43]], color_tolerance_de=35.0, priority=30,
            ),
        ],
    )
    zidx, ids = classify_material_zones(alb, isl, pos, nrm, zcfg)
    copper_id = ids.index("copper")
    wood_id = ids.index("wood")
    # Tiny 9px stray copper speckle MUST be cleaned back into surrounding wood!
    assert int(zidx[11, 11]) == wood_id
    # Main copper plate AND bright specular highlight MUST stay classified as copper!
    assert int(zidx[30, 30]) == copper_id
    assert int(zidx[40, 40]) == copper_id


def test_align_rigid_attachment_centers_and_seats_flush(tmp_path: Path) -> None:
    host = trimesh.creation.box(extents=[2.0, 1.0, 1.2])
    lock = trimesh.creation.box(extents=[0.4, 0.4, 0.2])
    sc = trimesh.Scene()
    sc.add_geometry(host, node_name="Host_Box", geom_name="Host_Box")
    # Float lock +0.25m right and +0.35m detached in front (+Z)
    xf = np.eye(4)
    xf[:3, 3] = [0.25, 0.0, 0.95]
    sc.add_geometry(lock, node_name="Front_Lock", geom_name="Front_Lock", transform=xf)
    src = tmp_path / "floating.glb"
    dst = tmp_path / "aligned.glb"
    sc.export(str(src), file_type="glb")
    src_bytes = src.read_bytes()

    info = align_rigid_attachment_to_socket(
        src, dst, "Front_Lock", "Host_Box", contact_axis=2, contact_side=1, center_axes=(0,), embed_fraction=0.05
    )
    assert src.read_bytes() == src_bytes  # immutable source untouched
    assert abs(info["after_center"][0] - 0.0) < 1e-4
    # Seated flush at host max Z (0.60) minus 5% embed (0.01) = 0.59
    assert abs(info["after_bounds_min"][2] - 0.59) < 1e-4

    hid = export_detached_or_hidden_variant(dst, tmp_path / "hidden.glb", hide_nodes=["Front_Lock"])
    hs = trimesh.load(str(hid), force="scene", process=False)
    assert len(hs.graph.nodes_geometry) == 1  # host only


def test_sanitize_baked_normal_and_ao_repairs_inverted_rays(tmp_path: Path) -> None:
    isl = np.full((32, 32, 3), 255, dtype=np.uint8)
    nrm = np.full((32, 32, 3), (128, 128, 255), dtype=np.uint8)
    nrm[16, 16] = (0, 0, 10)  # inverted black ray hit
    ao = np.full((32, 32), 210, dtype=np.uint8)
    ao[16, 16] = 0  # isolated cage self-hit black spike

    ip, np_in, ap_in = tmp_path / "isl.png", tmp_path / "nrm.png", tmp_path / "ao.png"
    np_out, ap_out = tmp_path / "nrm_clean.png", tmp_path / "ao_clean.png"
    Image.fromarray(isl).save(ip)
    Image.fromarray(nrm).save(np_in)
    Image.fromarray(ao).save(ap_in)

    rep = sanitize_baked_normal_and_ao(np_in, ap_in, ip, np_out, ap_out)
    assert rep["repaired_normal_pixels"] == 1
    assert rep["repaired_ao_pixels"] == 1
    cn = np.asarray(Image.open(np_out))
    ca = np.asarray(Image.open(ap_out))
    assert int(cn[16, 16, 2]) > 180
    assert int(ca[16, 16]) > 150


def test_clip_boundary_registration_preserves_isotropic_scale_and_top_edge() -> None:
    # Unclipped reference bust (head + long neck): x=[100..200], y=[40..240] (w=100, h=200)
    ref_fg = np.zeros((280, 300), dtype=bool)
    ref_fg[40:240, 100:200] = True
    # Clipped rendered silhouette at 2x scale, truncated below neck: x=[100..300], y=[60..300] (w=200, h=240)
    sil_fg = np.zeros((400, 400), dtype=bool)
    sil_fg[60:300, 100:300] = True

    reg = register_reference_to_render_silhouette("front", ref_fg, sil_fg, clip_side="bottom")
    # Unclipped width scale is 200 / 100 = 2.0; clip_side="bottom" must NOT squash scale_y to 240/200=1.2!
    assert abs(reg.scale_x - 2.0) < 0.20
    assert abs(reg.scale_y - 2.0) < 0.20
    # Top edge of render (sy=60) must map close to top edge of ref (ry=40), NOT shifted up!
    ry_top = reg.ref_center_xy[1] + (60.0 - reg.sil_center_xy[1]) / reg.scale_y - reg.offset_y
    assert abs(ry_top - 40.0) < 8.0
    assert reg.iou_after > 0.94
