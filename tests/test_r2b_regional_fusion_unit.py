"""Tier 1 unit tests for Milestone R2-B universal AI-first regional texture fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from forge3d.texturing.regional_fusion import (
    _eval_3d_region_mask,
    _local_cluster_lab_match,
    fuse_regional_detail,
    regional_specs_from_assembly_graph,
    verify_mesh_uv_correspondence,
)
from forge3d.texturing.schemas import PlaneDomain, RegionalDetailSpec, RegionalFusionConfig


def _make_synthetic_buffers(size: int = 128):
    """Build deterministic UV/world-space arrays with head (Z>0.5) & torso (Z<=0.5)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(1, size - 1)
    v = 1.0 - yy / max(1, size - 1)
    island = (xx >= 8) & (xx < size - 8) & (yy >= 8) & (yy < size - 8)

    pos_ws = np.zeros((size, size, 3), dtype=np.float32)
    pos_ws[:, :, 0] = (u - 0.5) * 0.6
    pos_ws[:, :, 1] = -0.5  # front-facing plane
    pos_ws[:, :, 2] = v * 1.0  # lower half torso, upper half head

    nrm_ws = np.zeros((size, size, 3), dtype=np.float32)
    nrm_ws[:, :, 1] = -1.0  # facing -Y
    return pos_ws, nrm_ws, island


def test_verify_mesh_uv_correspondence(tmp_path: Path) -> None:
    glb = tmp_path / "proxy.glb"
    glb.write_bytes(b"glTF-dummy")
    base = tmp_path / "base.png"
    det = tmp_path / "det.png"
    msk = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), (100, 100, 100)).save(base)
    Image.new("RGB", (64, 64), (110, 110, 110)).save(det)
    Image.new("RGB", (64, 64), (255, 255, 255)).save(msk)

    ok, detail, sha, hw = verify_mesh_uv_correspondence(glb, base, det, msk)
    assert ok is True
    assert "64x64" in detail
    assert len(sha) == 64
    assert hw == (64, 64)

    # Resolution mismatch must fail cleanly
    Image.new("RGB", (32, 32), (110, 110, 110)).save(det)
    ok2, detail2, _, _ = verify_mesh_uv_correspondence(glb, base, det, msk)
    assert ok2 is False
    assert "mismatch" in detail2.lower()


def test_regional_specs_from_assembly_graph(tmp_path: Path) -> None:
    asm = {
        "nodes": {
            "comp_head": {
                "name": "Head Part",
                "role_tag": "head",
                "cut_spec": {
                    "selection_mode": "oriented_plane",
                    "plane_origin": [0.0, -0.4, 0.55],
                    "plane_normal": [0.0, -0.2, 0.98],
                    "flip_side": False,
                    "protected_aabbs": [{"label": "armor", "min": [-1, -1, -1], "max": [1, 1, 0.4]}],
                    "keep_primary_island_only": True,
                },
                "references": [{"view_slot": "back"}, {"view_slot": "front"}, {"view_slot": "left"}],
            },
            "comp_box": {
                "name": "Emblem",
                "role_tag": "accessory",
                "cut_spec": {
                    "selection_mode": "box",
                    "bounds_local_min": [-0.1, -0.2, 0.2],
                    "bounds_local_max": [0.1, 0.2, 0.4],
                },
                "references": [{"view_slot": "front"}],
            },
            "comp_skip": {
                "name": "No Refs",
                "role_tag": "other",
                "cut_spec": {"selection_mode": "oriented_plane", "plane_origin": [0, 0, 0], "plane_normal": [0, 0, 1]},
                "references": [],
            },
        }
    }
    p = tmp_path / "asm.json"
    p.write_text(json.dumps(asm), encoding="utf-8")

    specs = regional_specs_from_assembly_graph(p, camera_domain_map={"head": "head_dom"})
    assert len(specs) == 2
    by_id = {s.region_id: s for s in specs}
    assert by_id["comp_head"].plane_domain is not None
    assert by_id["comp_head"].camera_domain_id == "head_dom"
    assert by_id["comp_head"].dedicated_view_names == ["front", "left", "back"]
    assert len(by_id["comp_head"].plane_domain.exclude_aabbs) == 1
    assert by_id["comp_box"].box_domain is not None


def test_eval_3d_region_mask_plane_and_exclusion() -> None:
    pos_ws, _, island = _make_synthetic_buffers(128)
    spec = RegionalDetailSpec(
        region_id="r1",
        label="Upper",
        plane_domain=PlaneDomain(
            origin=[0.0, 0.0, 0.55],
            normal=[0.0, 0.0, 1.0],
            keep_side="positive",
            collar_width=0.06,
            exclude_aabbs=[{"label": "shoulder", "min": [-0.5, -1.0, 0.55], "max": [-0.1, 1.0, 0.75]}],
        ),
    )
    m = _eval_3d_region_mask(pos_ws, island, spec)
    # Well above plane and outside exclusion -> 1.0
    assert float(m[16, 96]) > 0.99
    # Below plane -> 0.0
    assert float(m[110, 64]) == 0.0
    # Inside exclusion AABB -> forced to 0.0
    assert float(m[48, 20]) == 0.0


def test_local_cluster_lab_match_exempts_vivid_small_accent() -> None:
    rng = np.random.default_rng(7)
    base = np.full((128, 128, 3), 0.35, dtype=np.float32)
    base[:, :, 2] += 0.08  # cool slate-blue base
    detail = np.full((128, 128, 3), 0.55, dtype=np.float32)
    detail += rng.normal(0.0, 0.015, size=detail.shape).astype(np.float32)
    detail = np.clip(detail, 0.0, 1.0)
    # Add tiny bright orange iris accent (12x12 = 144 px << 4.5% of 128*128)
    detail[50:62, 50:62] = np.array([0.95, 0.52, 0.06], dtype=np.float32)

    mask = np.ones((128, 128), dtype=bool)
    matched, vivid = _local_cluster_lab_match(
        base, detail, mask, mask,
        num_clusters=2, luma_strength=0.9, chroma_strength=0.75, preserve_vivid_accent_sat=0.50,
    )
    # Surrounding patch luminance must move much closer to base (0.35)
    bg_diff_before = abs(float(detail[10:30, 10:30].mean() - base[10:30, 10:30].mean()))
    bg_diff_after = abs(float(matched[10:30, 10:30].mean() - base[10:30, 10:30].mean()))
    assert bg_diff_after < bg_diff_before * 0.45

    # Small vivid orange accent must be flagged and stay vivid orange
    assert int(vivid[52:60, 52:60].sum()) >= 50
    accent_px = matched[54:58, 54:58].mean(axis=(0, 1))
    assert accent_px[0] > 0.80 and accent_px[2] < 0.25


def test_fuse_regional_detail_preserves_base_and_locks_metal(tmp_path: Path) -> None:
    size = 128
    pos_ws, nrm_ws, island = _make_synthetic_buffers(size)
    glb = tmp_path / "proxy.glb"
    glb.write_bytes(b"glTF-dummy")

    # Deterministic patterned base (V3)
    rng = np.random.default_rng(123)
    base_alb = np.full((size, size, 3), (88, 96, 112), dtype=np.uint8)
    base_alb = np.clip(base_alb + rng.integers(-6, 7, size=base_alb.shape), 0, 255).astype(np.uint8)
    base_orm = np.full((size, size, 3), (220, 165, 10), dtype=np.uint8)
    # Metallic armor patch inside upper region (should be strictly locked to base!)
    base_orm[16:40, 20:44, 2] = 220
    # Tiny isolated deep-interior false metallic speck (4x4 = 16 px inside m_3d > 0.8) MUST NOT be locked!
    base_orm[18:22, 60:64, 2] = 220

    # Detail (V1) with distinct stripe micro-texture + bright orange focal eye accent
    det_alb = np.full((size, size, 3), (125, 130, 140), dtype=np.uint8)
    det_alb[::2, :, :] = np.clip(det_alb[::2, :, :].astype(np.int32) + 28, 0, 255).astype(np.uint8)
    det_alb[20:30, 80:90] = (245, 135, 15)  # small vivid eye
    det_orm = np.full((size, size, 3), (240, 75, 0), dtype=np.uint8)

    spec = RegionalDetailSpec(
        region_id="head",
        label="Head",
        plane_domain=PlaneDomain(origin=[0.0, 0.0, 0.55], normal=[0.0, 0.0, 1.0], keep_side="positive", collar_width=0.06),
        protect_metallic_above=0.35,
    )
    cfg = RegionalFusionConfig(regions=[spec], color_match_clusters=2)
    out_dir = tmp_path / "v5_out"
    out_alb, out_orm, res = fuse_regional_detail(
        uv_proxy_glb_path=glb,
        pos_ws=pos_ws,
        nrm_ws=nrm_ws,
        island_mask=island,
        base_albedo_rgb=base_alb,
        base_orm_rgb=base_orm,
        detail_albedo_rgb=det_alb,
        detail_orm_rgb=det_orm,
        config=cfg,
        output_dir=out_dir,
    )

    assert res.correspondence_ok is True
    assert res.regions_processed == ["head"]
    assert abs(sum(res.shares_pct.values()) - 100.0) <= 0.15

    # Outside region (lower half, row > 90): MUST be bit-identical to base!
    assert np.array_equal(out_alb[96:116, 20:100], base_alb[96:116, 20:100])
    assert np.array_equal(out_orm[96:116, 20:100], base_orm[96:116, 20:100])

    # Large metallic armor patch inside upper region: MUST be bit-identical to base!
    assert np.array_equal(out_alb[20:36, 24:40], base_alb[20:36, 24:40])
    assert res.shares_pct["metallic_protected"] > 0.0

    # Tiny isolated deep-interior metallic speck MUST NOT be locked to base (not metallic_protected)!
    contrib = np.asarray(Image.open(res.maps["regional_contribution"]).convert("RGB"))
    speck_contrib = contrib[19:21, 61:63]
    is_metal_red = (speck_contrib[:, :, 0] > 180) & (speck_contrib[:, :, 1] < 130) & (speck_contrib[:, :, 2] < 90)
    assert not bool(is_metal_red.any())

    # Eye accent inside upper region must receive focal glossy roughness recovery
    assert int(out_orm[23:27, 83:87, 1].mean()) < int(base_orm[23:27, 83:87, 1].mean())

    # Diagnostic maps exported cleanly
    for key in ("base_color", "orm", "regional_contribution", "regional_weight_mask"):
        assert Path(res.maps[key]).exists()


def test_mvadapter_worker_preserves_ref_bias_in_split_cfg() -> None:
    """Static guard (keeps .venv PyTorch-free) confirming split-CFG keeps zero-expanded ref_hidden_states."""
    src = Path(r"d:\Forge3D\src\forge3d\texturing\texture_worker_server.py").read_text(encoding="utf-8")
    assert "_run_mvadapter_staged_split_cfg" in src
    assert "torch.zeros((1, 1, v.shape[-1])" in src
    assert ".expand(num_views, v.shape[1], v.shape[2])" in src
    assert "pipe.unet.to(device=\"cuda\", dtype=torch.float16)" in src
    assert "nvidia-smi" in src
