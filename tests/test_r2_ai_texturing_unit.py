"""Tier 1 unit tests for Milestone R2-A AI texturing catalog, adapters, fusion, blind mapping & showcase."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forge3d.evaluation.godot_showcase import write_windows_showcase_launcher
from forge3d.evaluation.r2_drake_eval import build_blind_mapping
from forge3d.hardware.gpu_manager import GpuResourceManager, VramSnapshot
from forge3d.models.catalog import get_model_entry
from forge3d.texturing.ai_adapters import (
    MarigoldIidAppearanceAdapter,
    MarigoldIidLightingAdapter,
    MvAdapterSdxlAdapter,
)
from forge3d.texturing.ai_fusion import (
    V4_PROVENANCE_LABELS,
    composite_hybrid_v4,
    fuse_intrinsic_albedo,
)


def test_r2a_catalog_entries_verified_and_permissive() -> None:
    expected = {
        "marigold-iid-lighting-v1-1": "CreativeML Open RAIL++-M",
        "marigold-iid-appearance-v1-1": "CreativeML Open RAIL++-M",
        "mv-adapter-ig2mv-sdxl": "Apache 2.0",
        "sdxl-base-1-0": "CreativeML Open RAIL++-M",
        "sdxl-vae-fp16-fix": "MIT",
    }
    for mid, expected_lic in expected.items():
        entry = get_model_entry(mid)
        assert entry is not None, f"Missing catalog entry {mid}"
        assert entry.model_role == "texture"
        assert entry.license_name == expected_lic
        assert entry.files, f"No files listed for {mid}"
        assert any(f.sha256 for f in entry.files), f"No SHA-256 hashes for {mid}"
        # Ensure no bloated onnx/openvino/flax/bin weights sneak in
        for f in entry.files:
            assert not any(bad in f.rel_path for bad in (".onnx", "openvino", "flax", ".ckpt", ".bin"))


def test_r2a_adapters_offline_env_and_gpu_slot_coordination() -> None:
    unloaded_calls: list[str] = []
    gpu = GpuResourceManager(
        reserve_mb=2048.0,
        vram_probe=lambda: VramSnapshot(available=True, used_mb=9000.0, free_mb=7000.0, total_mb=16000.0),
    )
    gpu.register_unload_hook("generation", lambda: unloaded_calls.append("generation"))
    gpu.mark_loaded("generation", "hunyuan3d-2mv", estimated_vram_mb=8000.0)

    l_ad = MarigoldIidLightingAdapter(r"H:\nonexistent", gpu)
    a_ad = MarigoldIidAppearanceAdapter(r"H:\nonexistent", gpu)
    m_ad = MvAdapterSdxlAdapter(
        adapter_dir=r"H:\nonexistent", sdxl_base_dir=r"H:\nonexistent", vae_dir=r"H:\nonexistent", gpu_manager=gpu
    )
    for ad in (l_ad, a_ad, m_ad):
        env = ad.offline_worker_env("tok123", 9999)
        assert env["FORGE3D_STRICT_OFFLINE"] == "1"
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["FORGE3D_IPC_TOKEN"] == "tok123"
        assert env["FORGE3D_PARENT_PID"] == "9999"

    ok, _msg, unloaded = l_ad.acquire_gpu_slot()
    assert ok is True
    assert "generation" in unloaded
    assert unloaded_calls == ["generation"]


def test_fuse_intrinsic_albedo_preserves_chroma_and_detail() -> None:
    rng = np.random.default_rng(7)
    h, w = 64, 64
    base = np.full((h, w, 3), (45, 92, 178), dtype=np.uint8)
    # Add crisp high-frequency checkerboard scale detail
    detail = ((np.indices((h, w)).sum(axis=0) % 2) * 24 - 12).astype(np.int16)
    orig = np.clip(base.astype(np.int16) + detail[:, :, None], 0, 255).astype(np.uint8)
    # Marigold flat delighted version (slightly warmer/desaturated)
    mg = np.full((h, w, 3), (75, 110, 165), dtype=np.uint8)
    fg = np.ones((h, w), dtype=bool)
    fg[:4, :] = False

    fused = fuse_intrinsic_albedo(orig, mg, fg, chroma_preserve=0.80, detail_preserve=0.70)
    assert fused.shape == orig.shape
    assert fused.dtype == np.uint8
    # Blue channel should stay strongly dominant over red (chroma identity preserved)
    assert float(fused[fg, 2].mean()) > float(fused[fg, 0].mean()) + 70.0
    # High-frequency contrast should survive
    assert float(np.std(fused[16:48, 16:48, 2])) > 5.0


def test_composite_hybrid_v4_provenance_and_fallback() -> None:
    h, w = 64, 64
    island = np.ones((h, w), dtype=bool)
    v2_alb = np.full((h, w, 3), (0.2, 0.4, 0.8), dtype=np.float32)
    v3_alb = np.full((h, w, 3), (0.25, 0.45, 0.78), dtype=np.float32)
    v2_conf = np.zeros((h, w), dtype=np.float32)
    v2_conf[:, :32] = 0.85  # left half high-conf V2 observed
    v2_prov = np.zeros((h, w), dtype=np.uint8)
    v2_prov[:, :32] = 1     # dedicated observed
    v2_dis = np.zeros((h, w), dtype=bool)
    v3_obs = np.ones((h, w), dtype=bool)
    v3_obs[:, 48:] = False  # rightmost strip unseen by BOTH V2 and V3

    res = composite_hybrid_v4(v2_alb, v2_conf, v2_prov, v2_dis, v3_alb, v3_obs, island)
    prov = res["provenance_v4"]
    shares = res["coverage_shares_pct"]
    assert set(shares.keys()) == set(V4_PROVENANCE_LABELS.values())
    assert pytest.approx(sum(shares.values()), abs=0.15) == 100.0
    assert int(np.sum(prov[:, :20] == 1)) > 0   # original_observed_dedicated preserved
    assert int(np.sum(prov[:, 36:44] == 4)) > 0 # ai_generated fill used
    assert int(np.sum(prov[:, 52:] == 6)) > 0   # procedural_fill fallback where both absent


def test_blind_mapping_deterministic_and_unique() -> None:
    ids = ["V0", "V1", "V2", "V3", "V4"]
    m1 = build_blind_mapping(ids, seed=20261227)
    m2 = build_blind_mapping(ids, seed=20261227)
    assert m1 == m2
    assert list(m1.keys()) == ["Candidate A", "Candidate B", "Candidate C", "Candidate D", "Candidate E"]
    assert set(m1.values()) == set(ids)


def test_write_windows_showcase_launcher(tmp_path: Path) -> None:
    out = write_windows_showcase_launcher(
        tmp_path,
        r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe",
        base_name="Launch_Test",
        title="Test Showcase",
    )
    bat = Path(out["bat"])
    ps1 = Path(out["ps1"])
    assert bat.exists() and ps1.exists()
    ps1_txt = ps1.read_text(encoding="utf-8")
    assert "--headless --path" in ps1_txt
    assert "--import --quit" in ps1_txt
    assert '".import"' in ps1_txt
