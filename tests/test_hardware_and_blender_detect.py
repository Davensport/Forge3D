"""Tests for hardware detection, nvidia-smi parsing, and Blender 5.2 discovery."""

from __future__ import annotations

from forge3d.blender.detector import detect_blender_installations
from forge3d.hardware.detector import detect_environment, parse_nvidia_smi_csv


def test_parse_nvidia_smi_csv() -> None:
    line = "NVIDIA GeForce RTX 4070 Ti SUPER, 595.79, 16376, 3731, 12645, 42, 7, 8.9"
    parsed = parse_nvidia_smi_csv(line)
    assert parsed["name"] == "NVIDIA GeForce RTX 4070 Ti SUPER"
    assert parsed["memory_total_mb"] == 16376.0
    assert parsed["memory_free_mb"] == 12645.0
    assert parsed["temperature_c"] == 42.0
    assert parsed["compute_capability"] == "8.9"


def test_detect_environment_and_blender() -> None:
    report = detect_environment()
    text = report.to_pretty_text()
    assert "Forge3D Environment Diagnostics" in text
    assert report.ram_total_gb > 0
    assert len(report.disks) >= 1

    installs = detect_blender_installations()
    assert len(installs) >= 1
    assert "Blender" in installs[0].version
