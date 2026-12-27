"""Global pytest fixtures ensuring tests never pollute user %APPDATA%\\Forge3D settings."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolate_forge3d_config_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Redirect FORGE3D_CONFIG_DIR to an isolated temp folder for the whole test session."""
    existing = os.environ.get("FORGE3D_CONFIG_DIR")
    if existing:
        return Path(existing)
    cfg_dir = tmp_path_factory.mktemp("forge3d_test_config")
    os.environ["FORGE3D_CONFIG_DIR"] = str(cfg_dir)
    return cfg_dir
