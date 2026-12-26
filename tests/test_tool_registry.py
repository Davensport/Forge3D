"""Tests for the Pydantic-validated allowlisted Blender ToolRegistry."""

from __future__ import annotations

import pytest

from forge3d.tools.registry import build_default_tool_registry


def test_registry_validates_active_tools() -> None:
    reg = build_default_tool_registry()
    params = reg.validate_call("potion_step", {"step": 3, "preview_glb_path": "p.glb"})
    assert params["step"] == 3
    assert params["reset_if_step_1"] is True


def test_registry_rejects_invalid_params_and_unknown_tools() -> None:
    reg = build_default_tool_registry()
    with pytest.raises(ValueError):
        reg.validate_call("potion_step", {"step": 99})
    with pytest.raises(ValueError):
        reg.validate_call("exec_arbitrary_python", {"code": "import os"})
    with pytest.raises(NotImplementedError):
        reg.validate_call("sculpt_draw", {})
