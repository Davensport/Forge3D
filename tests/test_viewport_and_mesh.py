"""Tests for OrbitCamera math and Trimesh MeshLoader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from forge3d.viewport.camera import OrbitCamera
from forge3d.viewport.mesh_loader import load_model_file


def test_orbit_camera_controls_and_matrices() -> None:
    cam = OrbitCamera()
    cam.set_preset("front")
    assert cam.view_label == "Front"
    assert cam.eye_position()[2] > 0
    cam.set_preset("left")
    assert cam.view_label == "Left"
    assert cam.eye_position()[0] > 0
    cam.set_preset("right")
    assert cam.view_label == "Right"
    assert cam.eye_position()[0] < 0
    cam.set_preset("front")
    v_persp = cam.projection_matrix(16 / 9)
    assert v_persp.shape == (4, 4)
    assert np.isfinite(v_persp).all()

    cam.orthographic = True
    v_ortho = cam.projection_matrix(16 / 9)
    assert v_ortho.shape == (4, 4)
    assert not np.allclose(v_persp, v_ortho)

    d0 = cam.distance
    cam.zoom(2.0)
    assert cam.distance < d0
    cam.orbit(30.0, 15.0)
    assert cam.view_label == "User"
    cam.frame_bounds([-0.5, 0.0, -0.5], [0.5, 1.0, 0.5])
    assert np.allclose(cam.target, [0.0, 0.5, 0.0])


def test_mesh_loader_obj_and_glb(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(0.2, 0.4, 0.2))
    obj_path = tmp_path / "box.obj"
    glb_path = tmp_path / "box.glb"
    box.export(str(obj_path))
    box.export(str(glb_path))

    for p in (obj_path, glb_path):
        loaded = load_model_file(p)
        assert not loaded.is_empty
        assert loaded.stats.vertex_count > 0
        assert loaded.stats.triangle_count == 12
        assert loaded.stats.dimensions[1] > 0.39
