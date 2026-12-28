"""Fast O(F) vectorized GLB/glTF/OBJ/STL mesh & PBR texture loader with zero SciPy fallback stalls."""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from forge3d.core.models import MeshStats
from forge3d.diagnostics.watchdog import log_stage

logger = logging.getLogger(__name__)

_MAX_GL_TEX_DIM = 4096


@dataclass
class SubMeshData:
    name: str
    positions: np.ndarray  # float32 (N, 3) triangle vertices (unindexed for crisp shading)
    normals: np.ndarray    # float32 (N, 3)
    color_rgba: tuple[float, float, float, float] = (0.72, 0.75, 0.78, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    material_name: str = "Default"
    vertex_count: int = 0
    face_count: int = 0
    # Phase 8 / D13 PBR texture & hierarchy fields
    texcoords: np.ndarray | None = None  # float32 (N, 2) OpenGL bottom-up UV (matches trimesh UV)
    tangents: np.ndarray | None = None   # float32 (N, 4) xyz tangent + w bitangent sign
    base_color_image: np.ndarray | None = None  # uint8 (H, W, 4) RGBA flipped vertically for GL
    normal_image: np.ndarray | None = None      # uint8 (H, W, 3) RGB flipped vertically for GL
    normal_scale: float = 1.0
    orm_image: np.ndarray | None = None         # uint8 (H, W, 3) RGB R=AO, G=Roughness, B=Metallic
    has_ao_map: bool = False
    has_mr_map: bool = False
    emissive_image: np.ndarray | None = None    # uint8 (H, W, 3) RGB flipped vertically for GL
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    mesh_datablock_name: str = ""
    parent_node_name: str = ""
    bounds_min: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    centroid: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class LoadedModel:
    path: str
    submeshes: list[SubMeshData] = field(default_factory=list)
    stats: MeshStats = field(default_factory=MeshStats)

    @property
    def is_empty(self) -> bool:
        return len(self.submeshes) == 0


def _read_glb_metadata(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Lightweight GLB JSON header read for material extras and node->mesh index instancing."""
    if path.suffix.lower() != ".glb":
        return {}, {}
    try:
        with path.open("rb") as fh:
            hdr = fh.read(20)
            if len(hdr) < 20 or hdr[:4] != b"glTF":
                return {}, {}
            json_len, json_type = struct.unpack_from("<II", hdr, 12)
            if json_type != 0x4E4F534A or json_len <= 0 or json_len > 32 * 1024 * 1024:
                return {}, {}
            gltf = json.loads(fh.read(json_len).decode("utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for m in gltf.get("materials") or []:
            name = str(m.get("name") or "")
            if not name:
                continue
            nt = m.get("normalTexture") or {}
            pbr = m.get("pbrMetallicRoughness") or {}
            out[name] = {
                "normal_scale": float(nt.get("scale", 1.0)),
                "alpha_mode": str(m.get("alphaMode", "OPAQUE")),
                "alpha_cutoff": float(m.get("alphaCutoff", 0.5)),
                "emissive_factor": tuple(float(x) for x in (m.get("emissiveFactor") or (0.0, 0.0, 0.0))[:3]),
                "has_base_tex": "baseColorTexture" in pbr,
                "has_mr_tex": "metallicRoughnessTexture" in pbr,
                "has_ao_tex": "occlusionTexture" in m,
                "has_normal_tex": "normalTexture" in m,
                "has_emissive_tex": "emissiveTexture" in m,
                "base_color_factor": pbr.get("baseColorFactor"),
                "metallic_factor": pbr.get("metallicFactor"),
                "roughness_factor": pbr.get("roughnessFactor"),
            }
        node_mesh_idx: dict[str, int] = {}
        for ni, n in enumerate(gltf.get("nodes") or []):
            if "mesh" in n and n["mesh"] is not None:
                nname = str(n.get("name") or f"node_{ni}")
                node_mesh_idx[nname] = int(n["mesh"])
        return out, node_mesh_idx
    except Exception:
        return {}, {}


def _pil_to_gl_array(img: Any, mode: str) -> np.ndarray | None:
    """Convert a PIL image (or ndarray) to contiguous bottom-up uint8 array capped at _MAX_GL_TEX_DIM."""
    if img is None:
        return None
    try:
        if isinstance(img, np.ndarray):
            pil = Image.fromarray(img)
        elif isinstance(img, Image.Image):
            pil = img
        else:
            return None
        w, h = pil.size
        if w <= 0 or h <= 0:
            return None
        if max(w, h) > _MAX_GL_TEX_DIM:
            scale = _MAX_GL_TEX_DIM / float(max(w, h))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
        conv = pil.convert(mode)
        arr = np.asarray(conv, dtype=np.uint8)
        # Flip vertically: PIL row 0 is top (glTF v=0), OpenGL row 0 is bottom (trimesh v=0).
        return np.ascontiguousarray(np.flipud(arr), dtype=np.uint8)
    except Exception as exc:
        logger.debug("Failed converting texture image to GL array: %s", exc)
        return None


def _pack_orm_gl(ao_img: Any, mr_img: Any) -> tuple[np.ndarray | None, bool, bool]:
    """Pack AO (R), Roughness (G), Metallic (B) into one bottom-up uint8 RGB array for OpenGL."""
    has_ao = ao_img is not None
    has_mr = mr_img is not None
    if not has_ao and not has_mr:
        return None, False, False
    # Fast path: glTF shared packed ORM image object
    if has_ao and has_mr and ao_img is mr_img:
        arr = _pil_to_gl_array(mr_img, "RGB")
        return arr, arr is not None, arr is not None

    ao_arr = _pil_to_gl_array(ao_img, "RGB") if has_ao else None
    mr_arr = _pil_to_gl_array(mr_img, "RGB") if has_mr else None
    if ao_arr is not None and mr_arr is not None:
        if ao_arr.shape[:2] != mr_arr.shape[:2]:
            # Resize AO to match MR dimensions
            ao_pil = Image.fromarray(np.flipud(ao_arr)).resize(
                (mr_arr.shape[1], mr_arr.shape[0]), Image.Resampling.BILINEAR
            )
            ao_arr = np.ascontiguousarray(np.flipud(np.asarray(ao_pil, dtype=np.uint8)))
        if np.array_equal(ao_arr[:, :, 0], mr_arr[:, :, 0]):
            return mr_arr, True, True
        packed = mr_arr.copy()
        packed[:, :, 0] = ao_arr[:, :, 0]
        return np.ascontiguousarray(packed, dtype=np.uint8), True, True
    if mr_arr is not None:
        return mr_arr, False, True
    if ao_arr is not None:
        packed = np.empty_like(ao_arr)
        packed[:, :, 0] = ao_arr[:, :, 0]
        packed[:, :, 1] = 255
        packed[:, :, 2] = 0
        return np.ascontiguousarray(packed, dtype=np.uint8), True, False
    return None, False, False


def _extract_material_props(
    geom: trimesh.Trimesh,
    fallback_name: str,
    glb_extras: dict[str, dict[str, Any]],
    tex_cache: dict[tuple[int, str], np.ndarray],
) -> dict[str, Any]:
    rgba = (0.72, 0.75, 0.78, 1.0)
    metallic = 0.0
    roughness = 0.5
    mat_name = fallback_name
    normal_scale = 1.0
    alpha_mode = "OPAQUE"
    alpha_cutoff = 0.5
    emissive_factor = (0.0, 0.0, 0.0)
    base_img: np.ndarray | None = None
    normal_img: np.ndarray | None = None
    orm_img: np.ndarray | None = None
    emissive_img: np.ndarray | None = None
    has_ao = False
    has_mr = False

    visual = getattr(geom, "visual", None)
    mat = getattr(visual, "material", None) if visual is not None else None
    if mat is not None:
        raw_name = getattr(mat, "name", None)
        if raw_name:
            mat_name = str(raw_name)
        extra = glb_extras.get(mat_name, {})

        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is None:
            bcf = extra.get("base_color_factor")
        if bcf is not None and len(bcf) >= 3:
            arr = np.asarray(bcf, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            a = float(arr[3]) if len(arr) >= 4 else 1.0
            rgba = (float(arr[0]), float(arr[1]), float(arr[2]), max(0.05, min(1.0, a)))
        else:
            diff = getattr(mat, "diffuse", None)
            if diff is not None and len(diff) >= 3:
                arr = np.asarray(diff, dtype=np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
                a = float(arr[3]) if len(arr) >= 4 else 1.0
                rgba = (float(arr[0]), float(arr[1]), float(arr[2]), max(0.05, min(1.0, a)))

        raw_bt = getattr(mat, "baseColorTexture", None)
        if raw_bt is None:
            raw_bt = getattr(mat, "image", None)
        if raw_bt is not None:
            ck = (id(raw_bt), "RGBA")
            if ck not in tex_cache:
                arr_b = _pil_to_gl_array(raw_bt, "RGBA")
                if arr_b is not None:
                    tex_cache[ck] = arr_b
            base_img = tex_cache.get(ck)
            # In glTF, if baseColorFactor is omitted alongside a texture, default multiplier is (1,1,1,1)
            if base_img is not None and bcf is None:
                rgba = (1.0, 1.0, 1.0, 1.0)

        raw_nt = getattr(mat, "normalTexture", None)
        if raw_nt is not None:
            ck = (id(raw_nt), "RGB")
            if ck not in tex_cache:
                arr_n = _pil_to_gl_array(raw_nt, "RGB")
                if arr_n is not None:
                    tex_cache[ck] = arr_n
            normal_img = tex_cache.get(ck)

        raw_ao = getattr(mat, "occlusionTexture", None)
        raw_mr = getattr(mat, "metallicRoughnessTexture", None)
        if raw_ao is not None or raw_mr is not None:
            ck_orm = (id(raw_ao) ^ (id(raw_mr) << 1), "ORM")
            if ck_orm in tex_cache:
                orm_img = tex_cache[ck_orm]
                has_ao = raw_ao is not None
                has_mr = raw_mr is not None
            else:
                orm_img, has_ao, has_mr = _pack_orm_gl(raw_ao, raw_mr)
                if orm_img is not None:
                    tex_cache[ck_orm] = orm_img

        raw_em = getattr(mat, "emissiveTexture", None)
        if raw_em is not None:
            ck = (id(raw_em), "RGB_EM")
            if ck not in tex_cache:
                arr_e = _pil_to_gl_array(raw_em, "RGB")
                if arr_e is not None:
                    tex_cache[ck] = arr_e
            emissive_img = tex_cache.get(ck)

        mf = getattr(mat, "metallicFactor", None)
        if mf is None:
            mf = extra.get("metallic_factor")
        if mf is not None:
            metallic = float(np.clip(mf, 0.0, 1.0))
        elif has_mr:
            # glTF 2.0 spec default metallicFactor is 1.0 when metallicRoughnessTexture is present!
            metallic = 1.0

        rf = getattr(mat, "roughnessFactor", None)
        if rf is None:
            rf = extra.get("roughness_factor")
        if rf is not None:
            roughness = float(np.clip(rf, 0.04, 1.0))
        elif has_mr:
            # glTF 2.0 spec default roughnessFactor is 1.0 when metallicRoughnessTexture is present!
            roughness = 1.0

        normal_scale = float(extra.get("normal_scale", 1.0))
        alpha_mode = str(getattr(mat, "alphaMode", None) or extra.get("alpha_mode", "OPAQUE"))
        alpha_cutoff = float(getattr(mat, "alphaCutoff", None) or extra.get("alpha_cutoff", 0.5))
        ef = getattr(mat, "emissiveFactor", None)
        if ef is None:
            ef = extra.get("emissive_factor", (0.0, 0.0, 0.0))
        if ef is not None and len(ef) >= 3:
            emissive_factor = (float(ef[0]), float(ef[1]), float(ef[2]))

        if "glass" in mat_name.lower() and rgba[3] > 0.85 and base_img is None:
            rgba = (rgba[0], rgba[1], rgba[2], 0.36)
            alpha_mode = "BLEND"
    elif visual is not None and hasattr(visual, "main_color"):
        try:
            mc = np.asarray(visual.main_color, dtype=np.float32)
            if mc.size >= 3:
                mc = mc / 255.0 if mc.max() > 1.5 else mc
                rgba = (float(mc[0]), float(mc[1]), float(mc[2]), float(mc[3]) if mc.size >= 4 else 1.0)
        except Exception:
            pass

    return {
        "rgba": rgba,
        "metallic": metallic,
        "roughness": roughness,
        "mat_name": mat_name,
        "base_img": base_img,
        "normal_img": normal_img,
        "normal_scale": normal_scale,
        "orm_img": orm_img,
        "has_ao": has_ao,
        "has_mr": has_mr,
        "emissive_img": emissive_img,
        "emissive_factor": emissive_factor,
        "alpha_mode": alpha_mode,
        "alpha_cutoff": alpha_cutoff,
    }


def _compute_angle_weighted_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Pure vectorized O(F) angle-weighted vertex normals using np.bincount (no SciPy required)."""
    n_verts = len(verts)
    if n_verts == 0 or len(faces) == 0:
        return np.zeros((n_verts, 3), dtype=np.float32)

    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]

    e10 = v1 - v0
    e20 = v2 - v0
    e21 = v2 - v1

    fn = np.cross(e10, e20)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), 0.0)

    def _unit_safe(vec: np.ndarray) -> np.ndarray:
        ln = np.linalg.norm(vec, axis=1, keepdims=True)
        return np.where(ln > 1e-12, vec / np.maximum(ln, 1e-12), 0.0)

    u10 = _unit_safe(e10)
    u20 = _unit_safe(e20)
    u21 = _unit_safe(e21)

    a0 = np.arccos(np.clip(np.sum(u10 * u20, axis=1), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum((-u10) * u21, axis=1), -1.0, 1.0))
    a2 = np.maximum(0.0, np.pi - a0 - a1)

    valid_face = (fn_len[:, 0] > 1e-12).astype(np.float32)
    weights = np.stack((a0 * valid_face, a1 * valid_face, a2 * valid_face), axis=1).ravel()
    idx_flat = f.ravel()

    nx = np.bincount(idx_flat, weights=np.repeat(fn_unit[:, 0], 3) * weights, minlength=n_verts)
    ny = np.bincount(idx_flat, weights=np.repeat(fn_unit[:, 1], 3) * weights, minlength=n_verts)
    nz = np.bincount(idx_flat, weights=np.repeat(fn_unit[:, 2], 3) * weights, minlength=n_verts)

    vn = np.stack((nx, ny, nz), axis=1).astype(np.float32)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    bad = vn_len[:, 0] <= 1e-8
    vn = vn / np.maximum(vn_len, 1e-8)
    if np.any(bad):
        vn[bad] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return vn


def _compute_triangle_tangents(
    tri_pos: np.ndarray,
    tri_norm: np.ndarray,
    tri_uv: np.ndarray,
) -> np.ndarray:
    """Fast vectorized O(F) Gram-Schmidt orthogonalized tangents (N, 4) float32 matching OpenGL UVs."""
    n = tri_pos.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)
    p = tri_pos.reshape(-1, 3, 3)
    uv = tri_uv.reshape(-1, 3, 2)
    e1 = p[:, 1, :] - p[:, 0, :]
    e2 = p[:, 2, :] - p[:, 0, :]
    du1 = uv[:, 1, 0] - uv[:, 0, 0]
    dv1 = uv[:, 1, 1] - uv[:, 0, 1]
    du2 = uv[:, 2, 0] - uv[:, 0, 0]
    dv2 = uv[:, 2, 1] - uv[:, 0, 1]
    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)
    t_face = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    b_face = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    # Expand to 3 corners per face
    t_exp = np.repeat(t_face, 3, axis=0)
    b_exp = np.repeat(b_face, 3, axis=0)

    # Orthonormalize T against vertex normal N
    ndot = np.sum(tri_norm * t_exp, axis=1, keepdims=True)
    t_orth = t_exp - tri_norm * ndot
    t_len = np.linalg.norm(t_orth, axis=1, keepdims=True)
    good = t_len[:, 0] > 1e-6

    # Fallback tangent perpendicular to N for degenerate UV triangles
    up = np.where(np.abs(tri_norm[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]], dtype=np.float32), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    t_fb = np.cross(up, tri_norm)
    t_fb_len = np.linalg.norm(t_fb, axis=1, keepdims=True)
    t_fb = t_fb / np.maximum(t_fb_len, 1e-6)

    t_unit = np.where(good[:, None], t_orth / np.maximum(t_len, 1e-6), t_fb)
    handed = np.sum(np.cross(tri_norm, t_unit) * b_exp, axis=1)
    w = np.where(handed < 0.0, -1.0, 1.0).astype(np.float32)

    out = np.empty((n, 4), dtype=np.float32)
    out[:, :3] = t_unit
    out[:, 3] = w
    return np.ascontiguousarray(out, dtype=np.float32)


def _fast_edge_and_manifold_stats(faces: np.ndarray) -> tuple[int, int]:
    """Return (unique_edge_count, non_manifold_or_boundary_edge_count) via 1D packed int64 sort."""
    if len(faces) == 0:
        return 0, 0
    f = np.asarray(faces, dtype=np.int64)
    a = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    b = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    emin = np.minimum(a, b)
    emax = np.maximum(a, b)
    packed = (emin << 32) | emax
    packed.sort()
    if len(packed) == 0:
        return 0, 0
    is_new = np.empty(len(packed), dtype=bool)
    is_new[0] = True
    is_new[1:] = packed[1:] != packed[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(packed))
    counts = ends - starts
    return int(len(counts)), int(np.sum(counts != 2))


def _fast_degenerate_faces(verts: np.ndarray, faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    f = np.asarray(faces, dtype=np.int64)
    dup = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    v0 = verts[f[:, 0]]
    v1 = verts[f[:, 1]]
    v2 = verts[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    return int(np.sum(dup | (areas < 1e-10)))


def _count_components_fast(num_verts: int, faces: np.ndarray) -> int:
    """Fast path-compressed Union-Find over Python lists (zero SciPy/NetworkX dependency)."""
    if num_verts <= 0 or len(faces) == 0:
        return 0
    parent = list(range(num_verts))
    f_list = faces.tolist()
    for a, b, c in f_list:
        if 0 <= a < num_verts and 0 <= b < num_verts and 0 <= c < num_verts:
            ra = a
            while parent[ra] != ra:
                parent[ra] = parent[parent[ra]]
                ra = parent[ra]
            rb = b
            while parent[rb] != rb:
                parent[rb] = parent[parent[rb]]
                rb = parent[rb]
            if ra != rb:
                parent[rb] = ra
            rc = c
            while parent[rc] != rc:
                parent[rc] = parent[parent[rc]]
                rc = parent[rc]
            if ra != rc:
                parent[rc] = ra

    used = np.unique(faces[(faces >= 0) & (faces < num_verts)]).tolist()
    roots: set[int] = set()
    for v in used:
        r = v
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        roots.add(r)
    return len(roots)


def load_model_file(path: str | Path) -> LoadedModel:
    """Load a GLB, glTF, OBJ, or STL model with full PBR textures & hierarchy rapidly."""
    target = Path(path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Model file not found: {target}")

    with log_stage(logger, "mesh_load_cpu", target.name):
        glb_extras, node_mesh_idx = _read_glb_metadata(target)
        tex_cache: dict[tuple[int, str], np.ndarray] = {}
        scene_or_mesh: Any = trimesh.load(str(target), force="scene", process=False)
        submeshes: list[SubMeshData] = []
        mat_names: set[str] = set()
        obj_names: list[str] = []

        total_verts = 0
        total_edges = 0
        total_faces = 0
        unique_verts = 0
        unique_faces = 0
        seen_geoms: set[str | int] = set()
        non_manifold = 0
        components = 0
        degenerate = 0
        all_watertight = True

        global_min = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float32)
        global_max = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float32)

        parents_map: dict[str, str] = {}
        if isinstance(scene_or_mesh, trimesh.Scene):
            try:
                parents_map = {str(k): str(v) for k, v in dict(scene_or_mesh.graph.transforms.parents).items()}
            except Exception:
                parents_map = {}
            geometries: list[tuple[str, str, trimesh.Trimesh, np.ndarray]] = []
            if scene_or_mesh.graph and scene_or_mesh.graph.nodes_geometry:
                for node_name in scene_or_mesh.graph.nodes_geometry:
                    transform, geom_name = scene_or_mesh.graph[node_name]
                    geom = scene_or_mesh.geometry.get(geom_name)
                    if isinstance(geom, trimesh.Trimesh):
                        geometries.append((str(node_name), str(geom_name), geom, np.asarray(transform, dtype=np.float64)))
            else:
                for geom_name, geom in scene_or_mesh.geometry.items():
                    if isinstance(geom, trimesh.Trimesh):
                        geometries.append((str(geom_name), str(geom_name), geom, np.eye(4, dtype=np.float64)))
        elif isinstance(scene_or_mesh, trimesh.Trimesh):
            geometries = [(target.stem, target.stem, scene_or_mesh, np.eye(4, dtype=np.float64))]
        else:
            geometries = []

        for node_name, geom_name, raw_geom, xform in geometries:
            if len(raw_geom.vertices) == 0 or len(raw_geom.faces) == 0:
                continue
            raw_v = np.asarray(raw_geom.vertices, dtype=np.float64)
            faces = np.asarray(raw_geom.faces, dtype=np.int32)
            if np.allclose(xform, np.eye(4)):
                verts = np.ascontiguousarray(raw_v, dtype=np.float32)
            else:
                hom = raw_v @ xform[:3, :3].T + xform[:3, 3]
                verts = np.ascontiguousarray(hom, dtype=np.float32)

            vnorms = _compute_angle_weighted_normals(verts, faces)
            tri_pos = np.ascontiguousarray(verts[faces].reshape(-1, 3), dtype=np.float32)
            tri_norm = np.ascontiguousarray(vnorms[faces].reshape(-1, 3), dtype=np.float32)

            # Extract UVs & tangents if present
            tri_uv: np.ndarray | None = None
            tri_tan: np.ndarray | None = None
            vis = getattr(raw_geom, "visual", None)
            uv_raw = getattr(vis, "uv", None) if vis is not None else None
            if uv_raw is not None:
                uv_arr = np.asarray(uv_raw, dtype=np.float32)
                if uv_arr.ndim == 2 and uv_arr.shape[0] == len(verts) and uv_arr.shape[1] >= 2:
                    tri_uv = np.ascontiguousarray(uv_arr[faces, :2].reshape(-1, 2), dtype=np.float32)
                    tri_tan = _compute_triangle_tangents(tri_pos, tri_norm, tri_uv)

            mp = _extract_material_props(raw_geom, node_name, glb_extras, tex_cache)
            mat_names.add(mp["mat_name"])
            obj_names.append(node_name)

            bmin_g = verts.min(axis=0)
            bmax_g = verts.max(axis=0)
            cent_g = 0.5 * (bmin_g + bmax_g)

            submeshes.append(
                SubMeshData(
                    name=node_name,
                    positions=tri_pos,
                    normals=tri_norm,
                    color_rgba=mp["rgba"],
                    metallic=mp["metallic"],
                    roughness=mp["roughness"],
                    material_name=mp["mat_name"],
                    vertex_count=int(len(verts)),
                    face_count=int(len(faces)),
                    texcoords=tri_uv,
                    tangents=tri_tan,
                    base_color_image=mp["base_img"],
                    normal_image=mp["normal_img"],
                    normal_scale=mp["normal_scale"],
                    orm_image=mp["orm_img"],
                    has_ao_map=mp["has_ao"],
                    has_mr_map=mp["has_mr"],
                    emissive_image=mp["emissive_img"],
                    emissive_factor=mp["emissive_factor"],
                    alpha_mode=mp["alpha_mode"],
                    alpha_cutoff=mp["alpha_cutoff"],
                    mesh_datablock_name=geom_name,
                    parent_node_name=parents_map.get(node_name, ""),
                    bounds_min=[round(float(x), 5) for x in bmin_g],
                    bounds_max=[round(float(x), 5) for x in bmax_g],
                    centroid=[round(float(x), 5) for x in cent_g],
                )
            )

            u_edges, nm_edges = _fast_edge_and_manifold_stats(faces)
            degen_f = _fast_degenerate_faces(verts, faces)
            total_verts += int(len(verts))
            total_edges += u_edges
            total_faces += int(len(faces))
            uniq_key: str | int = node_mesh_idx[node_name] if node_name in node_mesh_idx else geom_name
            if uniq_key not in seen_geoms:
                seen_geoms.add(uniq_key)
                unique_verts += int(len(verts))
                unique_faces += int(len(faces))
            non_manifold += nm_edges
            degenerate += degen_f
            components += _count_components_fast(len(verts), faces)
            all_watertight = all_watertight and (nm_edges == 0 and len(faces) > 0)

            global_min = np.minimum(global_min, bmin_g)
            global_max = np.maximum(global_max, bmax_g)

        if submeshes and np.isfinite(global_min).all():
            bmin = [round(float(x), 5) for x in global_min]
            bmax = [round(float(x), 5) for x in global_max]
            dims = [round(float(global_max[i] - global_min[i]), 5) for i in range(3)]
        else:
            bmin = [0.0, 0.0, 0.0]
            bmax = [0.0, 0.0, 0.0]
            dims = [0.0, 0.0, 0.0]
            all_watertight = False

        stats = MeshStats(
            source="trimesh",
            object_count=len(submeshes),
            vertex_count=total_verts,
            edge_count=total_edges,
            face_count=total_faces,
            triangle_count=total_faces,
            unique_vertex_count=unique_verts,
            unique_triangle_count=unique_faces,
            material_names=sorted(mat_names),
            object_names=obj_names,
            non_manifold_edges=non_manifold,
            disconnected_components=components,
            degenerate_faces=degenerate,
            watertight=all_watertight if submeshes else None,
            bounds_min=bmin,
            bounds_max=bmax,
            dimensions=dims,
        )
        return LoadedModel(path=str(target), submeshes=submeshes, stats=stats)
