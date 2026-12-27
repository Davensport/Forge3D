# Forge3D Phase 4.5 Architecture — Universal Modular Asset System, Regional Reconstruction & Early Texturing Feasibility

> **Status**: **Decisions 1–6 Approved — Milestones 4.5A, 4.5B, 4.5B.1 & 4.5B.2 Complete & Verified** (Phase 5A, 4.5C, 5B+ pending explicit approval)  
> **Baseline Commit**: `main` at `63bfc3f` (4.5A verified `82d8132`; 4.5B `85061a7`; 4.5B.1 `63bfc3f`; 4.5B.2 verified 2026-12-26)  
> **Date**: 2026-12-26  
> **Target Hardware**: Windows 11 Home / AMD Ryzen 9 7900X / NVIDIA RTX 4070 Ti SUPER (16 GB VRAM) / 32 GB DDR5 RAM / Blender 5.2.3 LTS / Python 3.13  
> **Scope Guard**: Zero new model/dependency downloads; zero modifications to existing user projects (`H:\Forge3D\Projects\*`), references (`H:\Forge3D\References\Drake Head\*`), or preserved 4.5A candidates. Phase 5A+ awaiting explicit user approval.

---

## 1. Executive Summary & Core Architectural Principles

Forge3D remains a **universal, local-first, offline-first, AI-assisted 3D asset creation and refinement studio**. While standalone head generation (`Scout Head Test`: `287k` verts / `574k` tris) dramatically outperforms a whole-body head (`Scout Human Test`: `~4.8k` verts above the neck), the architecture designed here **must not hardcode character-only assumptions** into its core.

It serves all asset classes uniformly:

- Humans and humanoids · Creatures and animals
- Armor and clothing · Weapons and equipment
- Buildings and modular architecture · Doors, windows, and structural components
- Furniture and props · Trees, foliage, and vegetation
- Vehicles and mechanical objects · Environmental assets · Arbitrary custom objects

Complete single-asset generation (`Generate` → `Inspect` → `Refine Studio`) is preserved unchanged. Optional modular and regional workflows layer cleanly on top.

### Two First-Class Assembly Modes

Forcing every modular replacement through destructive seam welding creates needless risk, breaks UV/material independence, and slows iteration. Phase 4.5 establishes **two distinct assembly modes**:

| Mode | Name | Geometry Strategy | Typical Assets | Godot 4.x Export Representation |
| --- | --- | --- | --- | --- |
| **Mode 1** | **Rigid / Detachable Socket Assembly** | Separate child objects parented to named socket empties (`Forge3D_Socket_<id>`). Zero destructive seam welding. Independent UVs, materials, and instant variant swapping. | Chest locks/lids, doors, windows, modular wall/roof tiles, weapons, blades/guards/hilts, helmets, shoulder armor, wheels, foliage clusters, swappable horns/wings. | Parent-child `Node3D` hierarchy + socket empties (`BoneAttachment3D`-ready). |
| **Mode 2** | **Seam-Integrated Organic Merge** | Oriented cut plane/region extraction + rigid/isotropic-scale fit + **Localized Collar-Band Seam Integration** strictly masked to a narrow `2–5%` junction band using Phase 4B geodesic `Forge3D_Lock_*` protection. Never runs global voxel remeshing. Source components & socket transforms stay archived non-destructively. | Scout Head → Scout Human neck, Drake High-Res Head → Drake neck, integrated creature limbs/tails, sculpted statue repairs. | Merged watertight mesh (with preserved source component archive) + optional material-zone masks. |

### Preserved Phase 1–4D Hard Invariants

Every Phase 4.5 and Phase 5A component inherits all existing Forge3D invariants without exception:

- **Strict Environment Isolation**: `.venv` (Python 3.13 desktop orchestrator, zero PyTorch/CUDA), `.venv-ai` (PyTorch `2.14.1+cu126` + `hy3dgen v2.0.2`), optional `.venv-vision`, and Blender 5.2.3 LTS (`blender_addon/forge3d_bridge/` using **only** Python stdlib, `bpy`, `bmesh`, and `mathutils`).
- **Loopback Security & Offline Boundary**: `127.0.0.1` OS-assigned ephemeral ports (`port=0`), 256-bit constant-time authenticated IPC, allowlisted Pydantic-validated `ToolRegistry` (no `eval`/`exec`/shell), `FORGE3D_STRICT_OFFLINE=1` + `HF_HUB_OFFLINE=1`.
- **No Unsolicited Downloads**: Exact file manifests, sizes, disk checks, SHA-256 verification, and license disclosures require explicit user confirmation in `ModelManagerService`.
- **Non-Destructive Provenance**: Raw meshes untouched in `meshes/generated_raw/` and `components/<id>/raw/` with SHA-256 verification before and after operations; atomic metadata writes (`atomic_write_text()`); SQLite WAL mode (`project.db`); transactional rollback via `RepairTransaction`.
- **Human Authority**: `suggest_only` remains the default approval mode. Advisory VLM observations (`Qwen3-VL-8B`) never authorize destructive edits autonomously. Real-world `T2` operations require explicit human approval.
- **UI Responsiveness & OpenGL 3.3 Core**: Zero synchronous mesh loading, IPC, baking, or SHA-256 work on the Qt main thread; `O(F)` / `O(F log F)` NumPy geometry paths; `glLineWidth(1.0)` Core Profile compliance.

---

## 2. Existing vs. New Capabilities Assessment

Forge3D already contains most of the transactional, inspection, GPU-coordination, and Blender execution foundation required for Phase 4.5. Nothing needs to be rebuilt from scratch.

| Module / Subsystem | Location | Status | Phase 4.5 / 5A Action |
| --- | --- | --- | --- |
| Primary Shape Generator | `src/forge3d/generation/` (`Hunyuan3DLocalBackend`, `hunyuan3d-2mv`, `4.59 GiB`, `5.3–5.8 GiB` peak VRAM) | Verified | **Reuse As-Is** — Invoke standalone for regional/component generation (zero new shape download required for 4.5A/4.5B). |
| GPU Residency Coordinator | `src/forge3d/hardware/gpu_manager.py` | Verified | **Reuse As-Is** — Already defines `"generation"`, `"vision"`, `"blender_render"`, `"viewport"`, and reserved `"texture"` slots with `2,048 MiB` reserve. |
| Sandbox, Transactions & Sessions | `src/forge3d/refinement/` (`sandbox.py`, `transaction.py`, `session.py`, `session_worker.py`) | Verified | **Reuse As-Is** — Wrap extractions, fittings, and seam merges inside `WorkingCopySandbox` + `RepairTransaction` for atomic rollback & crash recovery. |
| Render Worker & Live Blender Sync | `src/forge3d/refinement/worker_pool.py`, `blender_sync.py` | Verified | **Reuse & Extend** — Keep `ManagedRenderWorker` RSS recycling; extend sync manager to mirror `Forge3D_Assembly` hierarchy alongside `Forge3D_Refined` without touching `Forge3D_Generated` or user objects. |
| Guarded `T0`/`T1`/`T2` Mesh Ops | `blender_addon/forge3d_bridge/repair_ops.py`, `deform_ops.py` | Verified | **Reuse As-Is** — Run `clean_degenerate_geometry`, `remove_small_floaters_guarded`, and geodesic `Forge3D_Lock_*` masks on extracted and newly generated components before fitting. |
| `O(F)` Geometry & Mesh Loading | `src/forge3d/viewport/mesh_loader.py`, `src/forge3d/inspection/geometry.py` | Verified | **Reuse As-Is** — Fast loading, 13 render-vs-geometric topology metrics, and pure-NumPy normal/edge analysis. |
| Regional Inspection Helpers | `src/forge3d/inspection/regional.py`, `agent_interface.py` | Verified | **Extend** — Reuse `AssetRegion`, `RegionalReferenceItem`, `ReferenceProvenance`, `crop_reference_for_region`, and `render_closeup_for_region`; add oriented 3D cut-plane definitions, multi-view auto-cropping, and dedicated component reference sets. |
| Project & Domain Models | `src/forge3d/core/models.py`, `src/forge3d/project/manager.py`, `src/forge3d/core/database.py` | Verified | **Extend** — Generalize `AssetCategory` beyond `character`/`organic`/`precision`/`prop` (add universal categories + freeform `asset_tags`); add `components/`, `assemblies/`, `textures/` subdirs and 5 new SQLite WAL tables. |
| Viewport & Rendering | `src/forge3d/viewport/gl_viewport.py`, `src/forge3d/ui/widgets/` | Verified | **Extend** — Add interactive oriented cut-plane / socket gizmo overlays (4.5A/4.5B), multi-component visibility/selection tree, and OpenGL 3.3 Core `sampler2D` PBR shader (5A). |
| Blender Component & Texture Ops | `blender_addon/forge3d_bridge/` | Verified | **New Modules** — `component_ops.py` (4.5A/4.5B: plane/box/geodesic cut, socket empties, transform fit, collar-band merge, modular GLB export) and `texture_ops.py` (5A: decimate proxy, UV pack, high-to-low bake, Principled BSDF setup). Zero third-party pip deps. |
| Universal Component Engine | `src/forge3d/components/` | **New** | `schemas.py`, `assembly_graph.py`, `region_selector.py`, `regional_generator.py` (4.5A); `fitter.py`, `seam_integrator.py` (4.5B); `library.py` (4.5C). |
| Texturing & PBR Pipeline | `src/forge3d/texturing/` | **New** | `mesh_prep.py`, `uv_unwrap.py`, `baking.py`, `projection.py`, `pbr_materials.py` (5A); `texture_worker.py` (5A optional / 5B full AI PBR). |

---

## 3. Universal Component Data Model, Storage & SQLite Schema

All schemas use **Pydantic v2** with zero character-specific fields. Semantic meaning (e.g., `"head"`, `"lock"`, `"lid"`, `"door_leaf"`, `"blade"`, `"wheel_fl"`, `"branch_a"`) lives exclusively in freeform `role_tag` and `compatibility_tags`.

### 3.1 Core Data Models (`src/forge3d/components/schemas.py`)

```text
Transform3D
  position: [float, float, float]       # Canonical Blender Z-up coordinates
  rotation_xyzw: [float, float, float, float]
  scale: [float, float, float]
  coord_frame: "blender_z_up"           # Converted explicitly to glTF Y-up on export

RegionCutSpec
  selection_mode: "oriented_plane" | "oriented_box" | "geodesic_seed_radius" | "connected_component"
  plane_origin: [float, float, float]
  plane_normal: [float, float, float]   # Unit vector pointing toward extracted region
  bounds_local_min / max: [float, float, float] | None
  seed_points: list[[float, float, float]]
  geodesic_radius_ratio: float          # Object-diagonal relative
  collar_width_frac: float              # Narrow seam-transition band (0.02..0.06)
  protected_aabbs: list[dict]           # Immutable exclusion boxes

AttachmentSocket
  socket_id: str
  owner_component_id: str
  name: str                             # Exported as empty "Forge3D_Socket_<name>"
  local_transform: Transform3D
  interface_radius: float
  interface_normal: [float, float, float]
  compatibility_tags: list[str]         # e.g. ["head_mount", "standard_lock_v1"]
  attachment_mode: "rigid_socket" | "seam_merge"
  collision_clearance_ratio: float      # Tolerance for neighbor interpenetration check
  rig_bone_hint: str | None             # Optional metadata for Phase 7 BoneAttachment3D

ComponentNode
  component_id: str
  name: str
  role_tag: str                         # Freeform, asset-agnostic
  parent_component_id: str | None
  attached_socket_id: str | None
  assembly_mode: "root" | "rigid_socket" | "seam_merge"
  source_type: "extracted" | "generated_regional" | "imported" | "procedural"
  raw_mesh_rel_path: str                # Immutable original
  raw_sha256: str
  active_mesh_rel_path: str             # Working / refined mesh
  active_sha256: str
  regional_ref_ids: list[str]           # Links to dedicated or auto-cropped refs
  material_slot_ids: list[str]          # Independent PBR bindings
  variant_group: str | None             # e.g. "lock_style" (active variant swap)
  active_variant_id: str | None
  status: "draft" | "cleaned" | "fitted" | "integrated" | "textured" | "archived"
  locked: bool

SeamIntegrationSpec
  collar_width_frac: float              # 0.02..0.05 of interface diameter
  density_match_mode: "local_collar_subdivide_decimate" | "masked_collar_remesh"
  shrinkwrap_strength: float            # 0.0..0.6, strictly inside collar band
  taubin_iterations: int                # Tangential smoothing inside collar only
  preserve_sharp_deg: float             # Hard-edge lock angle
  protected_regions: list[dict]         # e.g. face zone, shoulder armor, torso

AssemblyGraph
  assembly_id: str
  name: str
  asset_category: str                   # Extended universal AssetCategory
  asset_tags: list[str]
  root_component_id: str
  nodes: dict[str, ComponentNode]
  sockets: dict[str, AttachmentSocket]
  active_variants: dict[str, str]
  merged_cache_rel_path: str | None     # Derived composite GLB; never replaces nodes
  merged_cache_sha256: str | None

TextureSetRecord
  texture_set_id: str
  target_id: str                        # component_id or assembly_id
  uv_method: "xatlas" | "blender_smart_uv" | "blender_angle_based" | "existing_uv"
  proxy_mesh_rel_path: str              # Decimated UV-mapped working mesh
  high_poly_source_sha256: str          # Immutable bake source fingerprint
  resolution: int                       # 1024 | 2048 | 4096
  texel_density: float | None
  albedo_path: str | None
  normal_path: str | None
  roughness_path: str | None
  metallic_path: str | None
  ao_path: str | None
  height_path: str | None
  emissive_path: str | None
  packed_orm_path: str | None           # Optional R=AO, G=Roughness, B=Metallic for Godot
  generation_source: "ref_projection" | "mv_adapter" | "hunyuan_paint" | "procedural"
  material_zones_json: str              # Vertex-group material zone bindings
```

### 3.2 Universal `AssetCategory` Extension (`src/forge3d/core/models.py`)

Extend the existing enum (`character`, `organic`, `precision`, `prop`) without breaking existing projects:
`character` · `creature` · `apparel_armor` · `weapon_equipment` · `architecture` · `furniture_prop` · `vegetation` · `vehicle_mechanical` · `environment` · `organic` · `precision` · `prop` · `custom` — paired with freeform `asset_tags: list[str]`.

### 3.3 Project Directory Additions (`src/forge3d/project/manager.py`)

```text
<ProjectRoot>/
  references/originals/                 # Existing (unchanged)
  references/processed/                 # Existing (unchanged)
  meshes/generated_raw/                 # Existing immutable full-asset raws
  meshes/refinement_work/               # Existing transactional work
  components/
    <component_id>/
      raw/                              # Immutable extracted/generated/imported component GLB
      working/                          # Active cleaned/fitted component GLB
      refs/                             # Dedicated or auto-cropped component reference images
      checkpoints/                      # Component-local rollback checkpoints
  assemblies/
    <assembly_id>.json                  # Atomic snapshot of AssemblyGraph
    <assembly_id>_merged_cache.glb      # Derived composite export (optional, Mode 2)
  textures/
    <target_id>/
      proxy.glb                         # Decimated UV-mapped mesh
      bake_source.sha256                # High-poly bake provenance
      albedo.png, normal.png, roughness.png, metallic.png, ao.png, orm.png
  exports/                              # Safe non-overwriting modular/merged GLBs
```

*Deferred to Milestone 4.5C*: Shared cross-project reusable library at `H:\Forge3D\ComponentLibrary\` (indexed by `compatibility_tags`, dimensions, preview thumbnail, material presets, and provenance SHA-256).

### 3.4 SQLite WAL Schema Additions (`src/forge3d/core/database.py`)

- `components`: `id`, `assembly_id`, `name`, `role_tag`, `parent_component_id`, `attached_socket_id`, `assembly_mode`, `source_type`, `raw_mesh_path`, `raw_sha256`, `active_mesh_path`, `active_sha256`, `variant_group`, `status`, `locked`, `metadata_json`, `created_at`, `updated_at`.
- `component_sockets`: `id`, `owner_component_id`, `name`, `transform_json`, `interface_radius`, `interface_normal_json`, `compatibility_tags_json`, `attachment_mode`, `rig_bone_hint`, `created_at`.
- `assemblies`: `id`, `name`, `asset_category`, `root_component_id`, `active_variants_json`, `merged_cache_path`, `merged_cache_sha256`, `graph_json_path`, `created_at`, `updated_at`.
- `component_history`: `id`, `component_id`, `assembly_id`, `action` (`extract` | `generate` | `replace` | `fit` | `seam_merge` | `variant_swap` | `restore`), `before_sha256`, `after_sha256`, `checkpoint_path`, `metrics_json`, `approval_source`, `created_at`.
- `texture_sets`: `id`, `target_id`, `uv_method`, `proxy_mesh_path`, `high_poly_sha256`, `resolution`, `maps_json`, `generation_source`, `material_zones_json`, `created_at`, `updated_at`.

### 3.5 Godot 4.x Modular glTF / GLB Export Contract

1. **Hierarchy Preservation**: Export Mode 1 components as distinct child mesh nodes under clean `Node3D` parents with applied unit scale (`1, 1, 1`).
2. **Socket Empties**: Export every `AttachmentSocket` as an empty transform node named `Socket_<name>` (converted explicitly from Blender Z-up to glTF Y-up) carrying `extras` metadata (`compatibility_tags`, `attachment_mode`, `rig_bone_hint`).
3. **Materials**: Strictly GLTF 2.0 Principled BSDF sockets (`Base Color`, `Metallic`, `Roughness`, `Normal` via `ShaderNodeNormalMap`, `Emission Color`, optional packed `ORM` channel map) so Godot `StandardMaterial3D` imports with zero manual shader rewiring.
4. **Future Rigging Compatibility**: `rig_bone_hint` enables Phase 7 to snap detachable armor/helmets/weapons directly into `BoneAttachment3D` nodes without re-authoring sockets.

---

## 4. Regional Generation, Extraction & Assembly Workflows

```mermaid
flowchart LR
    A["Full Asset or Raw Mesh"] --> B["Workflow A: Region Select & Extract"]
    B --> C["Base + AttachmentSocket"]
    B --> D["Extracted Region Backup"]
    C --> E["Workflow B: Regional Refs + Hunyuan3D-2mv"]
    D --> E
    E --> F["T0/T1 Hygiene on Working Copy"]
    F --> G["Workflow C: Fit, Scale & Collision Check"]
    G --> H{"Assembly Mode?"}
    H -->|"Mode 1: Detachable"| I["Rigid Socket Parenting (No Welding)"]
    H -->|"Mode 2: Integrated"| J["Collar-Band Seam Merge (Geodesic Locks)"]
    I --> K["Assembly Graph + Godot GLB"]
    J --> K
    K --> L["Workflow E: Independent Refine Studio / 5A Texturing"]
```

### Workflow A — Region Selection & Non-Destructive Extraction
1. User selects a target region in the viewport using one of four deterministic methods (0 VRAM):
   - **Oriented 3D Cut Plane** (handles tilted necks, angled fins, diagonal joints — critical for Drake).
   - **Oriented 3D Bounding Box** (locks, panels, architectural modules).
   - **Geodesic Seed + Radius** (organic bumps, cheek spikes, localized dents — reuses Phase 4B split-safe Dijkstra).
   - **Connected Component Picker** (separate accessories, existing detached parts).
2. Optional future *assisted* AI segmentation (`SAMPart3D`) sits behind explicit approval in Milestone 4.5C.
3. Extraction writes both the **trimmed base copy** (with an inferred `AttachmentSocket` frame placed at the cut centroid/normal) and the **extracted region backup** into `components/<id>/raw/`. The original full mesh stays untouched and SHA-256 verified.

### Workflow B — Regional Reference Preparation & High-Res Generation
1. **Two Supported Reference Paths**:
   - *Auto-Cropped Full-Asset Refs*: Reuse `crop_reference_for_region()` (`src/forge3d/inspection/regional.py`) across aligned `front`/`back`/`left`/`right` views with recorded `ReferenceProvenance`.
   - *Dedicated Component Refs*: User uploads high-resolution close-ups (e.g., dedicated Drake Head front, side, 3/4, back views). Dedicated refs override auto-crops for detail generation.
2. **Standalone High-Res Generation**: Invoke existing `Hunyuan3D-2mv` (`256³–380³`, `~5.3–5.8 GiB` VRAM) strictly on the isolated component, devoting the full Marching Cubes grid to the component instead of `5–10%` of a full-body grid.
3. Generate `1–3` sequential candidates; run guarded `T0`/`T1` hygiene (`clean_degenerate_geometry`, `remove_small_floaters_guarded`) on isolated working copies before fitting (essential when outputs contain `20+` tiny floaters, as measured on `Scout Head Test`).

### Workflow C — Alignment, Scaling, Fitting & Collision Check
1. **Coarse Alignment**: Snap component interface frame to host `AttachmentSocket` frame (centroid + aligned interface normal + canonical front `-Y` orientation).
2. **Scale Estimation**: Compute cross-sectional interface diameter ratio (at the true neck/mount contour, **not** full-object AABB — prevents bust pedestals or horns from skewing scale).
3. **Fine Alignment**: Optional rigid + isotropic-scale ICP on the interface collar ring, plus interactive viewport gizmo override (translate/rotate/uniform scale).
4. **Collision / Interpenetration Check**: Fast AABB/BVH overlap test against sibling components and protected host regions (shoulders, torso, frame trim). Report overlap depth and flag conflicts before committing.

### Workflow D — Mode 1 (Rigid Socket) vs. Mode 2 (Seam-Integrated Merge)

```mermaid
flowchart TD
    S["Aligned Replacement Component"] --> M{"Mode?"}
    M -->|"Mode 1: Rigid Socket"| R1["Optional Host Mount Flatten/Recess"]
    R1 --> R2["Parent to Forge3D_Socket_<id> in Forge3D_Assembly"]
    R2 --> R3["Zero Seam Topology Edits; Independent UVs/Mats"]
    M -->|"Mode 2: Seam-Integrated"| O1["Clip Excess Pedestal / Overlap Ring"]
    O1 --> O2["Build Geodesic Locks: Face/Target + Body/Armor"]
    O2 --> O3["Collar-Band Density Match (Local Subdiv/Decimate)"]
    O3 --> O4["Boolean Union or Boundary Bridge"]
    O4 --> O5["Masked Shrinkwrap + Tangential Taubin (Collar ONLY)"]
    O5 --> O6["Reinspect + Accept or Atomic Rollback"]
```

- **Strict Rule for Mode 2**: Global voxel remeshing across the whole merged asset is **prohibited** because it destroys high-frequency facial landmarks (eyes, eyelids, nostrils) and sharp armor edges. Remeshing or density matching is confined strictly to the `2–5%` collar band.
- Every Mode 2 merge executes inside `RepairTransaction` with automatic rollback on non-manifold regression, boundary leaks, protected-region displacement (`<= 1e-4`), or excessive silhouette drift.

### Workflow E — Independent Component Refinement & History
Any `ComponentNode` can open in the existing Phase 4D `Refine Studio` using its own isolated working copy, frozen camera set, deformation masks, SQLite `refinement_timeline`, and checkpoints. Accepted changes update `active_sha256` in the `AssemblyGraph` and trigger a fast re-sync of `Forge3D_Assembly` without invalidating untouched siblings.

---

## 5. Real-World Initial Proofs of Concept (Read-Only Empirical Analysis)

All metrics below were collected strictly **read-only** from existing projects under `H:\Forge3D\Projects\*` without modifying any file.

| Asset | File Analyzed | Verts / Tris | Watertight / Topo | Blender AABB Dims `[X, Y, Z]` | Key Empirical Finding |
| --- | --- | --- | --- | --- | --- |
| **Scout Human Test** | `20261226_021901_hunyuan3d-2mv_c1_s42_155435.glb` (`2.75 MB`) | `79,974` / `159,948` (`geom=79,969`) | `True` · `nm=0` `bd=0` `deg=54` `comps=1` | `[0.987, 0.450, 1.988]` | Neck minimum at `88–90% Z` (`z=+0.751..+0.791`, `x_span=0.189`, `y_span=0.279`). Head above neck holds only **`~4,826` verts**. |
| **Scout Head Test** | `20261226_022338_hunyuan3d-2mv_c1_s42_f34a8d.glb` (`9.85 MB`) | `287,012` / `573,964` (`geom=286,998`) | `True` · `nm=0` `bd=0` `deg=196` **`comps=22 (21 floaters)`** | `[1.617, 1.951, 1.987]` | Bottom `0–10% Z` (`z=-0.998..-0.799`) is a wide bust pedestal (`x_span=1.590`). True neck minimum sits at **`10–20% Z`** (`z=-0.799..-0.601`, `x_span=0.924`). |
| **Drake Creature Test** | `v01_20261226_190622_clean_degenerate_geometr.glb` (`26.45 MB`) | `770,501` / `1,540,974` (`geom=770,501`) | `True` · `nm=0` `bd=0` `deg=5` `comps=7 (6 floaters)` | `[1.588, 1.852, 1.994]` | Shoulders/pauldrons: `65–75% Z` (`x_span=1.03–1.10`, `ctr_y=-0.38..-0.46`). Neck pinch: **`80–85% Z`** (`z=+0.596..+0.696`, `x_span=0.587`, **`ctr_y=-0.518`** forward lean). Head+horns: `85–100% Z` (`~77k` verts). |
| **Treasure Chest Test** | `20261226_012613_hunyuan3d-2mv_c1_s42_80092e.glb` (`8.48 MB`) | `247,094` / `494,204` (`geom=247,086`) | `True` · `nm=0` `bd=0` `deg=52` `comps=1` | `[1.988, 1.637, 1.310]` | Front lock clasp protrudes cleanly in frontmost `8% -Y` (`x=[-0.234, 0.227]`, `y=[-0.822, -0.691]`, `z=[-0.258, 0.195]`, `4,215` verts). Lid seam near `z ≈ 0.00..+0.05` (`50–55% Z`). |

*Note*: All 4 raw meshes currently have `has_uv=False`, `has_nrm=False`, and `mats=[]` — confirming Phase 5A requires mesh prep + UV unwrapping before texturing.

### 5.1 PoC A — `Scout Human Test` + `Scout Head Test` *(Mode 2 Flagship)*
- **Feasibility**: **High** — Ideal proof of Mode 2 Seam-Integrated Organic Merge.
- **Measured Challenges**:
  1. **`~59×` vertex density jump**: `~4.8k` verts in the original Scout Human head band vs `287k` verts in Scout Head. Naive 1:1 edge-loop bridging will fail; requires **collar-band density matching**.
  2. **Pedestal clipping & scale**: Full-AABB height ratio (`0.160×`) is misleading due to the bust base (`0–10% Z`). Clipping below `z ≈ -0.78` exposes the real neck cylinder (`x_span ≈ 0.924`) yielding an estimated isotropic scale ratio of **`~0.155–0.165×`** (finalized via neck-ring fit + visual confirmation).
  3. **Mandatory pre-merge hygiene**: Clean `21` floating fragments and `196` degenerate triangles on a disposable Scout Head copy before cutting/merging.
  4. **Protection zones**: `Forge3D_Lock_*` protects Scout Human shoulders/torso (`z <= +0.71`) and Scout Head facial landmarks (head local `z >= -0.55`).

### 5.2 PoC B — `Drake Creature Test` *(Mode 2 High-Res Head Gen + Phase 5A Hero)*
- **Feasibility**: **High** — Strongest demonstration of *end-to-end* visual leap (geometry + early texturing).
- **Measured Challenges**:
  1. **Forward-leaning neck**: Neck center shifts forward to `ctr_y=-0.518` between `80–85% Z`, right above broad shoulder armor (`x_span=1.03–1.10`). A horizontal Z-only cut risks clipping back pauldrons or lower jaw → requires an **oriented tilted cut plane**.
  2. **Dedicated head references**: Feeding dedicated high-resolution front/left/right/back Drake head references into already-installed `Hunyuan3D-2mv` at `380³` devotes `~250k–350k` verts purely to **eyes, eyelids, nostrils, mouth, jaw, cheek spikes, and horns** (`~4×` sharper feature density than the current `~77k` upper band).
  3. **Armor protection**: Lock masks freeze shoulders, pauldrons, torso, and wings during collar-band seam integration.

### 5.3 PoC C — `Treasure Chest Test` Lock & Lid *(Mode 1 Universal Non-Character Proof)*
- **Feasibility**: **Very High** — Proves Forge3D's core component system is genuinely asset-agnostic.
- **Concrete Plan**:
  - **Front Lock Replacement**: Clip/flatten the protruding lock pad (`frontmost 8% -Y`), place `Forge3D_Socket_front_lock` oriented to `-Y`, attach a standalone generated/procedural lock variant with zero seam welding.
  - **Articulated Lid Split**: Horizontal cut near `50–55% Z` (`z ≈ 0.00..+0.05`) + rear `+Y` pivot socket `Forge3D_Socket_lid_hinge`, validating modular hierarchy & pivot export to Blender and Godot.

---

## 6. Local AI Model & Technology Review

Evaluated **installed assets first**, followed by current open-source/local options verified against documentation.

| Category | Technology | Capabilities / Key Limits | VRAM / RAM / Disk | Win11 / Py3.13 / Blender 5.2 | License / Commercial | Complexity | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Installed Shape** | **`Hunyuan3D-2mv`** *(installed)* | 1–4 view shape gen (`256³–380³`), great standalone regional detail; no UV/PBR | `5.3–5.8 GiB` VRAM · `4.59 GiB` disk | Verified (`hy3dgen v2.0.2`) | Tencent Community *(EU/UK/KR exclusions)* | None (done) | **ADOPT NOW** (Primary 4.5A/B gen) |
| **Installed VLM** | **`Qwen3-VL-8B Q8_0`** *(installed)* | Advisory semantic QA only (`~41%` precision; never edit-authoritative) | `14.3 GiB` VRAM · `74.6%` RAM · `9.19 GiB` | Verified (`llama.cpp`) | Apache 2.0 | None (done) | **Keep Advisory-Only** |
| **Shape Gen (Alt)** | `Hunyuan3D-2.1 / 2.5 / Omni` | Higher-detail shape (3.3B); full PBR Paint needs `21–29 GB` VRAM | `~10 GB` shape · `21–29 GB` full PBR | Win feasible w/ offload; MSVC CUDA rasterizer fragile | Tencent Community *(EU/UK/KR exclusions)* | High (PBR) | **Defer** until 2mv bottlenecks |
| **Shape Gen (Alt)** | `Direct3D-S2` | Sparse SDF (`512`–`1024`), clean hard surfaces | `~10 GB` @ 512 · `~24 GB` @ 1024 | Moderate (custom sparse ops) | **MIT** | Medium–High | **Optional Watchlist** |
| **Shape Gen (Alt)** | `Hi3DGen` | Normal-map bridge, strong single-view relief/props; single-view only | `~12–16 GB` VRAM | Good (PyTorch/ComfyUI ports) | **MIT** | Medium | **Strong Optional Catalog Entry** |
| **Shape Gen (Alt)** | `TripoSG` | Fast 1.5B shape; single-view only | `~8 GB` VRAM | Good | **MIT** | Low–Medium | **Optional** |
| **Shape Gen (Alt)** | `Step1X-3D` | Geometry + SDXL texture pipeline | `~15–24 GB` VRAM *(tight)* | Moderate | **Apache 2.0** | Medium–High | **Defer** (tight on 16 GB) |
| **Shape Gen (Alt)** | `TRELLIS / TRELLIS.2` | Strong assets; `spconv`/`kaolin` Linux/WSL2 friction; v2 targets `24 GB+` | `14–24+ GB` VRAM | **Poor** on native Win11 | **MIT** | Very High | **Reject for Native Win11** |
| **Geom Refinement** | `UltraShape 1.0` | Coarse-to-fine mesh detail enhancer | `8–12 GB` base · `16–32 GB` @ octree 512 | Moderate | Apache 2.0 / Check weight card | Medium–High | **Defer** to 4.5C / Phase 6 |
| **Multi-Part Gen** | `PartCrafter` | Single-view compositional parts; lower per-part fidelity than 4-view 2mv | `>=8 GB` VRAM | Moderate | Research / Hunyuan caveats | Medium–High | **Defer** |
| **Segmentation** | **Blender `bmesh` Cut / Geodesic** | Deterministic planes, boxes, Dijkstra, connected components | `0 VRAM` · `0 disk` | **Native Blender 5.2** | Stdlib / Built-in | Low | **ADOPT NOW (4.5A)** |
| **Segmentation** | `SAMPart3D` | Zero-shot multi-granularity 3D part segmentation | `~12 GB+` VRAM | Moderate (PyTorch3D/Pointcept friction) | **MIT** | Medium–High | **Optional (4.5C)** |
| **Segmentation** | `PartField` | Triplane part feature field | `8–16 GB` VRAM | Moderate | **Restricted Research** | Medium | **Reject** (license) |
| **Surface Recon** | **Blender 5.2 Masked Remesh / Bridge** | Local collar shrinkwrap, bridge, Taubin smooth | `0 VRAM` · `0 disk` | **Native Blender 5.2** | Built-in | Low | **ADOPT NOW (4.5B)** |
| **Surface Recon** | `Open3D` | Fast ICP registration & Screened Poisson reconstruction | CPU/RAM · small wheel | **Official Win `cp313` wheels** | **MIT** | Low | **Optional Add (4.5B/C)** |
| **Surface Recon** | `PyMeshLab` | Rich MeshLab filters & Poisson | CPU/RAM | Win `cp313` wheels | **GPLv3 (Strong Copyleft)** | Low | **Reject** (license taint) |
| **Auto UV** | **`xatlas` (Python)** | Ultra-fast C++11 chart parameterization for 50k–100k meshes | CPU · `<20 MB` | **Win `cp313` wheels / scikit-build** | **MIT** | Low | **ADOPT (5A)** |
| **Auto UV** | **Blender 5.2 Smart/Angle UV** | Zero-dep fallback UV unwrap & pack | `0 VRAM` · `0 disk` | **Native Blender 5.2** | Built-in | Low | **ADOPT (5A Fallback)** |
| **Auto UV** | `Ministry of Flat` | Pro-grade commercial auto-UV | CPU | External Win binary | **Proprietary** | High | **Reject for Core** (external only) |
| **Texture Gen** | **Direct Multi-View Ref Projection** | Exact user ref fidelity, zero hallucinations; blind to occluded sides | `0 VRAM` · `0 disk` | **Native OpenCV + Blender 5.2** | Built-in | Low–Medium | **ADOPT FIRST (5A)** |
| **Texture Gen** | **`MV-Adapter`** *(SDXL)* | `768×768` geometry-guided multi-view texture (albedo); no custom MSVC rasterizer | `~12–14 GB` VRAM (`<10 GB` SD2.1) | Good (PyTorch/Diffusers) | **Apache 2.0** | Medium | **Recommended 1st AI Tex Model (5A/5B)** |
| **Texture Gen** | `Hunyuan3D-Paint-2.1` | Full PBR (albedo/metal/rough/normal) | `~21 GB` native (needs MMGP offload) | Fragile Win MSVC CUDA rasterizer | Tencent Community *(EU/UK/KR)* | Very High | **Defer to 5B Optional** |
| **PBR Materials** | **Blender 5.2 Bake + Zone BSDF** | High-to-low Normal/AO/Curvature bake + zone metal/roughness | `0–2 GB` VRAM | **Native Blender 5.2** | Built-in | Low–Medium | **ADOPT (5A)** |
| **PBR Materials** | `StableMaterials` | Text/Image → tileable 2D PBR (5 maps, LCM fast) | `~8–12 GB` VRAM | Good (Diffusers) | Check HF weight card | Medium | **Candidate (5B)** |
| **PBR Materials** | `Material Anything` | End-to-end 3D UV PBR diffusion | `~16 GB+` VRAM | Moderate | Research / Academic | High | **Watchlist (5B)** |
| **PBR Materials** | `Chord` | SVBRDF generation/decomposition | `~8–16 GB` VRAM | Good (ComfyUI) | **Ubisoft ML (Research-Only)** | Medium | **Reject** (non-commercial) |
| **Parametric** | **Blender 5.2 Geometry Nodes** | Procedural walls, doors, windows, locks, bolts, foliage | `0 VRAM` · `0 disk` | **Native Blender 5.2** | Built-in | Low–Medium | **ADOPT (4.5C)** |

---

## 7. Early Texturing Feasibility & Geometry-vs-Texture Boundary (Phase 5A)

### 7.1 Independent Feasibility Verdict: **YES — With Mandatory Pre-Texture Mesh Prep**
Introducing **Phase 5A (Early Texturing & Material Preview)** immediately after Milestone 4.5B is strongly justified to deliver a visually compelling asset sooner rather than lingering exclusively on untextured clay.

However, **there is one non-negotiable technical prerequisite**:
> **Never UV-unwrap raw `770k`-vert / `1.54M`-tri Marching Cubes meshes directly.**  
> Running `Smart UV Project` or chart parameterization on `1.54M` uniform triangles hangs, produces hundreds of thousands of microscopic islands, ruins texel density, and breaks Godot exports.

**Mandatory Phase 5A Pre-Texture Pipeline**:
1. Keep the refined high-poly mesh (`1.54M+` tris) untouched as the immutable **Bake Master**.
2. Generate a clean **Working Proxy** (`40k–80k` tris via Blender curvature-preserving `DECIMATE` collapse + T0 manifold verification).
3. Unwrap the proxy cleanly with **`xatlas`** (primary, fast C++11 MIT) or **Blender 5.2 Smart UV + Pack** (zero-dep fallback).
4. **High-to-Low Bake** in Blender 5.2: **Tangent-Space Normal**, **Ambient Occlusion**, and **Curvature** at `2K`/`4K` (`2048`/`4096`) onto the proxy. Now the lightweight proxy retains nearly all high-poly sculpting crispness!

### 7.2 Geometry-Before-Texturing vs. Texture / Normal Map Boundary

| Must Fix in Geometry **BEFORE** Texturing | Better Handled by Textures / Normal / Roughness / Metallic / AO Maps |
| --- | --- |
| Overall silhouette, proportions, limb/tail curvature | Micro skin pores, subtle bumps, fine reptile scale breakup |
| Regional replacements (Scout Head, Drake Head, Chest Lock) | Wood grain, leather stitching, cloth weave |
| Open holes, non-manifold edges, degenerate triangles, floaters | Brushed metal scratches, subtle dents, edge wear |
| Prominent 3D landmarks (eye sockets, eyelids, nostrils, jaw, horns, cheek spikes, armor plate silhouettes, mechanical bevels) | Color gradients, mottling, painted emblems/sigils, dirt/grime, cavity darkening (AO) |

### 7.3 Per-Component Texturing, Cross-Component Consistency & Replacement Preservation
- **Mode 1 (Rigid Socket)**: Every component owns its own UV space and `TextureSetRecord`. Swapping the Treasure Chest lock preserves the Chest wood/iron textures `100%` untouched.
- **Mode 2 (Seam-Integrated)**: Preserve vertex-group material-zone masks (`head_skin`, `horns`, `eyes`, `armor`, `body_scales`). Apply global reference white-balance/exposure normalization across views and OpenCV seam-collar inpainting/feathering so the head and body match seamlessly in tone.
- **Blender 5.2 & Godot 4.x GLB Contract**: Pure Principled BSDF nodes using modern socket names (`Base Color`, `Metallic`, `Roughness`, `Normal`, `Emission Color`) + optional packed `ORM` (`R=AO`, `G=Roughness`, `B=Metallic`) for zero-friction Godot `StandardMaterial3D` import.

### 7.4 Earliest Realistic Path to a Visually Compelling Textured **Drake Creature**

1. **Milestone 4.5A**: Oriented tilted neck cut plane on disposable Drake copy + dedicated close-up Drake head references → generate high-res Drake Head candidates using installed `Hunyuan3D-2mv` (`380³`).
2. **Milestone 4.5B**: Fit + Mode 2 Collar-Band Seam Merge Drake Head onto Drake Body (shoulder armor locked untouched) + T0/T1 hygiene.
3. **Milestone 5A**:
   - Create `~70k`-tri working proxy + `xatlas`/Blender UV + `4K` Normal/AO/Curvature bake from `1.54M+` high-poly Drake master.
   - **Stage 1 (Zero extra model downloads!)**: Multi-view projection of the user's aligned Drake body refs + dedicated Drake Head refs + visibility/angle weighting + OpenCV seam inpaint + zone-assigned PBR roughness/metallic (matte scales, glossy wet eyes, satin keratin horns, metallic armor plates) + cavity AO tinting.
   - **Stage 2 *(Optional AI Fill, explicit approval)***: Load Apache-2.0 `MV-Adapter` (`12–14 GB` VRAM, standalone in `.venv-ai`) to synthesize consistent albedo for occluded undersides/crevices left uncovered by orthographic refs.
   - Preview live in Forge3D's upgraded OpenGL 3.3 Core PBR viewport + 1-click export to Blender 5.2 & Godot 4.x GLB.

---

## 8. Hardware Feasibility & 16 GB VRAM / 32 GB RAM Execution Strategy

All workloads run strictly **sequentially** inside `GpuResourceManager` with a `2,048 MiB` VRAM safety reserve (`14.5 GB` soft ceiling on RTX 4070 Ti SUPER 16 GB). Two heavy neural models are never co-resident.

| Stage | Slot | Est. Peak VRAM | Est. Peak System RAM | Notes / Bottleneck Guard |
| --- | --- | --- | --- | --- |
| Regional Shape Gen (`Hunyuan3D-2mv` `256³–380³`) | `generation` | `5.3–5.8 GiB` | `~10–14 GiB` | Verified in Phase 2; auto-unloaded before Blender bake/render |
| Extraction / Fit / Collar-Band Merge (`bmesh`) | `blender_render` | `1.0–2.5 GiB` | `~4–8 GiB` | `ManagedRenderWorker` RSS recycling (`1,800 MB` threshold) |
| Proxy Decimate + `xatlas` UV | CPU only | `<0.5 GiB` | `~3–6 GiB` | Runs off main Qt thread via `BackgroundTaskWorker` |
| Blender High-to-Low Bake (`4K` Normal/AO/Curv) | `blender_render` | `2.0–4.5 GiB` | `~6–10 GiB` | Cycles CPU/GPU bake; unloads prior AI worker first |
| Multi-View Ref Projection + OpenCV Inpaint | CPU / OpenCV | `<0.5 GiB` | `~2–4 GiB` | Zero downloads; seconds-scale deterministic execution |
| Optional `MV-Adapter` (SDXL `768×768`) | `texture` | `12.0–14.0 GiB` | `~12–18 GiB` | Auto-unloads `generation`/`vision` first; falls back to sequential offload if tight |
| Optional `Qwen3-VL-8B` Advisory QA | `vision` | `14.3 GiB` | `~23.8 GiB` (`74.6%`) | Strictly outside fast inner loops; verified in Phase 3E |

**Permanent 4-Tier Testing Workflow**: Every Phase 4.5 / 5A milestone keeps `Tier 1 (<30s unit/schema)`, `Tier 2 (1–5m targeted Blender ops/PoC)`, `Tier 3 (5–15m visual acceptance)`, and `Tier 4 (full regression + real-GPU desktop at milestone closure only)`.

---

## 9. Independent Critique & Proposed Revised Milestone Sequence

### 5 Specific Challenges to the Initial Proposed Roadmap

1. **Challenge 1 — Merge `4.5A` + `4.5B`**: Having an entire milestone dedicated solely to abstract schemas and region selection with zero new 3D generation produces no tangible user value. Merging **data model + region selection + regional generation** into one tight `4.5A` delivers visible high-res Drake Head and Chest Lock candidates on day one.
2. **Challenge 2 — Do NOT target `Hunyuan3D-Paint-2.1` for Early Texturing (`5A`)**: Its native `~21 GB` VRAM requirement exceeds 16 GB without aggressive MMGP CPU offloading, requires brittle Windows MSVC CUDA rasterizer builds on Python 3.13, and carries EU/UK/KR regional license clauses. Leading `5A` with **Ref Projection + High-to-Low Bake + Zone PBR** (zero downloads, zero C++ builds!) plus optional Apache-2.0 **`MV-Adapter`** (`12–14 GB`) reaches a textured Drake much faster and far more reliably.
3. **Challenge 3 — Mandatory Proxy + High-to-Low Bake Before UVs**: Attempting direct UV unwrapping on raw `1.54M`-tri Marching Cubes meshes will stall or crash usability. Budget explicit engineering for `mesh_prep.py` + `baking.py` inside `5A`.
4. **Challenge 4 — Separate Mode 1 (Rigid Sockets) from Mode 2 (Collar-Band Merge)**: Treating chest locks, doors, and armor the same as organic neck merges invites destructive complexity. Most universal modular assets need zero welding.
5. **Challenge 5 — Defer Modular Libraries & Variant Browsers (`4.5D` → `4.5C`) Until After `5A`**: Real Scout/Drake swaps and textured Treasure Chest locks will reveal the *actual* socket, material, and provenance requirements before investing in reusable cross-project library browsers or `SAMPart3D`.

### Roadmap Comparison Table

| User's Suggested Order | **Recommended Streamlined Order** | Rationale |
| --- | --- | --- |
| `4.5A` — Component Arch & Region Selection | **`4.5A` — Universal Component Arch, Region Selection & Regional Generation** *(Merged)* | Avoids a dry infrastructure-only milestone; immediately generates high-res Drake Head & Chest Lock candidates using installed `Hunyuan3D-2mv`. |
| `4.5B` — Regional Gen & Extraction | *(Folded into `4.5A` above)* | Same Blender cut + `regional.py` + `Hunyuan3D-2mv` pipeline. |
| `4.5C` — Fitting, Replacement & Seam Integration | **`4.5B` — Component Fitting, Socket Assembly & Seam Integration** | Delivers Mode 1 (`Treasure Chest` Lock/Lid) + Mode 2 (`Scout Head → Scout Human`, `Drake Head → Drake Body`) + Godot modular GLB hierarchy. |
| `5A` — Early AI Texturing & Material Preview | **`5A` — Early Texturing, High-to-Low Baking & Material Preview** | Proxy + `xatlas`/Blender UV + `4K` Normal/AO/Curvature bake + Multi-View Ref Projection + PBR Viewport + optional `MV-Adapter` fill → **Earliest textured Drake!** |
| `4.5D` — Advanced Reconstruction & Modular Libraries | **`4.5C` — Modular Libraries, Variants, Geometry Nodes & Assisted Segmentation** | Informed by real `4.5B` + `5A` contracts; adds shared `H:\Forge3D\ComponentLibrary\`, procedural Blender Geometry Nodes parts, optional `SAMPart3D` / `Open3D`. |
| `5B` — Complete PBR Texturing Pipeline | **`5B` — Complete Local PBR Texturing Pipeline** | Full AI PBR synthesis/decomposition (`StableMaterials` / optional `Hunyuan3D-Paint-2.1`), cross-component palette harmonization, 4K material library. |
| `6` — Specialized Character & Creature Systems | **`6` — Specialized Character & Creature Systems** *(Preserved)* | Anatomical base meshes, separate eyes/teeth/hair/clothing layers, creature rigs. |
| `7` — Game-Ready Optimization, Rigging & Export | **`7` — Retopology, Rigging, Deformation Testing & LODs** *(Preserved)* | Uses `rig_bone_hint` sockets established in `4.5A`/`4.5B`. |
| *(Existing Phase 8 & 9 preserved)* | **`8` — Overnight Autonomous Processing** · **`9` — Godot 4.x Validation & Packaging** | Unchanged long-term roadmap targets. |

---

## 10. Per-Milestone Acceptance Criteria

- **Milestone 4.5A** *(Component Arch, Selection & Regional Generation)*:
  - Tier 1: Schema validation (zero character-hardcoded fields), SQLite WAL migration, SHA-256 provenance, `AssetCategory` backward compatibility (`<30s`).
  - Tier 2: Non-destructive extraction of Scout Human head (`88–90% Z`), Drake forward-leaning head (tilted plane `80–85% Z`), and Treasure Chest front lock (`-Y` pad) on isolated disposable copies.
  - Tier 3: Standalone `Hunyuan3D-2mv` generation of Drake Head (dedicated refs) and Chest Lock variant with T0/T1 hygiene; HTML visual proof comparing original head band vs standalone generated head; all source project SHA-256 hashes intact; `0` GL errors.
- **Milestone 4.5B** *(Fitting, Socket Assembly & Seam Integration)*:
  - Mode 1 **Treasure Chest** Lock swap & hinged Lid split exported as multi-node Godot-ready GLB with `Socket_front_lock` / `Socket_lid_hinge` empties and zero seam edits.
  - Mode 2 **Scout Head → Scout Human** (`~59×` density bridge, `21` floaters cleaned, shoulders/face locked `<= 1e-4` displacement) and **Drake Head → Drake Body** (pauldrons/torso locked, watertight collar-band merge, zero global voxel remesh).
  - Automatic `RepairTransaction` rollback verified on induced collision / protected-region breach; `Forge3D_Assembly` live Blender sync verified without modifying `Forge3D_Generated` or user objects; HTML visual proof with frozen multi-view & close-up wireframe seam panels.
- **Milestone 5A** *(Early Texturing, Baking & Material Preview)*:
  - Proxy decimation (`1.54M → 40k–80k`) + `xatlas`/Blender UV unwrap completes cleanly off the Qt main thread with zero UI stalls `>= 250 ms`.
  - Blender 5.2 High-to-Low `2K/4K` Normal/AO/Curvature bake preserves high-poly visual relief on the proxy.
  - Reference Multi-View Projection + OpenCV seam inpaint + zone PBR materials produce a visually compelling **textured Drake Creature** AND **textured Treasure Chest** (verifying swapping Chest Lock keeps Chest wood/iron textures intact).
  - OpenGL 3.3 Core viewport renders textured PBR live (`0` GL errors); Godot-ready GLB re-imports cleanly in Blender 5.2 with intact Principled BSDF textures.
  - Optional `MV-Adapter` fill runs strictly behind explicit Model Manager confirmation and `GpuResourceManager` sequential residency.
- **Milestone 4.5C** *(Libraries, Variants, Geometry Nodes & Optional Assisted Segmentation)*:
  - Reusable `H:\Forge3D\ComponentLibrary\` with `compatibility_tags` search, thumbnails, variant swapping, and provenance tracking.
  - At least 2 procedural Blender Geometry Nodes assets (e.g., modular wall/window frame and chest lock/strap hardware) proving non-AI parametric extensibility.
  - Optional `SAMPart3D` / `Open3D` isolated behind explicit approval & permissive license checks.
- **Milestone 5B** *(Complete Local PBR Pipeline)*:
  - Automated multi-component palette harmonization, seam healing, full albedo/roughness/metallic/normal/AO/ORM generation, and reusable 4K PBR material library.

---

## 11. Technical Risks & Mitigations

| # | Risk | Severity | Engineering Mitigation |
| --- | --- | --- | --- |
| 1 | **`~59×` density mismatch at organic seams** (Scout Human `4.8k` vs Scout Head `287k`) | High | Never use naive 1:1 edge-loop bridge; perform **collar-band density matching** (`local_collar_subdivide_decimate` or masked collar remesh). |
| 2 | **Tilted organic necks / armor proximity** (Drake `ctr_y=-0.518` forward lean above pauldrons) | High | Require interactive **oriented 3D cut planes** (not axis-aligned Z slices) + geodesic `Forge3D_Lock_*` armor protection. |
| 3 | **UV unwrapping raw `1.54M`-tri meshes freezes app** | Critical | Mandatory Phase 5A **Working Proxy (`40k–80k`) + High-to-Low Normal/AO Bake** before unwrapping; run strictly async off Qt main thread. |
| 4 | **Global voxel remesh destroys high-res facial detail** | Critical | Hard-ban global remesh in Mode 2; mask remesh/Shrinkwrap/Taubin strictly to a `2–5%` collar band with locked face & torso vertex groups. |
| 5 | **Fragile Windows MSVC CUDA rasterizer builds** (`Hunyuan3D-Paint-2.1`, `TRELLIS`) | High | Lead 5A with native OpenCV/Blender ref projection + baking; prioritize pure-PyTorch `MV-Adapter` over custom-compiled CUDA extensions. |
| 6 | **License contamination** (`PyMeshLab` GPLv3, `Chord` research-only, `PartField` restricted, Tencent EU/UK/KR clauses) | High | Reject GPLv3 & research-only packages for core; prefer MIT/Apache (`xatlas`, `open3d`, `MV-Adapter`, `Hi3DGen`); document existing `Hunyuan3D-2mv` regional exclusions clearly. |
| 7 | **Texture tone / lighting seams across components** | Medium | Reference white-balance normalization, angle-weighted projection blending, OpenCV collar inpainting, and zone-based roughness/metallic consistency. |
| 8 | **Rigid socket clipping or floating gaps** | Medium | BVH/AABB collision clearance checks + interactive viewport socket gizmo override + optional host mount flatten/recess. |
| 9 | **Godot axis, scale & material drift** | Medium | Centralized Blender Z-up ↔ glTF Y-up transform helper, applied `(1,1,1)` scale, strict GLTF 2.0 Principled BSDF sockets, and packed `ORM` option. |
| 10 | **Checkpoint & high-poly cache disk bloat** | Medium | Content-addressed shared bake sources, bounded per-component checkpoint retention (preserving at least one recoverable checkpoint), and disk budget reporting. |

---

## 12. Decisions Requiring User Approval

Please confirm the following 6 decisions before Milestone 4.5A implementation begins:

| # | Decision | Recommended Option | Alternative |
| --- | --- | --- | --- |
| **1** | **Milestone Sequence** | Approve streamlined **`4.5A [merged] → 4.5B → 5A → 4.5C → 5B → 6–9`** so 4.5A immediately produces real high-res regional generations. | Keep original separate 4.5A (schemas/UI only) and 4.5B (generation). |
| **2** | **Shape Model Downloads for 4.5A/4.5B** | **Zero new downloads** — reuse verified local `Hunyuan3D-2mv` (`4.59 GiB`, `5.3–5.8 GiB` VRAM). | Evaluate optional MIT `Hi3DGen` or `Direct3D-S2` later in Model Manager. |
| **3** | **Phase 5A Early Texturing Strategy** | **Proxy + High-to-Low Bake + Multi-View Ref Projection first** (zero downloads), followed by optional Apache-2.0 **`MV-Adapter`** (`12–14 GB`) as first local AI texture model. | Attempt heavy `Hunyuan3D-Paint-2.1` (`~21 GB` + MMGP offload + custom Win CUDA build) immediately. |
| **4** | **Lightweight MIT Dependencies (Deferred Until Needed)** | Approve **`xatlas`** (MIT, `cp313`) when 5A begins, and optional **`open3d`** (MIT, `cp313`) in 4.5B only if native Blender `bmesh` ICP/seam ops fall short. Strictly reject GPLv3 `PyMeshLab` & research-only `Chord`. | Native Blender 5.2 Smart UV / `bmesh` only (zero new pip wheels). |
| **5** | **Initial Real-World PoC Targets (Disposable Copies Only)** | Confirm **Scout Head → Scout Human** (Mode 2), **Drake Dedicated High-Res Head → Drake Body** (Mode 2 + 5A textured hero), and **Treasure Chest Front Lock / Lid** (Mode 1). | Substitute or defer any of the three. |
| **6** | **Licensing Posture** | Prefer **MIT / Apache 2.0** for all new models/libraries; retain installed `Hunyuan3D-2mv` with its EU/UK/KR regional clauses documented. | Require strictly MIT/Apache-only across every layer including shape generation. |

> **Next Action**: Reply with your approvals or adjustments to Decisions 1–6. **No production code, model downloads, dependency installs, or asset edits will begin until approved.**
