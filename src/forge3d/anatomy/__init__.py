"""Universal, asset-category-agnostic functional facial anatomy & safe repair package.

Separates reusable anatomical infrastructure (local coordinate frames, landmark provenance,
conservative boundary repair, orbital cavities, movable eyes/eyelids, curved jaw/mouth
separation, optional inferred internal anatomy, armature/animations, and cache invalidation)
from category-specific strategies (human vs creature vs safe non-biological bypass).
"""

from forge3d.anatomy.eye_textures import (
    erase_painted_eyes_from_albedo,
    generate_species_eye_textures,
)
from forge3d.anatomy.landmarks import (
    detect_facial_landmarks_auto,
    extract_local_head_frame,
    select_anatomy_strategy,
)
from forge3d.anatomy.schemas import (
    AnatomicalStrategyKind,
    AnatomyValueSource,
    BoundaryLoopAudit,
    BoundaryLoopClassification,
    EyeAnatomySpec,
    FacialAnatomyBuildResult,
    FacialAnatomyPlan,
    FacialLandmarkPoint,
    InternalAnatomySpec,
    JawMouthAnatomySpec,
    LocalHeadFrame,
    MeshRepairReport,
    ProtectedRegionBox,
)

__all__ = [
    "AnatomicalStrategyKind",
    "AnatomyValueSource",
    "BoundaryLoopAudit",
    "BoundaryLoopClassification",
    "EyeAnatomySpec",
    "FacialAnatomyBuildResult",
    "FacialAnatomyPlan",
    "FacialLandmarkPoint",
    "InternalAnatomySpec",
    "JawMouthAnatomySpec",
    "LocalHeadFrame",
    "MeshRepairReport",
    "ProtectedRegionBox",
    "detect_facial_landmarks_auto",
    "erase_painted_eyes_from_albedo",
    "extract_local_head_frame",
    "generate_species_eye_textures",
    "select_anatomy_strategy",
]
