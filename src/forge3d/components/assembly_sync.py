"""Live Blender Forge3D_Assembly synchronization with manual-edit conflict protection.

Preserves Forge3D_Generated, Forge3D_Refined, and unrelated user objects untouched.
Reuses the exact fingerprint & conflict-blocking contract of RefinedBlenderSyncManager.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.protocol import BlenderIPCError
from forge3d.core.models import utc_now_iso
from forge3d.refinement.blender_sync import KNOWN_SYNC_LIMITATIONS, SyncStatusSnapshot
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


class AssemblyBlenderSyncManager:
    """Tracks Forge3D_Assembly collection fingerprint to block silent overwrites."""

    def __init__(self, collection_name: str = "Forge3D_Assembly") -> None:
        self.collection_name = collection_name
        self.last_synced_fingerprint: str = ""
        self.last_synced_sha256: str = ""
        self.last_sync_at: str = ""

    def check_status(self, bridge: BlenderBridge | None) -> SyncStatusSnapshot:
        if bridge is None or not bridge.is_connected:
            return SyncStatusSnapshot(
                state="disconnected",
                collection_name=self.collection_name,
                blender_connected=False,
                last_synced_fingerprint=self.last_synced_fingerprint,
                last_sync_at=self.last_sync_at,
                message="Blender is disconnected. Local assembly state remains safe.",
            )
        try:
            fp_info = bridge.execute_tool("get_collection_fingerprint", {"collection_name": self.collection_name})
        except (BlenderIPCError, OSError, RuntimeError) as exc:
            return SyncStatusSnapshot(
                state="disconnected",
                collection_name=self.collection_name,
                blender_connected=False,
                message=f"Lost connection to Blender ({exc}). Local assembly remains safe.",
            )

        cur_fp = str(fp_info.get("fingerprint") or "")
        exists = bool(fp_info.get("exists", False))
        v_cnt = int(fp_info.get("vertex_count", 0))
        f_cnt = int(fp_info.get("face_count", 0))
        obj_cnt = int(fp_info.get("object_count", 0))

        if not self.last_synced_fingerprint:
            state = "out_of_sync" if (exists and obj_cnt > 0) else "not_synced"
            msg = f"Ready to sync into {self.collection_name}."
        elif not exists or cur_fp != self.last_synced_fingerprint:
            state = "manual_edits_detected"
            msg = f"Manual changes detected in {self.collection_name} ({v_cnt:,}v). Resolve before overwriting."
        else:
            state = "in_sync"
            msg = f"In sync with {self.collection_name} ({obj_cnt} objects, {v_cnt:,}v)."

        return SyncStatusSnapshot(
            state=state,
            collection_name=self.collection_name,
            blender_connected=True,
            blender_pid=bridge.owned_pid,
            last_synced_fingerprint=self.last_synced_fingerprint,
            current_blender_fingerprint=cur_fp,
            last_synced_sha256=self.last_synced_sha256,
            last_sync_at=self.last_sync_at,
            blender_object_count=obj_cnt,
            blender_vertex_count=v_cnt,
            blender_face_count=f_cnt,
            message=msg,
        )

    def push_assembled_glb(
        self,
        bridge: BlenderBridge,
        glb_path: str | Path,
        *,
        force_overwrite_manual: bool = False,
    ) -> dict[str, Any]:
        src = Path(glb_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Assembly GLB not found: {src}")
        if not bridge.is_connected:
            raise BlenderIPCError("Blender bridge is not connected.")

        if self.last_synced_fingerprint and not force_overwrite_manual:
            fp_info = bridge.execute_tool("get_collection_fingerprint", {"collection_name": self.collection_name})
            cur_fp = str(fp_info.get("fingerprint") or "")
            if cur_fp and cur_fp != self.last_synced_fingerprint:
                return {
                    "synced": False,
                    "conflict": True,
                    "reason": "manual_edits_detected",
                    "expected_fingerprint": self.last_synced_fingerprint,
                    "blender_fingerprint": cur_fp,
                    "blender_vertex_count": int(fp_info.get("vertex_count", 0)),
                    "blender_face_count": int(fp_info.get("face_count", 0)),
                }

        res = bridge.execute_tool(
            "sync_refined_collection",
            {
                "path": str(src),
                "collection_name": self.collection_name,
                "assign_clay_material": False,
                "preserve_transforms": True,
                "hide_generated": False,
            },
            timeout=90.0,
        )
        fp_data = res.get("fingerprint") or {}
        self.last_synced_fingerprint = str(fp_data.get("fingerprint") or "")
        self.last_synced_sha256 = compute_file_sha256(src)
        self.last_sync_at = utc_now_iso()
        return {
            "synced": True,
            "conflict": False,
            "collection": self.collection_name,
            "fingerprint": self.last_synced_fingerprint,
            "sha256": self.last_synced_sha256,
            "limitations": list(KNOWN_SYNC_LIMITATIONS),
        }

    def pull_manual_edits(self, bridge: BlenderBridge, output_glb_path: str | Path) -> dict[str, Any]:
        out = Path(output_glb_path).resolve()
        res = bridge.execute_tool(
            "export_assembly_glb",
            {"path": str(out), "collection_name": self.collection_name, "export_normals": False},
        )
        fp_info = bridge.execute_tool("get_collection_fingerprint", {"collection_name": self.collection_name})
        self.last_synced_fingerprint = str(fp_info.get("fingerprint") or "")
        self.last_synced_sha256 = compute_file_sha256(out)
        self.last_sync_at = utc_now_iso()
        return {"pulled": True, "path": str(out), "size_bytes": res.get("size_bytes", 0), "fingerprint": self.last_synced_fingerprint}
