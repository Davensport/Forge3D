"""One-time archival script: back up/restore settings & promote the 3 Phase 4.5 masters to H:\\Forge3D\\Projects.

Strictly copy-only — NEVER modifies, moves, or deletes any existing user project or temporary source.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forge3d.config.settings import AppSettings, get_app_data_dir, get_settings_path
from forge3d.core.models import AssetCategory
from forge3d.project.archival import promote_project_to_permanent

PREV_BRAIN = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\a92b6613-16af-41a2-93af-b0af2747faec")
PROJECTS_ROOT = Path(r"H:\Forge3D\Projects")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")


def main() -> int:
    # 1. Back up current settings.json before restoring default_projects_dir
    cfg_dir = get_app_data_dir()
    settings_path = get_settings_path()
    backup_path = cfg_dir / "settings.pre_5a1.json.bak"
    if settings_path.exists() and not backup_path.exists():
        shutil.copy2(settings_path, backup_path)
        print(f"Backed up settings -> {backup_path}")
    else:
        print(f"Settings backup ready: {backup_path} (exists={backup_path.exists()})")

    # 2. Permanently archive all 3 masters (copy-only, zero overwrites)
    specs = [
        {
            "name": "Drake_C2_Master",
            "category": AssetCategory.CREATURE,
            "desc": "Permanent Phase 4.5B.2 assembled Drake Creature C2 high-resolution master (2,374,432 tris) with body & dedicated head references.",
            "src": PREV_BRAIN / r"milestone45b2_proof\scratch_projects\Drake_C2_45B2\Drake_C2_45B2",
            "global_refs": {
                "front": Path(r"H:\Forge3D\Projects\Drake Creature Test\references\originals\3b7596ef_Drake_Front.png"),
                "back": Path(r"H:\Forge3D\Projects\Drake Creature Test\references\originals\9818940a_Drake_Back.png"),
                "left": Path(r"H:\Forge3D\Projects\Drake Creature Test\references\originals\7925d5a9_Drake_Left.png"),
                "right": Path(r"H:\Forge3D\Projects\Drake Creature Test\references\originals\874ab363_Drake_Right.png"),
            },
            "comp_refs": {
                "comp_d7339e554c7d": {
                    "front": Path(r"H:\Forge3D\References\Drake Head\Drake_Front.png"),
                    "back": Path(r"H:\Forge3D\References\Drake Head\Drake_Back.png"),
                    "left": Path(r"H:\Forge3D\References\Drake Head\Drake_Left.png"),
                    "right": Path(r"H:\Forge3D\References\Drake Head\Drake_Right.png"),
                }
            },
            "extra_assembly_files": [],
            "master_override": None,
        },
        {
            "name": "Scout_Human_Master",
            "category": AssetCategory.CHARACTER,
            "desc": "Permanent Phase 4.5B.2 assembled Scout Human + Scout Head high-resolution master (668,818 tris) with body & dedicated head references.",
            "src": PREV_BRAIN / r"milestone45b2_proof\scratch_projects\Scout_Human_45B2\Scout_Human_45B2",
            "global_refs": {
                "front": Path(r"H:\Forge3D\Projects\Scout Human Test\references\originals\cdd54bf2_Scout_Front.png"),
                "back": Path(r"H:\Forge3D\Projects\Scout Human Test\references\originals\68fc787e_Scout_Back.png"),
                "left": Path(r"H:\Forge3D\Projects\Scout Human Test\references\originals\0e363155_Scout_Left.png"),
                "right": Path(r"H:\Forge3D\Projects\Scout Human Test\references\originals\4b5d5e37_Scout_Right.png"),
            },
            "comp_refs": {
                "comp_b63a0f07638f": {
                    "front": Path(r"H:\Forge3D\Projects\Scout Head Test\references\originals\069c468c_ScoutHead_Front.png"),
                    "back": Path(r"H:\Forge3D\Projects\Scout Head Test\references\originals\a4b4b137_ScoutHead_Back.png"),
                    "left": Path(r"H:\Forge3D\Projects\Scout Head Test\references\originals\deb84fe5_ScoutHead_Left.png"),
                    "right": Path(r"H:\Forge3D\Projects\Scout Head Test\references\originals\8cb33b34_ScoutHead_Right.png"),
                }
            },
            "extra_assembly_files": [],
            "master_override": None,
        },
        {
            "name": "Treasure_Chest_Modular_Master",
            "category": AssetCategory.PROP,
            "desc": "Permanent Phase 4.5B modular Treasure Chest master (lower box, articulated lid, interchangeable locks & sockets).",
            "src": PREV_BRAIN / r"milestone45b_proof\scratch_projects\Treasure_Chest_45B\Treasure_Chest_45B",
            "global_refs": {
                "front": Path(r"H:\Forge3D\Projects\Treasure Chest Test\references\originals\4779ce63_Chest_Front.png"),
                "back": Path(r"H:\Forge3D\Projects\Treasure Chest Test\references\originals\440ca5fa_Chest_Back.png"),
                "left": Path(r"H:\Forge3D\Projects\Treasure Chest Test\references\originals\beda7b9d_Chest_Left.png"),
                "right": Path(r"H:\Forge3D\Projects\Treasure Chest Test\references\originals\f64fdc0c_Chest_Right.png"),
            },
            "comp_refs": {},
            "extra_assembly_files": [
                PREV_BRAIN / r"milestone45b_proof\work_meshes\chest\treasure_chest_modular.glb",
                PREV_BRAIN / r"milestone45b_proof\work_meshes\chest\chest_swap1_orig.glb",
                PREV_BRAIN / r"milestone45b_proof\work_meshes\chest\chest_lid_70deg.glb",
            ],
            "master_override": r"assemblies\treasure_chest_modular.glb",
        },
    ]

    reports = []
    for sp in specs:
        target_dir = PROJECTS_ROOT / sp["name"]
        if target_dir.exists() and (target_dir / "SHA256_MANIFEST.json").exists():
            print(f"[SKIP] Already archived: {target_dir}")
            continue
        rep = promote_project_to_permanent(
            source_project_dir=sp["src"],
            dest_parent_dir=PROJECTS_ROOT,
            project_name=sp["name"],
            asset_category=sp["category"],
            description=sp["desc"],
            extra_global_refs=sp["global_refs"],
            extra_component_refs=sp["comp_refs"],
            extra_assembly_files=sp["extra_assembly_files"],
            master_rel_override=sp["master_override"],
            overwrite=False,
        )
        reports.append(rep.model_dump(mode="json"))
        print(
            f"[OK] {rep.project_name} -> {rep.dest_project_dir}\n"
            f"     master={rep.master_rel_path} sha16={rep.master_sha256[:16]}...\n"
            f"     files={rep.file_count} relocated={len(rep.external_files_relocated)} "
            f"grefs={len(rep.global_refs_copied)} crefs={len(rep.component_refs_copied)}\n"
            f"     unresolved={rep.unresolved_external_refs} temp_markers={rep.lingering_temp_markers}\n"
            f"     reopen={rep.reopen_verified} all_resolved={rep.all_assets_resolved}"
        )

    # 3. Restore AppSettings default_projects_dir & configure discovered Godot 4.7.2
    settings = AppSettings.load(settings_path)
    settings.default_projects_dir = r"H:\Forge3D\Projects"
    settings.default_export_dir = r"H:\Blender Assets"
    if GODOT_EXE.exists():
        settings.godot_executable = str(GODOT_EXE)
    for name in ("Treasure_Chest_Modular_Master", "Scout_Human_Master", "Drake_C2_Master"):
        pdir = PROJECTS_ROOT / name
        if pdir.exists():
            settings.add_recent_project(str(pdir))
    saved = settings.save(settings_path)
    print(f"Restored settings -> {saved}")
    print(
        f"  default_projects_dir={settings.default_projects_dir}\n"
        f"  godot_executable={settings.godot_executable}"
    )

    out_summary = Path(__file__).resolve().parents[1] / "scripts" / "_last_archival_report.json"
    if reports:
        out_summary.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
