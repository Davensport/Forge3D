"""Unified CLI entry point for Forge3D asset evaluation (R1+).

Example:
  .\\.venv\\Scripts\\python.exe scripts\\forge3d_eval.py --assets drake,scout,chest --tag r1_v01
"""

from __future__ import annotations

import argparse
import os
import tempfile

# Strict settings isolation: automated evaluation never mutates %APPDATA%\Forge3D\settings.json
os.environ["FORGE3D_CONFIG_DIR"] = tempfile.mkdtemp(prefix="forge3d_eval_cfg_")

from forge3d.evaluation.harness import EvalConfig, run_evaluation


def main() -> int:
    ap = argparse.ArgumentParser(description="Forge3D Unified Asset Evaluation Harness")
    ap.add_argument("--mode", default="r1", choices=["r1", "r2_drake", "r2b_drake", "r3a_geometry", "r3b_anatomy"], help="Evaluation mode")
    ap.add_argument("--assets", default="drake,scout,chest", help="Comma-separated assets: drake,scout,chest")
    ap.add_argument("--tag", default="r1_v01", help="Versioned derived output tag")
    ap.add_argument("--baseline", default="phase5a2_1_v01", help="Baseline milestone folder for comparisons")
    ap.add_argument("--stages", default="all", help="Comma-separated: all|ablation,texture,render,godot,sheets,showcase")
    ap.add_argument("--engines", default="blender,godot", help="Comma-separated: blender,godot")
    ap.add_argument("--no-cache", action="store_true", help="Disable stage-level cache reuse")
    ap.add_argument("--enable-dis-flow", action="store_true", help="Enable DIS optical flow for main projection outputs")
    ap.add_argument("--blind-seed", type=int, default=20261227, help="Seed for randomized blind A-E candidate mapping")
    args = ap.parse_args()

    if args.mode == "r2_drake":
        from forge3d.evaluation.r2_drake_eval import run_r2_drake_evaluation
        summary = run_r2_drake_evaluation(tag=args.tag, blind_seed=args.blind_seed)
        return 0 if summary.get("immutable_hashes_intact", False) else 2
    if args.mode == "r2b_drake":
        from forge3d.evaluation.r2b_fusion_eval import run_r2b_drake_evaluation
        summary = run_r2b_drake_evaluation(tag=args.tag)
        return 0 if summary.get("immutable_hashes_intact", False) else 2
    if args.mode == "r3a_geometry":
        from forge3d.evaluation.r3a_geometry_eval import run_r3a_geometry_evaluation
        summary = run_r3a_geometry_evaluation(tag=args.tag)
        return 0 if summary.get("immutable_hashes_intact", False) else 2
    if args.mode == "r3b_anatomy":
        import run_r3b_facial_anatomy
        return run_r3b_facial_anatomy.main_cli([])

    assets = [a.strip().lower() for a in args.assets.split(",") if a.strip()]
    stages = {"ablation", "texture", "render", "godot", "sheets", "showcase"} if args.stages.strip().lower() == "all" else {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    engines = {e.strip().lower() for e in args.engines.split(",") if e.strip()}

    cfg = EvalConfig(
        assets=assets,
        tag=args.tag,
        baseline=args.baseline,
        stages=stages,
        engines=engines,
        use_cache=not args.no_cache,
        enable_dis_flow=bool(args.enable_dis_flow),
    )
    summary = run_evaluation(cfg)
    return 0 if summary.get("immutable_hashes_intact", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
