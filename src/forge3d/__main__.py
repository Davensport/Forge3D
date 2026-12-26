"""CLI entrypoint for `python -m forge3d`."""

from __future__ import annotations

import argparse
import sys

from forge3d import __app_name__, __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="forge3d",
        description=f"{__app_name__} v{__version__} — Local AI-assisted 3D asset creation studio",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print detected hardware, GPU, Python, Git, and Blender diagnostics and exit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{__app_name__} {__version__}",
    )
    args = parser.parse_args(argv)

    if args.diagnostics:
        from forge3d.hardware.detector import detect_environment

        report = detect_environment()
        print(report.to_pretty_text())
        return 0

    from forge3d.app import run_gui

    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
