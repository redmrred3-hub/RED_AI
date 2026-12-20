"""Run local diagnostics without importing Blender into system Python."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def find_blender(explicit=None):
    override = explicit or os.environ.get("RED_AI_BLENDER")
    if override:
        path = Path(override).expanduser()
        return path.resolve() if path.is_file() else None
    executable = shutil.which("blender")
    if executable:
        return Path(executable)
    for root in (os.environ.get("ProgramFiles"), r"D:\Program Files"):
        if root:
            path = Path(root) / "Blender Foundation" / "Blender 5.1" / "blender.exe"
            if path.is_file():
                return path
    return None


def inspect_blender(executable, scene=None, *, audit=False):
    script = Path(__file__).with_name("scene_probe.py" if scene else "blender_probe.py")
    command = [str(executable), "--background"]
    if scene:
        command.append("--factory-startup")
    command.append("--disable-autoexec")
    if scene:
        command.append(str(scene))
    probe_args = [str(scene)] if scene else []
    if audit:
        probe_args.append("--audit")
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "report.json"
        result = subprocess.run(
            [*command, "--python-exit-code", "1", "--python", str(script.resolve()),
             "--", *probe_args, str(destination)],
            capture_output=True, timeout=90,
        )
        if result.returncode or not destination.is_file():
            raise RuntimeError(f"Blender produced no usable report (exit {result.returncode}).")
        return json.loads(destination.read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m redai", description="Inspect Blender and saved scenes.")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check Blender availability and add-ons")
    doctor.add_argument("--inspect", action="store_true", help="Start Blender in background mode")
    scene = commands.add_parser("scene", help="Read a saved Blender scene and print JSON")
    scene.add_argument("file", type=Path, help="Path to a trusted .blend file")
    scene.add_argument("--audit", action="store_true", help="Check topology and active UV coordinates")
    for command in (doctor, scene):
        command.add_argument("--blender", help="Path to the Blender executable")
    args = parser.parse_args(argv)
    source = args.file.expanduser().resolve() if args.command == "scene" else None
    blender = find_blender(args.blender)
    report = {"python": platform.python_version(), "system": platform.system(),
              "blender": str(blender) if blender else None}
    if source and (source.suffix.lower() != ".blend" or not source.is_file()):
        report["error"] = "Provide an existing .blend file."
    elif not blender:
        report["error"] = "Blender not found. Use --blender with the full executable path."
    elif source is not None or args.inspect:
        try:
            if source:
                report["scene"] = inspect_blender(blender, source, audit=args.audit)
            else:
                report["inspection"] = inspect_blender(blender)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            report["error"] = str(exc)
    print(json.dumps(report, indent=2))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
