"""Inspect Blender and prepare repaired copies without system Python bindings."""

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
    settings = Path(__file__).resolve().parent.parent / ".redai-local.json"
    if settings.is_file():
        local = Path(json.loads(settings.read_text(encoding="utf8")).get("blender", ""))
        if local.is_absolute() and local.is_file():
            return local
    for root in (os.environ.get("ProgramFiles"), r"D:\Program Files"):
        if root:
            path = Path(root) / "Blender Foundation" / "Blender 5.1" / "blender.exe"
            if path.is_file():
                return path
    return None


def inspect_blender(executable, scene=None, *, audit=False, repair_flags=()):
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
    probe_args.extend(repair_flags)
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "report.json"
        result = subprocess.run(
            [*command, "--python-exit-code", "1", "--python", str(script.resolve()),
             "--", *probe_args, str(destination)],
            env={**os.environ, "BLENDER_USER_RESOURCES": directory} if scene else None,
            capture_output=True, timeout=240 if repair_flags else 90,
        )
        if result.returncode or not destination.is_file():
            raise RuntimeError(f"Blender produced no usable report (exit {result.returncode}).")
        report = json.loads(destination.read_text(encoding="utf-8"))
        if report.get("error"):
            raise RuntimeError(report["error"])
        return report


def repair_copy(blender, source, args):
    flags = ["--repair"]
    if args.remove_wires:
        flags.append("--remove-wires")
    if args.remove_zero_area:
        flags.append("--remove-zero-area")
    if not args.output:
        return inspect_blender(blender, source, repair_flags=flags)
    output = args.output.expanduser().absolute()
    if output.suffix.lower() != ".blend" or not output.parent.samefile(source.parent):
        raise ValueError("Choose a new .blend file beside the original to preserve relative paths.")
    if os.path.lexists(output):
        raise ValueError("Output already exists. Choose a new filename.")
    # Stage on the same volume. Publish only after Blender succeeds, without replacing a file.
    with TemporaryDirectory(dir=source.parent) as staging:
        copy = Path(staging) / "repaired.blend"
        report = inspect_blender(blender, source, repair_flags=[*flags, "--save-copy", str(copy)])
        if report["changed"]:
            if not copy.is_file() or not copy.stat().st_size:
                raise RuntimeError("Blender did not save the repaired copy.")
            # Windows rename refuses existing targets, whereas POSIX rename replaces them.
            if os.name == "nt":
                os.rename(copy, output)
            else:
                os.link(copy, output)
            report["output"] = str(output)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m redai", description="Inspect and repair Blender scenes.")
    commands = parser.add_subparsers(dest="command", required=True)
    from .engine import add_commands, execute
    add_commands(commands)
    doctor = commands.add_parser("doctor", help="Check Blender availability and add-ons")
    doctor.add_argument("--inspect", action="store_true", help="Start Blender in background mode")
    scene = commands.add_parser("scene", help="Read a saved Blender scene and print JSON")
    scene.add_argument("file", type=Path, help="Path to a trusted .blend file")
    scene.add_argument("--audit", action="store_true", help="Check topology and active UV coordinates")
    repair = commands.add_parser("repair", help="Preview cleanup or write a new .blend copy")
    repair.add_argument("file", type=Path, help="Path to a trusted .blend file")
    repair.add_argument("--output", type=Path, help="New file beside the original. Omit for a preview.")
    repair.add_argument("--remove-wires", action="store_true", help="Also remove edges without faces")
    repair.add_argument("--remove-zero-area", action="store_true", help="Also remove zero-area faces")
    for command in (doctor, scene, repair):
        command.add_argument("--blender", help="Path to the Blender executable")
    args = parser.parse_args(argv)
    if args.command in {"create", "inputs", "studio"}:
        try:
            return execute(args, find_blender(getattr(args, "blender", None)))
        except (OSError, ValueError, RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 1
    source = args.file.expanduser().resolve() if args.command != "doctor" else None
    blender = find_blender(args.blender)
    report = {"python": platform.python_version(), "system": platform.system(),
              "blender": str(blender) if blender else None}
    if source and (source.suffix.lower() != ".blend" or not source.is_file()):
        report["error"] = "Provide an existing .blend file."
    elif not blender:
        report["error"] = "Blender not found. Use --blender with the full executable path."
    elif source is not None or args.inspect:
        try:
            if args.command == "repair":
                report["repair"] = repair_copy(blender, source, args)
            elif source:
                report["scene"] = inspect_blender(blender, source, audit=args.audit)
            else:
                report["inspection"] = inspect_blender(blender)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            report["error"] = str(exc)
    print(json.dumps(report, indent=2))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
