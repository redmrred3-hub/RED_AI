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


def inspect_blender(executable):
    script = Path(__file__).with_name("blender_probe.py").resolve()
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "report.json"
        result = subprocess.run(
            [str(executable), "--background", "--disable-autoexec",
             "--python-exit-code", "1", "--python", str(script), "--", str(destination)],
            capture_output=True, timeout=90,
        )
        if result.returncode or not destination.is_file():
            raise RuntimeError(f"Blender produced no usable report (exit {result.returncode}).")
        return json.loads(destination.read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the local RED AI environment.")
    parser.add_argument("command", choices=["doctor"])
    parser.add_argument("--blender", help="Path to the Blender executable")
    parser.add_argument("--inspect", action="store_true", help="Start Blender in background mode")
    args = parser.parse_args(argv)
    blender = find_blender(args.blender)
    report = {"python": platform.python_version(), "system": platform.system(),
              "blender": str(blender) if blender else None}
    if not blender:
        report["error"] = "Blender not found. Use --blender with the full executable path."
    elif args.inspect:
        try:
            report["inspection"] = inspect_blender(blender)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            report["error"] = str(exc)
    print(json.dumps(report, indent=2))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
