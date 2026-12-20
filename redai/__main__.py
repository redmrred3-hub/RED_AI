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
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), r"D:\Program Files", r"D:\\", os.environ.get("LOCALAPPDATA")):
        if root:
            for rel in (
                Path("Blender Foundation") / "Blender 5.1" / "blender.exe",
                Path("Blender Foundation") / "Blender 5.0" / "blender.exe",
                Path("Programs") / "Blender Foundation" / "Blender 5.1" / "blender.exe",
                Path("Steam") / "steamapps" / "common" / "Blender" / "blender.exe",
                Path("blender.exe"),
            ):
                path = Path(root) / rel
                if path.is_file():
                    return path
    if os.name == "nt":
        try:
            import shlex
            import winreg

            for hive, subkey in (
                (winreg.HKEY_CLASSES_ROOT, r"Applications\blender.exe\shell\open\command"),
                (winreg.HKEY_CURRENT_USER, r"Software\Classes\Applications\blender.exe\shell\open\command"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Classes\Applications\blender.exe\shell\open\command"),
            ):
                try:
                    with winreg.OpenKey(hive, subkey) as key:
                        cmd_str, _ = winreg.QueryValueEx(key, "")
                    candidate = Path(shlex.split(cmd_str, posix=False)[0].strip('"'))
                    if candidate.is_file():
                        return candidate
                except OSError:
                    continue
        except ImportError:
            pass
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
    live = commands.add_parser("live", help="Launch Blender with user add-ons (Hard Ops/Boxcutter) and Live Bridge")
    live.add_argument("--port", type=int, default=9876)
    live.add_argument("--background", action="store_true")
    do_cmd = commands.add_parser("do", help="Plan and optionally execute natural-language Blender instructions")
    do_cmd.add_argument("prompt", nargs="?", default="", help="Natural-language Blender/Hard Ops/Boxcutter instruction")
    do_cmd.add_argument("--execute", action="store_true", help="Run the planned actions on live/headless Blender")
    do_cmd.add_argument("--port", type=int, default=9876)
    do_cmd.add_argument("--image", type=Path, help="Optional reference image (PNG/JPG) to analyze and display in Blender")
    do_cmd.add_argument("--ollama", "--llm-model", dest="ollama", help="Optional Ollama or OpenAI-compatible LLM/VLM model tag")
    do_cmd.add_argument("--llm-url", help="Optional Ollama (http://127.0.0.1:11434) or OpenAI/Kaggle /v1 URL")
    do_cmd.add_argument("--confirm-destructive", action="store_true", help="Allow delete_object or clear_scene")
    vis_cmd = commands.add_parser("vision", help="Run Observe -> Critique -> Act Blender Viewport Vision Loop")
    vis_cmd.add_argument("prompt", nargs="?", default="", help="Goal instruction for the visual Blender loop")
    vis_cmd.add_argument("--port", type=int, default=9876)
    vis_cmd.add_argument("--steps", type=int, default=3, help="Max observe-act iterations (1-8)")
    vis_cmd.add_argument("--view", default="HERO", choices=("ACTIVE", "HERO", "FRONT", "SIDE", "TOP"))
    vis_cmd.add_argument("--image", type=Path, help="Optional reference image (PNG/JPG)")
    vis_cmd.add_argument("--ollama", "--llm-model", dest="ollama", help="Vision LLM model tag")
    vis_cmd.add_argument("--llm-url", help="Ollama or OpenAI-compatible Vision URL")
    vis_cmd.add_argument("--confirm-destructive", action="store_true", help="Allow delete_object or clear_scene")
    for command in (doctor, scene, repair, live, do_cmd, vis_cmd):
        command.add_argument("--blender", help="Path to the Blender executable")
    args = parser.parse_args(argv)
    if args.command in {"create", "inputs", "studio"}:
        try:
            return execute(args, find_blender(getattr(args, "blender", None)))
        except (OSError, ValueError, RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 1
    if args.command == "live":
        blender = find_blender(args.blender)
        if not blender:
            print(json.dumps({"error": "Blender not found. Pass --blender with the full executable path."}, indent=2))
            return 1
        from .blender_live import LiveBlenderClient, launch_live_blender

        client = LiveBlenderClient(port=args.port)
        if client.is_connected():
            print(json.dumps({"status": "already_running", "ping": client.ping()}, indent=2))
            return 0
        proc = launch_live_blender(blender, port=args.port, background=args.background)
        print(json.dumps({"status": "launched", "pid": proc.pid, "port": args.port, "blender": str(blender)}, indent=2))
        return 0
    if args.command == "do":
        from .blender_live import LiveBlenderClient, execute_headless_batch
        from .blender_planner import PlannerContext, plan_instructions

        client = LiveBlenderClient(port=args.port)
        ctx = PlannerContext()
        connected = client.is_connected()
        if connected:
            try:
                ctx = PlannerContext.from_live_ping(client.ping(), client.inspect_scene(audit=False))
            except Exception:
                pass
        try:
            plan_res = plan_instructions(
                args.prompt,
                ctx,
                image_path=args.image,
                ollama_model=args.ollama,
                ollama_url=args.llm_url,
                confirm_destructive=args.confirm_destructive,
            )
            out: dict = {"plan": plan_res}
            if args.execute:
                if connected:
                    out["execution"] = client.send(
                        plan_res["operations"], confirm_destructive=args.confirm_destructive
                    )
                    out["mode"] = "live"
                else:
                    blender = find_blender(args.blender)
                    if not blender:
                        raise RuntimeError("Live Blender Bridge offline and no local Blender executable found.")
                    out["execution"] = execute_headless_batch(
                        blender, plan_res["operations"], confirm_destructive=args.confirm_destructive
                    )
                    out["mode"] = "headless_fallback"
            print(json.dumps(out, indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
    if args.command == "vision":
        from tempfile import TemporaryDirectory
        from .blender_live import LiveBlenderClient, execute_headless_batch
        from .blender_planner import PlannerContext, run_vision_loop

        client = LiveBlenderClient(port=args.port)
        connected = client.is_connected()
        blender = find_blender(args.blender)
        if not connected and not blender:
            print(json.dumps({"error": "Live Blender Bridge offline and no local Blender executable found."}, indent=2), file=sys.stderr)
            return 1
        with TemporaryDirectory(prefix="redai-vision-") as tmp_dir:
            tmp_root = Path(tmp_dir)

            def cap_fn(tag):
                fp = tmp_root / f"{tag}.png"
                op = [{"action": "capture_viewport", "params": {"filepath": str(fp), "resolution": 512, "view": args.view}}]
                if connected:
                    client.send(op)
                else:
                    execute_headless_batch(blender, op, allowed_roots=[tmp_root])
                return fp

            def exec_fn(ops, conf):
                if connected:
                    return client.send(ops, confirm_destructive=conf)
                return execute_headless_batch(blender, ops, confirm_destructive=conf, allowed_roots=[tmp_root])

            def ctx_fn():
                if connected:
                    try:
                        return PlannerContext.from_live_ping(client.ping(), client.inspect_scene(audit=False))
                    except Exception:
                        pass
                return PlannerContext()

            try:
                res = run_vision_loop(
                    args.prompt,
                    cap_fn,
                    exec_fn,
                    context_fn=ctx_fn,
                    image_path=args.image,
                    ollama_model=args.ollama,
                    ollama_url=args.llm_url,
                    max_iterations=args.steps,
                    confirm_destructive=args.confirm_destructive,
                )
                print(json.dumps(res, indent=2))
                return 0
            except Exception as exc:
                print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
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
