"""Run inside Blender. Inspect registrations without invoking any operators."""

import json
from pathlib import Path
import sys


def inventory(bpy, modules):
    enabled = set(bpy.context.preferences.addons.keys())
    addons = []
    for module in modules:
        info = getattr(module, "bl_info", {})
        addons.append({
            "module": module.__name__,
            "name": info.get("name", module.__name__),
            "version": info.get("version"),
            "enabled": module.__name__ in enabled,
        })
    operators = {}
    for namespace in ("hops", "boxcutter", "bc"):
        if namespace in dir(bpy.ops):
            operators[namespace] = sorted(
                name for name in dir(getattr(bpy.ops, namespace)) if not name.startswith("_")
            )
    return {"version": bpy.app.version_string, "addons": addons, "operators": operators}


if __name__ == "__main__":
    import addon_utils
    import bpy

    output = Path(sys.argv[sys.argv.index("--") + 1])
    output.write_text(json.dumps(inventory(bpy, addon_utils.modules())), encoding="utf-8")
