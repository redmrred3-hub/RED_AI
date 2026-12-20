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
            "minimum_blender": info.get("blender"),
            "meets_minimum": (tuple(bpy.app.version) >= tuple(info["blender"])
                              if info.get("blender") else None),
        })
    operators = {}
    for namespace in ("hops", "hardops", "boxcutter", "bc"):
        if namespace in dir(bpy.ops):
            operators[namespace] = sorted(
                name for name in dir(getattr(bpy.ops, namespace)) if not name.startswith("_")
            )
    api = {}
    for namespace, names in operators.items():
        for name in names:
            try:
                op = getattr(getattr(bpy.ops, namespace), name)
                rna = op.get_rna_type()
                api[f"{namespace}.{name}"] = {
                    "description": rna.description,
                    "parameters": [prop.identifier for prop in rna.properties if prop.identifier != "rna_type"],
                }
            except (AttributeError, RuntimeError):
                continue
    return {"version": bpy.app.version_string, "addons": addons, "operators": operators, "api": api}


if __name__ == "__main__":
    import addon_utils
    import bpy

    output = Path(sys.argv[sys.argv.index("--") + 1])
    output.write_text(json.dumps(inventory(bpy, addon_utils.modules())), encoding="utf-8")
