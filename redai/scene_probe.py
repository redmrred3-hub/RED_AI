"""Read the active scene in a background Blender process. Never save the file."""

from collections import Counter
import json
from pathlib import Path
import sys


def mesh_report(obj):
    mesh = obj.data
    faces = len(mesh.polygons)
    materials = [slot.material.name if slot.material else None for slot in obj.material_slots]
    uses = Counter(face.material_index for face in mesh.polygons)
    unassigned = sum(count for i, count in uses.items()
                     if not 0 <= i < len(materials) or materials[i] is None)
    uvs = [layer.name for layer in mesh.uv_layers]
    issues = []
    if not faces:
        issues.append("no_faces")
    if faces and not uvs:
        issues.append("missing_uv")
    if unassigned:
        issues.append("unassigned_material")
    if any(abs(s - 1) > 1e-5 for s in obj.scale):
        issues.append("non_unit_scale")
    return {
        "data": mesh.name,
        "vertices": len(mesh.vertices),
        "edges": len(mesh.edges),
        "faces": faces,
        # Each base polygon with n corners contributes n - 2 triangles.
        "triangles": len(mesh.loops) - 2 * faces,
        "uv_layers": uvs,
        "material_slots": materials,
        "unassigned_faces": unassigned,
        "issues": issues,
    }


def scene_report(scene):
    objects = []
    totals = Counter(vertices=0, edges=0, faces=0, triangles=0)
    problems = Counter()
    for obj in sorted(scene.objects, key=lambda item: item.name):
        item = {"name": obj.name, "type": obj.type, "scale": list(obj.scale),
                "modifiers": [{"name": m.name, "type": m.type} for m in obj.modifiers]}
        if obj.type == "MESH":
            mesh = item["mesh"] = mesh_report(obj)
            for key in totals:
                totals[key] += mesh[key]
            problems.update(mesh["issues"])
        objects.append(item)
    return {
        "name": scene.name,
        "camera": scene.camera.name if scene.camera else None,
        "object_counts": dict(Counter(obj["type"] for obj in objects)),
        "mesh_totals": dict(totals),
        "issue_counts": dict(problems),
        "objects": objects,
    }


if __name__ == "__main__":
    import bpy

    # Refuse to report the startup scene if loading the given project failed.
    requested, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    if not bpy.data.filepath or not requested.samefile(bpy.data.filepath):
        raise RuntimeError("Blender did not open the requested project.")
    report = scene_report(bpy.context.scene)
    report["blender_version"] = bpy.app.version_string
    output.write_text(json.dumps(report), encoding="utf-8")
