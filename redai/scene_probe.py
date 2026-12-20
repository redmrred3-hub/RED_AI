"""Read the active scene in a background Blender process. Never save the file."""

from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys


ADVICE = {
    "no_faces": "Check whether this object should have a surface.",
    "missing_uv": "Unwrap the mesh before texturing.",
    "unassigned_material": "Assign a material to faces with empty or invalid slots.",
    "non_unit_scale": "Review scale and mirroring before baking.",
    "isolated_vertices": "Check whether disconnected points are intentional.",
    "wire_edges": "Inspect edges without faces before removing loose geometry.",
    "boundary_edges": "Leave intentional openings intact. Inspect unexpected holes.",
    "overused_edges": "Inspect edges shared by more than two faces for internal surfaces.",
    "zero_area_faces": "Check for coincident vertices and collapsed faces.",
    "collapsed_uv_faces": "Re-unwrap faces that map to a point or line.",
    "invalid_uv_faces": "Repair non-finite coordinates on the active UV map.",
}


def uv_issue(face, coords):
    # Compare every corner with the first nonzero direction, including repeated UVs.
    x0, y0 = coords[face.loop_start].vector
    px, py = 0.0, 0.0
    has_area = False
    for i in face.loop_indices:
        x, y = coords[i].vector
        if not (isfinite(x) and isfinite(y)):
            return "invalid_uv_faces"
        x, y = x - x0, y - y0
        if px == py == 0:
            px, py = x, y
        elif px * y != py * x:
            has_area = True
    return None if has_area else "collapsed_uv_faces"


def audit_mesh(mesh):
    # One byte per vertex and edge. No mesh copy or modifier evaluation.
    connected = bytearray(len(mesh.vertices))
    uses = bytearray(len(mesh.edges))
    for edge in mesh.edges:
        a, b = edge.vertices
        connected[a] = connected[b] = 1
    for loop in mesh.loops:
        i = loop.edge_index
        if uses[i] < 3:
            uses[i] += 1
    counts = Counter(isolated_vertices=connected.count(0), wire_edges=uses.count(0),
                     boundary_edges=uses.count(1), overused_edges=uses.count(3))
    active = mesh.uv_layers.active
    coords = active.uv if active else None
    for face in mesh.polygons:
        if face.area == 0:
            counts["zero_area_faces"] += 1
        if coords is not None:
            issue = uv_issue(face, coords)
            if issue:
                counts[issue] += 1
    return {"active_uv": active.name if active else None,
            "counts": {key: count for key, count in counts.items() if count}}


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


def scene_report(scene, *, audit=False):
    objects = []
    totals = Counter(vertices=0, edges=0, faces=0, triangles=0)
    problems = Counter()
    audits = {}
    for obj in sorted(scene.objects, key=lambda item: item.name):
        item = {"name": obj.name, "type": obj.type, "scale": list(obj.scale),
                "modifiers": [{"name": m.name, "type": m.type} for m in obj.modifiers]}
        if obj.type == "MESH":
            mesh = item["mesh"] = mesh_report(obj)
            if audit:
                key = obj.data.as_pointer()
                if key not in audits:
                    audits[key] = audit_mesh(obj.data)
                mesh["audit"] = audits[key]
                mesh["issues"].extend(audits[key]["counts"])
            for key in totals:
                totals[key] += mesh[key]
            problems.update(mesh["issues"])
        objects.append(item)
    report = {
        "name": scene.name,
        "camera": scene.camera.name if scene.camera else None,
        "object_counts": dict(Counter(obj["type"] for obj in objects)),
        "mesh_totals": dict(totals),
        "issue_counts": dict(problems),
        "objects": objects,
    }
    if audit:
        report["recommendations"] = {code: ADVICE[code] for code in problems}
    return report


if __name__ == "__main__":
    import bpy

    # Refuse to report the startup scene if loading the given project failed.
    args = sys.argv[sys.argv.index("--") + 1:]
    requested, output = Path(args[0]), Path(args[-1])
    if not bpy.data.filepath or not requested.samefile(bpy.data.filepath):
        raise RuntimeError("Blender did not open the requested project.")
    report = scene_report(bpy.context.scene, audit="--audit" in args[1:-1])
    report["blender_version"] = bpy.app.version_string
    output.write_text(json.dumps(report), encoding="utf-8")
