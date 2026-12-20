"""Live Blender 5.1 Bridge, Add-on & Host Client for human-like 3D control.

Supports three clean execution modes without modifying existing RED AI batch tools:
1. Blender Add-on (View3D > Sidebar > RED AI): start/stop socket bridge inside
   an open Blender 5.1 GUI session with user add-ons (Hard Ops & Boxcutter) active.
2. CLI / Subprocess Bridge Launch:
       blender --python redai/blender_live.py
   or background batch execution:
       blender --background --python redai/blender_live.py -- --run-batch ops.json out.json
3. Host Client (`LiveBlenderClient` / `LiveController`): communicates strictly
   over loopback 127.0.0.1 with schema-validated operations and optional token auth.
"""
from __future__ import annotations

import contextlib
import hmac
import json
import math
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence

# Ensure repo root is importable when Blender executes this file directly
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from redai.blender_schema import (  # noqa: E402
    BlenderSecurityError,
    BlenderValidationError,
    validate_batch,
    validate_operation,
)

bl_info = {
    "name": "RED AI Live Bridge",
    "author": "RED AI",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > RED AI",
    "description": "Safe loopback bridge allowing RED AI to inspect and control live Blender scenes and add-ons",
    "category": "3D View",
}


# ---------------------------------------------------------------------------
# Helpers usable inside Blender Python runtime (`bpy`, `bmesh`, `mathutils`)
# ---------------------------------------------------------------------------

def _view3d_override(bpy):
    """Build a View3D context override when Blender GUI windows exist."""
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return contextlib.nullcontext()
    for win in wm.windows:
        screen = win.screen
        for area in screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                kwargs: Dict[str, Any] = {"window": win, "screen": screen, "area": area}
                if region is not None:
                    kwargs["region"] = region
                if bpy.context.active_object is not None:
                    kwargs["active_object"] = bpy.context.active_object
                return bpy.context.temp_override(**kwargs)
    return contextlib.nullcontext()


def _resolve_object(bpy, name: Optional[str]):
    if name:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"Object '{name}' not found in scene")
        return obj
    if bpy.context.active_object is not None:
        return bpy.context.active_object
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    return meshes[-1] if meshes else (bpy.context.scene.objects[0] if bpy.context.scene.objects else None)


def _ensure_object_mode(bpy) -> None:
    obj = bpy.context.active_object
    if obj is not None and obj.mode != "OBJECT":
        with _view3d_override(bpy):
            bpy.ops.object.mode_set(mode="OBJECT")


def _select_only(bpy, objects: Sequence[Any], active: Optional[Any] = None) -> None:
    _ensure_object_mode(bpy)
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in objects:
        o.select_set(True)
    target_active = active if active is not None else (objects[0] if objects else None)
    bpy.context.view_layer.objects.active = target_active


def _ensure_collection(bpy, name: str):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def _move_to_collection(obj, coll) -> None:
    if obj.name not in coll.objects:
        coll.objects.link(obj)
    for parent in list(obj.users_collection):
        if parent != coll:
            parent.objects.unlink(obj)


def _push_undo(bpy, label: str) -> None:
    if not bpy.app.background:
        try:
            bpy.ops.ed.undo_push(message=label[:60])
        except Exception:
            pass


def _addon_status(bpy) -> Dict[str, Any]:
    try:
        import addon_utils
        from redai.blender_probe import inventory

        inv = inventory(bpy, addon_utils.modules())
    except Exception:
        inv = {"version": bpy.app.version_string, "addons": [], "operators": {}, "api": {}}
    ops = inv.get("operators", {})
    addons_list = inv.get("addons", [])
    hops_addon = any(
        a.get("enabled") and (
            "hardops" in str(a.get("module", "")).lower()
            or "hops" in str(a.get("module", "")).lower()
            or "hard ops" in str(a.get("name", "")).lower()
        )
        for a in addons_list
    )
    bc_addon = any(
        a.get("enabled") and "boxcutter" in (str(a.get("module", "")) + " " + str(a.get("name", ""))).lower()
        for a in addons_list
    )
    return {
        "blender_version": inv.get("version", bpy.app.version_string),
        "hops_available": bool(ops.get("hops") or ops.get("hardops") or hops_addon),
        "boxcutter_available": bool(ops.get("bc") or ops.get("boxcutter") or bc_addon),
        "operators": ops,
        "addons": addons_list,
        "api": inv.get("api", {}),
    }


def _set_modifier_params(mod, params: Dict[str, Any]) -> List[str]:
    applied: List[str] = []
    rna_props = mod.bl_rna.properties
    for key, val in params.items():
        if key not in rna_props:
            continue
        prop = rna_props[key]
        if prop.type == "ENUM":
            valid = {item.identifier for item in prop.enum_items}
            if str(val) not in valid:
                continue
        setattr(mod, key, val)
        applied.append(key)
    return applied


def _add_boolean_modifier(target, cutter, operation: str = "DIFFERENCE", solver: str = "EXACT", name: str = "RED_Bool"):
    mod = target.modifiers.new(name=name, type="BOOLEAN")
    mod.operation = operation
    mod.object = cutter
    solver_prop = mod.bl_rna.properties.get("solver")
    if solver_prop is not None:
        valid = {item.identifier for item in solver_prop.enum_items}
        if solver in valid:
            mod.solver = solver
        elif "FLOAT" in valid and solver == "FAST":
            mod.solver = "FLOAT"
    return mod


def _apply_smooth_shading(bpy, obj, smooth: bool = True, auto_smooth_deg: Optional[float] = None) -> None:
    if obj.type != "MESH":
        return
    _select_only(bpy, [obj], active=obj)
    for poly in obj.data.polygons:
        poly.use_smooth = smooth
    if smooth and auto_smooth_deg is not None:
        if hasattr(obj.data, "use_auto_smooth"):
            obj.data.use_auto_smooth = True
            obj.data.auto_smooth_angle = math.radians(auto_smooth_deg)
        elif hasattr(bpy.ops.object, "shade_smooth_by_angle"):
            try:
                with _view3d_override(bpy):
                    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(auto_smooth_deg))
            except Exception:
                pass


def _make_cutter_mesh(bpy, kind: str, center: Sequence[float], size: Sequence[float], axis: str, segments: int, name: str, count: int = 1, spacing: float = 1.4):
    _ensure_object_mode(bpy)
    with _view3d_override(bpy):
        if kind == "circle_cut":
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=segments, radius=max(size[0], size[1]) * 0.5, depth=size[2], location=tuple(center)
            )
        elif kind == "ngon_cut":
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=min(max(3, segments), 12), radius=max(size[0], size[1]) * 0.5, depth=size[2], location=tuple(center)
            )
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(center))
            cutter = bpy.context.active_object
            cutter.scale = tuple(size)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    cutter = bpy.context.active_object
    cutter.name = name
    if axis == "X":
        cutter.rotation_euler = (0.0, math.pi / 2.0, 0.0)
    elif axis == "Y":
        cutter.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    if count > 1:
        # Shrink single slot proportionally when creating an array of vents/holes
        cutter.scale = (1.0 / (count * 0.85), 1.0, 1.0)
        with _view3d_override(bpy):
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        arr = cutter.modifiers.new(name="BC_Array", type="ARRAY")
        arr.count = count
        arr.use_relative_offset = True
        arr.relative_offset_displace = (spacing, 0.0, 0.0)
    cutter.display_type = "WIRE"
    cutter.hide_render = True
    cutters_coll = _ensure_collection(bpy, "Cutters")
    _move_to_collection(cutter, cutters_coll)
    return cutter


def _try_addon_op(bpy, namespace: str, candidates: Sequence[str], kwargs: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Attempt an allowlisted non-modal HOps/Boxcutter operator in View3D context."""
    ns = getattr(bpy.ops, namespace, None)
    if ns is None:
        return None
    for op_name in candidates:
        op = getattr(ns, op_name, None)
        if op is None:
            continue
        try:
            rna = op.get_rna_type()
            valid_keys = {p.identifier for p in rna.properties if p.identifier != "rna_type"}
            call_kwargs = {k: v for k, v in (kwargs or {}).items() if k in valid_keys}
            with _view3d_override(bpy):
                res = op("EXEC_DEFAULT", **call_kwargs)
            if isinstance(res, set) and ("FINISHED" in res or "RUNNING_MODAL" not in res):
                return f"{namespace}.{op_name}"
        except Exception:
            continue
    return None


def _exec_operation_in_blender(bpy, op: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one schema-validated operation inside Blender's main thread."""
    import bmesh
    from mathutils import Vector

    action = op["action"]
    p = op["params"]

    if action == "ping":
        active = bpy.context.active_object
        info = _addon_status(bpy)
        return {
            "action": "ping",
            "blender_version": info["blender_version"],
            "background": bool(bpy.app.background),
            "mode": bpy.context.mode,
            "active_object": active.name if active else None,
            "selected_objects": [o.name for o in bpy.context.selected_objects],
            "hops_available": info["hops_available"],
            "boxcutter_available": info["boxcutter_available"],
        }

    if action == "inspect_addons":
        return {"action": "inspect_addons", **_addon_status(bpy)}

    if action == "inspect_live_scene":
        from redai.scene_probe import scene_report

        rep = scene_report(bpy.context.scene, audit=bool(p.get("audit", False)))
        active = bpy.context.active_object
        rep["active_object"] = active.name if active else None
        rep["selected_objects"] = [o.name for o in bpy.context.selected_objects]
        rep["mode"] = bpy.context.mode
        return {"action": "inspect_live_scene", "scene": rep}

    if action == "capture_viewport":
        from redai.blender_builders import capture_viewport_in_blender
        _ensure_object_mode(bpy)
        return capture_viewport_in_blender(bpy, _view3d_override, p)

    if action == "undo_step":
        steps = p.get("steps", 1)
        done = 0
        for _ in range(steps):
            try:
                if "FINISHED" in bpy.ops.ed.undo():
                    done += 1
            except Exception:
                break
        return {"action": "undo_step", "undone": done}

    if action == "redo_step":
        steps = p.get("steps", 1)
        done = 0
        for _ in range(steps):
            try:
                if "FINISHED" in bpy.ops.ed.redo():
                    done += 1
            except Exception:
                break
        return {"action": "redo_step", "redone": done}

    _push_undo(bpy, f"RED AI: {action}")

    if action == "build_assembly":
        from redai.blender_builders import build_assembly_in_blender
        _ensure_object_mode(bpy)
        return build_assembly_in_blender(bpy, _view3d_override, p)

    if action == "reference_image":
        from redai.blender_builders import place_reference_image
        _ensure_object_mode(bpy)
        return place_reference_image(bpy, _view3d_override, p)

    if action == "create_primitive":
        _ensure_object_mode(bpy)
        prim = p["primitive"]
        loc = tuple(p["location"])
        size = p["size"]
        segs = p["segments"]
        with _view3d_override(bpy):
            if prim == "cube":
                bpy.ops.mesh.primitive_cube_add(size=size, location=loc)
            elif prim == "sphere":
                bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=max(8, segs // 2), radius=size * 0.5, location=loc)
            elif prim == "ico_sphere":
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=size * 0.5, location=loc)
            elif prim == "cylinder":
                bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=size * 0.5, depth=size, location=loc)
            elif prim == "cone":
                bpy.ops.mesh.primitive_cone_add(vertices=segs, radius1=size * 0.5, depth=size, location=loc)
            elif prim == "torus":
                bpy.ops.mesh.primitive_torus_add(major_segments=segs, minor_segments=max(8, segs // 2), major_radius=size * 0.5, minor_radius=size * 0.16, location=loc)
            elif prim == "plane":
                bpy.ops.mesh.primitive_plane_add(size=size, location=loc)
            elif prim == "grid":
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=max(2, segs // 2), y_subdivisions=max(2, segs // 2), size=size, location=loc)
            elif prim == "monkey":
                bpy.ops.mesh.primitive_monkey_add(size=size, location=loc)
            elif prim == "empty":
                bpy.ops.object.empty_add(type="PLAIN_AXES", radius=size * 0.5, location=loc)
        obj = bpy.context.active_object
        if p.get("name"):
            obj.name = p["name"]
        obj.rotation_euler = tuple(math.radians(a) for a in p["rotation_deg"])
        obj.scale = tuple(p["scale"])
        bpy.context.view_layer.update()
        return {"action": action, "object": obj.name, "location": list(obj.location)}

    if action == "duplicate_object":
        src = _resolve_object(bpy, p.get("target"))
        if src is None:
            raise ValueError("No object to duplicate")
        _select_only(bpy, [src], active=src)
        with _view3d_override(bpy):
            bpy.ops.object.duplicate(linked=p["linked"])
        dup = bpy.context.active_object
        if p.get("new_name"):
            dup.name = p["new_name"]
        dup.location = tuple(Vector(dup.location) + Vector(p["offset"]))
        return {"action": action, "source": src.name, "object": dup.name}

    if action == "select_objects":
        _ensure_object_mode(bpy)
        if p["deselect_all"]:
            for o in bpy.context.scene.objects:
                o.select_set(False)
        selected = []
        for name in p["names"]:
            o = bpy.data.objects.get(name)
            if o is None:
                raise ValueError(f"Object '{name}' not found")
            o.select_set(True)
            selected.append(o.name)
        active = bpy.data.objects.get(p["active"]) if p.get("active") else (bpy.data.objects.get(selected[0]) if selected else None)
        if active is not None:
            bpy.context.view_layer.objects.active = active
        return {"action": action, "selected": selected, "active": active.name if active else None}

    if action == "set_mode":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No active object to switch mode")
        bpy.context.view_layer.objects.active = obj
        with _view3d_override(bpy):
            bpy.ops.object.mode_set(mode=p["mode"])
        return {"action": action, "object": obj.name, "mode": bpy.context.mode}

    if action == "transform_object":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No object to transform")
        _ensure_object_mode(bpy)
        if "location" in p:
            obj.location = Vector(obj.location) + Vector(p["location"]) if p["delta"] else Vector(p["location"])
        if "rotation_deg" in p:
            rad = [math.radians(a) for a in p["rotation_deg"]]
            if p["delta"]:
                obj.rotation_euler = tuple(cur + delta for cur, delta in zip(obj.rotation_euler, rad))
            else:
                obj.rotation_euler = tuple(rad)
        if "scale" in p:
            if p["delta"]:
                obj.scale = tuple(cur * fac for cur, fac in zip(obj.scale, p["scale"]))
            else:
                obj.scale = tuple(p["scale"])
        bpy.context.view_layer.update()
        return {"action": action, "object": obj.name, "location": list(obj.location), "scale": list(obj.scale)}

    if action == "apply_transforms":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No object to apply transforms")
        _select_only(bpy, [obj], active=obj)
        with _view3d_override(bpy):
            bpy.ops.object.transform_apply(location=p["location"], rotation=p["rotation"], scale=p["scale"])
        return {"action": action, "object": obj.name}

    if action == "set_origin":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No object for set_origin")
        _select_only(bpy, [obj], active=obj)
        with _view3d_override(bpy):
            bpy.ops.object.origin_set(type=p["origin_type"])
        return {"action": action, "object": obj.name, "origin_type": p["origin_type"]}

    if action == "set_shading":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No object for shading")
        _apply_smooth_shading(bpy, obj, smooth=p["smooth"], auto_smooth_deg=p.get("auto_smooth_deg"))
        return {"action": action, "object": obj.name, "smooth": p["smooth"]}

    if action == "join_objects":
        objs = [_resolve_object(bpy, n) for n in p["targets"]]
        active = _resolve_object(bpy, p.get("active")) if p.get("active") else objs[0]
        _select_only(bpy, objs, active=active)
        with _view3d_override(bpy):
            bpy.ops.object.join()
        return {"action": action, "object": active.name}

    if action == "organize_collection":
        coll = _ensure_collection(bpy, p["collection"])
        moved = []
        for n in p.get("targets", []):
            o = _resolve_object(bpy, n)
            if o is not None:
                _move_to_collection(o, coll)
                moved.append(o.name)
        if "hide_viewport" in p:
            coll.hide_viewport = p["hide_viewport"]
        if "hide_render" in p:
            coll.hide_render = p["hide_render"]
        return {"action": action, "collection": coll.name, "objects": moved}

    if action == "parent_objects":
        parent = _resolve_object(bpy, p["parent"])
        children = [_resolve_object(bpy, n) for n in p["children"]]
        _select_only(bpy, [*children, parent], active=parent)
        with _view3d_override(bpy):
            bpy.ops.object.parent_set(type="OBJECT", keep_transform=p["keep_transform"])
        return {"action": action, "parent": parent.name, "children": [c.name for c in children]}

    # ------------------------------------------------------------------
    # Edit Mode & BMesh Modeling Actions
    # ------------------------------------------------------------------
    if action.startswith("edit_"):
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None or obj.type != "MESH":
            raise ValueError("Edit operations require an active MESH object")
        _select_only(bpy, [obj], active=obj)
        with _view3d_override(bpy):
            bpy.ops.object.mode_set(mode="EDIT")
            if action == "edit_select":
                bpy.ops.mesh.select_mode(type=p["select_mode"])
                sel = p["selection"]
                if sel == "all":
                    bpy.ops.mesh.select_all(action="SELECT")
                elif sel == "none":
                    bpy.ops.mesh.select_all(action="DESELECT")
                elif sel == "boundary":
                    bpy.ops.mesh.select_all(action="DESELECT")
                    bpy.ops.mesh.select_non_manifold(extend=False, use_wire=False, use_boundary=True, use_multi_face=False, use_non_contiguous=False, use_verts=False)
                elif sel == "non_manifold":
                    bpy.ops.mesh.select_all(action="DESELECT")
                    bpy.ops.mesh.select_non_manifold(extend=False)
                elif sel == "sharp_edges":
                    bpy.ops.mesh.select_mode(type="EDGE")
                    bpy.ops.mesh.select_all(action="DESELECT")
                    bpy.ops.mesh.edges_select_sharp(sharpness=math.radians(p["angle_deg"]))
                else:
                    normal_map = {
                        "top_faces": Vector((0.0, 0.0, 1.0)),
                        "bottom_faces": Vector((0.0, 0.0, -1.0)),
                        "front_faces": Vector((0.0, -1.0, 0.0)),
                        "back_faces": Vector((0.0, 1.0, 0.0)),
                    }
                    bpy.ops.mesh.select_mode(type="FACE")
                    bm = bmesh.from_edit_mesh(obj.data)
                    thresh = math.cos(math.radians(p["angle_deg"]))
                    target_dir = Vector(p["direction"]).normalized() if sel == "by_normal" and Vector(p["direction"]).length > 1e-6 else normal_map.get(sel)
                    for elem in [*bm.verts, *bm.edges, *bm.faces]:
                        elem.select = False
                    if sel == "side_faces":
                        for f in bm.faces:
                            f.select = abs(f.normal.z) < math.sin(math.radians(p["angle_deg"]))
                    elif target_dir is not None:
                        for f in bm.faces:
                            f.select = f.normal.dot(target_dir) >= thresh
                    bmesh.update_edit_mesh(obj.data)
            elif action == "edit_extrude":
                vec = Vector(p["direction"]) if "direction" in p else None
                if vec is None:
                    axis = p["axis"]
                    dist = p["distance"]
                    if axis == "NORMAL":
                        bpy.ops.mesh.extrude_region_shrink_fatten(TRANSFORM_OT_shrink_fatten={"value": dist})
                    else:
                        v = {"X": (dist, 0.0, 0.0), "Y": (0.0, dist, 0.0), "Z": (0.0, 0.0, dist)}[axis]
                        bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": v})
                else:
                    bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": tuple(vec)})
            elif action == "edit_inset":
                bpy.ops.mesh.inset(thickness=p["thickness"], depth=p["depth"], use_individual=p["individual"], use_even_offset=p["use_even_offset"])
            elif action == "edit_bevel":
                bpy.ops.mesh.bevel(offset=p["offset"], segments=p["segments"], affect=p["affect"], clamp_overlap=p["clamp_overlap"])
            elif action == "edit_subdivide":
                bpy.ops.mesh.subdivide(number_cuts=p["cuts"], smoothness=p["smoothness"])
            elif action == "edit_mirror_symmetrize":
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.symmetrize(direction=p["direction"])
            elif action == "edit_loop_merge":
                if p["remove_doubles"]:
                    bpy.ops.mesh.remove_doubles(threshold=p["distance"])
            elif action == "edit_bisect":
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.bisect(
                    plane_co=tuple(p["plane_co"]),
                    plane_no=tuple(p["plane_no"]),
                    clear_inner=p["clear_inner"],
                    clear_outer=p["clear_outer"],
                    use_fill=p["fill"],
                )
            bpy.ops.object.mode_set(mode="OBJECT")
        return {"action": action, "object": obj.name, "vertices": len(obj.data.vertices), "faces": len(obj.data.polygons)}

    # ------------------------------------------------------------------
    # Modifiers & Hard-Surface Boolean Stack
    # ------------------------------------------------------------------
    if action == "add_modifier":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No object for modifier")
        mod_type = p["modifier_type"]
        mod = obj.modifiers.new(name=p.get("name") or f"RED_{mod_type.title()}", type=mod_type)
        if mod_type == "BOOLEAN":
            if p.get("boolean_object"):
                mod.object = _resolve_object(bpy, p["boolean_object"])
            if p.get("operation"):
                mod.operation = p["operation"]
            if p.get("solver"):
                _set_modifier_params(mod, {"solver": p["solver"]})
        applied = _set_modifier_params(mod, p.get("params", {}))
        return {"action": action, "object": obj.name, "modifier": mod.name, "type": mod.type, "applied_params": applied}

    if action == "configure_modifier":
        obj = _resolve_object(bpy, p.get("target"))
        mod = obj.modifiers.get(p["modifier_name"]) if obj else None
        if mod is None:
            raise ValueError(f"Modifier '{p['modifier_name']}' not found")
        applied = _set_modifier_params(mod, p["params"])
        return {"action": action, "object": obj.name, "modifier": mod.name, "applied_params": applied}

    if action == "apply_modifier":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None or p["modifier_name"] not in obj.modifiers:
            raise ValueError(f"Modifier '{p['modifier_name']}' not found")
        _select_only(bpy, [obj], active=obj)
        with _view3d_override(bpy):
            bpy.ops.object.modifier_apply(modifier=p["modifier_name"])
        return {"action": action, "object": obj.name, "applied": p["modifier_name"]}

    if action == "boolean_cut":
        from redai.blender_builders import add_finishing_bevel, ensure_modifier_order
        target = _resolve_object(bpy, p["target"])
        cutter = _resolve_object(bpy, p["cutter"])
        if target is None or cutter is None:
            raise ValueError("Target or cutter object not found")
        _ensure_object_mode(bpy)
        mod = _add_boolean_modifier(target, cutter, operation=p["operation"], solver=p["solver"], name=f"RED_Bool_{cutter.name}")
        if p["hide_cutter"]:
            cutter.display_type = "WIRE"
            cutter.hide_render = True
            _move_to_collection(cutter, _ensure_collection(bpy, "Cutters"))
        if p["apply_cut"]:
            _select_only(bpy, [target], active=target)
            with _view3d_override(bpy):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        if p["bevel_after"]:
            add_finishing_bevel(bpy, _view3d_override, target, width=p["bevel_width"], segments=p["bevel_segments"])
        else:
            ensure_modifier_order(bpy, target)
        return {"action": action, "target": target.name, "cutter": cutter.name, "operation": p["operation"], "applied": p["apply_cut"]}

    # ------------------------------------------------------------------
    # Hard Ops & Boxcutter Add-on Intelligence + Native Fallbacks
    # ------------------------------------------------------------------
    if action == "invoke_addon_operator":
        if p.get("target"):
            obj = _resolve_object(bpy, p["target"])
            _select_only(bpy, [obj], active=obj)
        if p.get("mode"):
            with _view3d_override(bpy):
                bpy.ops.object.mode_set(mode=p["mode"])
        used = _try_addon_op(bpy, p["namespace"], [p["operator"]], p.get("kwargs"))
        if used:
            return {"action": action, "operator": used, "addon_used": True}
        if p.get("fallback_action"):
            fb_res = _exec_operation_in_blender(bpy, p["fallback_action"])
            return {"action": action, "addon_used": False, "fallback_used": True, "fallback_result": fb_res}
        raise RuntimeError(f"Add-on operator '{p['namespace']}.{p['operator']}' unavailable in current Blender session")

    if action == "hardops_workflow":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No active object for Hard Ops workflow")
        _select_only(bpy, [obj], active=obj)
        wf = p["operation"]
        addon_used = None
        if p["prefer_addon"]:
            op_map = {
                "sharpen": ["soft_sharpen", "sharpen"],
                "bevel_finish": ["bevel", "adjust_bevel"],
                "clean_mesh": ["clean_mesh"],
                "smart_apply": ["apply_modifiers"],
                "weighted_normals": ["weighted_normal"],
            }
            if wf in op_map:
                addon_used = _try_addon_op(bpy, "hops", op_map[wf]) or _try_addon_op(bpy, "hardops", op_map[wf])
        # Guarantee reproducible geometry / modifier result if add-on absent or modal
        if addon_used is None:
            from redai.blender_builders import add_finishing_bevel, ensure_modifier_order

            if wf in {"sharpen", "bevel_finish"}:
                add_finishing_bevel(bpy, _view3d_override, obj, width=p["width"], segments=p["segments"])
            elif wf == "mirror":
                mir = obj.modifiers.new(name="HOps_Mirror", type="MIRROR")
                axis_idx = {"X": 0, "Y": 1, "Z": 2}[p["axis"]]
                mir.use_axis = (axis_idx == 0, axis_idx == 1, axis_idx == 2)
                ensure_modifier_order(bpy, obj)
            elif wf == "array":
                arr = obj.modifiers.new(name="HOps_Array", type="ARRAY")
                arr.count = p["count"]
                arr.use_relative_offset = True
                arr.relative_offset_displace = tuple(p["offset"])
                ensure_modifier_order(bpy, obj)
            elif wf == "solidify":
                sol = obj.modifiers.new(name="HOps_Solidify", type="SOLIDIFY")
                sol.thickness = p["thickness"]
                ensure_modifier_order(bpy, obj)
            elif wf in {"boolean_diff", "boolean_union", "boolean_slice"}:
                if not p.get("cutter"):
                    raise ValueError(f"Hard Ops '{wf}' requires a 'cutter' object")
                cutter = _resolve_object(bpy, p["cutter"])
                op_code = "UNION" if wf == "boolean_union" else "DIFFERENCE"
                _add_boolean_modifier(obj, cutter, operation=op_code, name=f"HOps_{op_code}")
                cutter.display_type = "WIRE"
                cutter.hide_render = True
                _move_to_collection(cutter, _ensure_collection(bpy, "Cutters"))
                ensure_modifier_order(bpy, obj)
                if wf == "boolean_slice":
                    with _view3d_override(bpy):
                        bpy.ops.object.duplicate()
                    sliced = bpy.context.active_object
                    for mod in reversed(list(sliced.modifiers)):
                        if mod.type == "BOOLEAN" and mod.object == cutter:
                            mod.operation = "INTERSECT"
                            break
            elif wf == "weighted_normals":
                _apply_smooth_shading(bpy, obj, smooth=True, auto_smooth_deg=35.0)
                wn = obj.modifiers.get("WeightedNormal") or obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
                wn.keep_sharp = True
                ensure_modifier_order(bpy, obj)
            elif wf == "clean_mesh":
                from redai.scene_probe import clean_mesh
                clean_mesh(obj.data, ["--remove-wires", "--remove-zero-area"], apply=True)
            elif wf == "smart_apply":
                _select_only(bpy, [obj], active=obj)
                for mod in [m.name for m in obj.modifiers]:
                    with _view3d_override(bpy):
                        bpy.ops.object.modifier_apply(modifier=mod)
        return {"action": action, "workflow": wf, "object": obj.name, "addon_used": addon_used}

    if action == "boxcutter_workflow":
        from redai.blender_builders import add_finishing_bevel, compute_cutter_transform, ensure_modifier_order

        target = _resolve_object(bpy, p.get("target"))
        if target is None or target.type != "MESH":
            raise ValueError("Boxcutter workflow requires an active MESH target")
        _select_only(bpy, [target], active=target)
        wf = p["operation"]
        geom = compute_cutter_transform(bpy, target, p)
        cutter = _make_cutter_mesh(
            bpy, wf, geom["center"], geom["size"], geom["axis"], p["segments"],
            f"BC_{target.name}_{wf}", count=p.get("count", 1), spacing=p.get("spacing", 1.4),
        )
        if wf == "inset_cut":
            sol = cutter.modifiers.new(name="BC_Solidify", type="SOLIDIFY")
            sol.thickness = min(geom["size"][0], geom["size"][1]) * 0.15
        mod = _add_boolean_modifier(target, cutter, operation="DIFFERENCE", name=f"BC_{wf}")
        extra = None
        if wf == "slice_cut":
            _select_only(bpy, [target], active=target)
            with _view3d_override(bpy):
                bpy.ops.object.duplicate()
            slice_obj = bpy.context.active_object
            slice_obj.name = f"{target.name}_Slice"
            for m in reversed(list(slice_obj.modifiers)):
                if m.type == "BOOLEAN" and m.object == cutter:
                    m.operation = "INTERSECT"
                    break
            extra = slice_obj.name
        bc_operator_used = None
        if p["apply_cut"]:
            _select_only(bpy, [target], active=target)
            if p["prefer_addon"]:
                bc_operator_used = _try_addon_op(bpy, "bc", ["smart_apply"], {"use_loose": False})
            if bc_operator_used is None and mod.name in target.modifiers:
                with _view3d_override(bpy):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
        if wf == "extract_bevel" or p.get("bevel_after", True):
            add_finishing_bevel(bpy, _view3d_override, target, width=0.015, segments=3)
        else:
            ensure_modifier_order(bpy, target)
        info = _addon_status(bpy)
        return {
            "action": action,
            "workflow": wf,
            "side": geom["side"],
            "target": target.name,
            "cutter": cutter.name,
            "slice_object": extra,
            "boxcutter_addon_detected": info["boxcutter_available"],
            "bc_operator_used": bc_operator_used,
            "modifier_stack": [m.name for m in target.modifiers],
        }

    # ------------------------------------------------------------------
    # UV, Materials, Mixer PBR & I/O Hooks (reusing redai.blender_build)
    # ------------------------------------------------------------------
    if action == "unwrap_uvs":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None or obj.type != "MESH":
            raise ValueError("UV unwrap requires a MESH object")
        _select_only(bpy, [obj], active=obj)
        with _view3d_override(bpy):
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            if p["method"] == "cube_project":
                bpy.ops.uv.cube_project(cube_size=1.0)
            else:
                bpy.ops.uv.smart_project(angle_limit=math.radians(p["angle_limit_deg"]), island_margin=p["island_margin"])
            bpy.ops.uv.select_all(action="SELECT")
            bpy.ops.uv.pack_islands(rotate=True, margin=p["island_margin"])
            bpy.ops.object.mode_set(mode="OBJECT")
        return {"action": action, "object": obj.name, "uv_layers": [u.name for u in obj.data.uv_layers]}

    if action == "assign_quick_material":
        from redai.blender_assets import material
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None or obj.type != "MESH":
            raise ValueError("Material assignment requires a MESH object")
        r, g, b, _a = p["base_color"]
        mat = material(p["name"], (r, g, b), metal=p["metallic"], rough=p["roughness"])
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for face in obj.data.polygons:
            face.material_index = 0
        return {"action": action, "object": obj.name, "material": mat.name}

    if action == "assign_procedural_material":
        from redai.blender_builders import assign_material_to_mesh, create_procedural_material
        obj = _resolve_object(bpy, p.get("target"))
        mat = create_procedural_material(
            bpy,
            p["preset"],
            name=p.get("name"),
            base_color=p.get("base_color"),
            metallic=p.get("metallic"),
            roughness=p.get("roughness"),
            wear=p["wear"],
            scale=p["scale"],
            emission_strength=p["emission_strength"],
        )
        assign_material_to_mesh(bpy, _view3d_override, obj, mat, selection_only=p["selection_only"])
        return {"action": action, "object": obj.name, "material": mat.name, "preset": p["preset"]}

    if action == "setup_lighting":
        from redai.blender_builders import setup_lighting_in_blender
        _ensure_object_mode(bpy)
        return setup_lighting_in_blender(bpy, _view3d_override, p)

    if action == "setup_camera":
        from redai.blender_builders import setup_camera_in_blender
        _ensure_object_mode(bpy)
        return setup_camera_in_blender(bpy, _view3d_override, p)

    if action == "render_scene":
        from redai.blender_builders import render_scene_in_blender
        _ensure_object_mode(bpy)
        return render_scene_in_blender(bpy, _view3d_override, p)

    if action == "setup_timeline":
        scene = bpy.context.scene
        scene.frame_start = p["frame_start"]
        scene.frame_end = p["frame_end"]
        scene.render.fps = p["fps"]
        if "current_frame" in p:
            scene.frame_set(p["current_frame"])
        return {"action": action, "frames": [scene.frame_start, scene.frame_end], "fps": scene.render.fps}

    if action == "keyframe_transform":
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None:
            raise ValueError("No object to keyframe")
        scene = bpy.context.scene
        scene.frame_set(p["frame"])
        if "location" in p:
            obj.location = tuple(p["location"])
            obj.keyframe_insert(data_path="location", frame=p["frame"])
        if "rotation_deg" in p:
            obj.rotation_euler = tuple(math.radians(a) for a in p["rotation_deg"])
            obj.keyframe_insert(data_path="rotation_euler", frame=p["frame"])
        if "scale" in p:
            obj.scale = tuple(p["scale"])
            obj.keyframe_insert(data_path="scale", frame=p["frame"])
        if obj.animation_data and obj.animation_data.action and hasattr(obj.animation_data.action, "fcurves"):
            for fc in obj.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    if int(kp.co.x) == p["frame"]:
                        kp.interpolation = p["interpolation"]
        return {"action": action, "object": obj.name, "frame": p["frame"]}

    if action == "animate_turntable":
        from redai.blender_builders import animate_turntable_in_blender
        _ensure_object_mode(bpy)
        return animate_turntable_in_blender(bpy, _view3d_override, _resolve_object, p)

    if action == "create_armature":
        from redai.blender_builders import create_armature_in_blender
        _ensure_object_mode(bpy)
        return create_armature_in_blender(bpy, _view3d_override, _resolve_object, p)

    if action == "mixer_apply_maps":
        from redai.blender_build import mixer_material
        obj = _resolve_object(bpy, p.get("target"))
        if obj is None or obj.type != "MESH":
            raise ValueError("Mixer maps require a MESH object")
        mat = mixer_material(p["maps"])
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for face in obj.data.polygons:
            face.material_index = 0
        return {"action": action, "object": obj.name, "material": mat.name, "maps": sorted(p["maps"])}

    if action == "import_asset":
        fp = p["filepath"]
        ext = Path(fp).suffix.lower()
        _ensure_object_mode(bpy)
        before_names = {o.name for o in bpy.data.objects}
        with _view3d_override(bpy):
            if ext in {".glb", ".gltf"}:
                bpy.ops.import_scene.gltf(filepath=fp)
            elif ext == ".obj":
                bpy.ops.wm.obj_import(filepath=fp)
            elif ext == ".fbx":
                bpy.ops.import_scene.fbx(filepath=fp)
            elif ext == ".blend":
                bpy.ops.wm.open_mainfile(filepath=fp)
        imported = [o for o in bpy.data.objects if o.name not in before_names] or list(bpy.context.selected_objects)
        meshes = [o for o in imported if getattr(o, "type", None) == "MESH"]
        primary = max(meshes, key=lambda o: len(getattr(getattr(o, "data", None), "polygons", []))) if meshes else (imported[0] if imported else None)
        if imported:
            _select_only(bpy, imported, active=primary)
        return {
            "action": action,
            "filepath": fp,
            "imported_objects": [o.name for o in imported],
            "active_object": primary.name if primary else None,
        }

    if action == "export_asset":
        fp = Path(p["filepath"])
        fp.parent.mkdir(parents=True, exist_ok=True)
        fmt = p["format"]
        sel_only = p["selected_only"]
        with _view3d_override(bpy):
            if fmt == "glb":
                bpy.ops.export_scene.gltf(filepath=str(fp), export_format="GLB", use_selection=sel_only)
            elif fmt == "obj":
                bpy.ops.wm.obj_export(filepath=str(fp), export_selected_objects=sel_only, export_uv=True, export_normals=True)
            elif fmt == "fbx":
                bpy.ops.export_scene.fbx(filepath=str(fp), use_selection=sel_only, add_leaf_bones=False, axis_forward="-Y", axis_up="Z", path_mode="COPY", embed_textures=True)
            elif fmt == "blend":
                bpy.ops.wm.save_as_mainfile(filepath=str(fp), copy=True, relative_remap=True)
        return {"action": action, "filepath": str(fp), "format": fmt, "bytes": fp.stat().st_size if fp.is_file() else 0}

    if action == "delete_object":
        obj = _resolve_object(bpy, p["target"])
        _select_only(bpy, [obj], active=obj)
        name = obj.name
        with _view3d_override(bpy):
            bpy.ops.object.delete(use_global=False)
        return {"action": action, "deleted": name}

    if action == "clear_scene":
        _ensure_object_mode(bpy)
        removed = len(bpy.data.objects)
        with _view3d_override(bpy):
            bpy.ops.object.select_all(action="SELECT")
            bpy.ops.object.delete(use_global=False)
        return {"action": action, "removed_objects": removed}

    raise BlenderSecurityError(f"Unsupported action '{action}'")


# ---------------------------------------------------------------------------
# Socket Bridge Server inside Blender 5.1
# ---------------------------------------------------------------------------

def start_bridge_server(
    host: str = "127.0.0.1",
    port: int = 9876,
    *,
    auth_token: Optional[str] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
):
    """Start loopback TCP JSON-line server dispatching validated actions onto Blender's main thread."""
    import bpy

    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("RED AI Live Bridge refuses to bind outside loopback")

    task_queue: "queue.Queue[tuple]" = queue.Queue()
    token = auth_token if auth_token is not None else (os.environ.get("RED_AI_BLENDER_TOKEN") or "")
    roots = list(allowed_roots) if allowed_roots else None

    def _pump():
        while not task_queue.empty():
            req, done_ev, box = task_queue.get_nowait()
            try:
                confirm = bool(req.get("confirm_destructive", False))
                raw_ops = req.get("operations")
                if raw_ops is None:
                    raw_ops = [{"action": req.get("action"), "params": req.get("params") or {}}]
                validated = validate_batch(raw_ops, allowed_roots=roots, confirm_destructive=confirm)
                results = [_exec_operation_in_blender(bpy, op) for op in validated]
                box["response"] = {"ok": True, "results": results, "result": results[-1] if results else None}
            except Exception as exc:
                box["response"] = {"ok": False, "error": str(exc), "trace": traceback.format_exc()[-1200:]}
            finally:
                done_ev.set()
        return 0.05

    if not bpy.app.background and not bpy.app.timers.is_registered(_pump):
        bpy.app.timers.register(_pump, persistent=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port)))
    srv.listen(8)

    stop_event = threading.Event()

    def _handle(conn: socket.socket):
        with conn:
            data = b""
            while not data.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
                if len(data) > 4 * 1024 * 1024:
                    conn.sendall(b'{"ok":false,"error":"Payload exceeds 4 MB limit"}\n')
                    return
            if not data:
                return
            try:
                req = json.loads(data.decode("utf-8").strip())
            except Exception as exc:
                conn.sendall((json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}) + "\n").encode("utf-8"))
                return
            if token:
                supplied = str(req.get("token", ""))
                if not hmac.compare_digest(token, supplied):
                    conn.sendall(b'{"ok":false,"error":"Unauthorized bridge token"}\n')
                    return
            done = threading.Event()
            box: Dict[str, Any] = {}
            task_queue.put((req, done, box))
            done.wait(timeout=180.0)
            resp = box.get("response", {"ok": False, "error": "Blender execution timed out"})
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def _accept_loop():
        srv.settimeout(0.5)
        print(f"[RED AI Live Bridge] Listening on {host}:{port} (Blender {bpy.app.version_string})", flush=True)
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_handle, args=(conn,), daemon=True).start()

    threading.Thread(target=_accept_loop, daemon=True).start()

    def stop():
        stop_event.set()
        try:
            srv.close()
        except OSError:
            pass
        if not bpy.app.background:
            try:
                if bpy.app.timers.is_registered(_pump):
                    bpy.app.timers.unregister(_pump)
            except Exception:
                pass

    return _pump, stop


# ---------------------------------------------------------------------------
# Blender Add-on UI Registration (Sidebar > RED AI)
# ---------------------------------------------------------------------------

_ACTIVE_BRIDGE = {"stop": None, "port": 9876}


def register():
    import bpy

    class REDAI_OT_StartBridge(bpy.types.Operator):
        bl_idname = "wm.red_ai_bridge_start"
        bl_label = "Start RED AI Bridge"
        bl_description = "Listen on 127.0.0.1 for live commands from RED AI"

        def execute(self, context):
            if _ACTIVE_BRIDGE["stop"] is not None:
                self.report({"INFO"}, f"RED AI Bridge already running on 127.0.0.1:{_ACTIVE_BRIDGE['port']}")
                return {"FINISHED"}
            port = int(os.environ.get("RED_AI_BLENDER_PORT", "9876"))
            _, stopper = start_bridge_server(host="127.0.0.1", port=port)
            _ACTIVE_BRIDGE["stop"] = stopper
            _ACTIVE_BRIDGE["port"] = port
            self.report({"INFO"}, f"RED AI Bridge started on 127.0.0.1:{port}")
            return {"FINISHED"}

    class REDAI_OT_StopBridge(bpy.types.Operator):
        bl_idname = "wm.red_ai_bridge_stop"
        bl_label = "Stop RED AI Bridge"

        def execute(self, context):
            if _ACTIVE_BRIDGE["stop"] is not None:
                _ACTIVE_BRIDGE["stop"]()
                _ACTIVE_BRIDGE["stop"] = None
            self.report({"INFO"}, "RED AI Bridge stopped")
            return {"FINISHED"}

    class REDAI_PT_LivePanel(bpy.types.Panel):
        bl_label = "RED AI Live Bridge"
        bl_idname = "VIEW3D_PT_red_ai_live"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "RED AI"

        def draw(self, context):
            layout = self.layout
            running = _ACTIVE_BRIDGE["stop"] is not None
            layout.label(text=f"Status: {'Listening 127.0.0.1:' + str(_ACTIVE_BRIDGE['port']) if running else 'Stopped'}")
            row = layout.row(align=True)
            row.operator("wm.red_ai_bridge_start", text="Start" if not running else "Running")
            row.operator("wm.red_ai_bridge_stop", text="Stop")

    bpy.utils.register_class(REDAI_OT_StartBridge)
    bpy.utils.register_class(REDAI_OT_StopBridge)
    bpy.utils.register_class(REDAI_PT_LivePanel)


def unregister():
    import bpy

    if _ACTIVE_BRIDGE["stop"] is not None:
        _ACTIVE_BRIDGE["stop"]()
        _ACTIVE_BRIDGE["stop"] = None
    for name in ("VIEW3D_PT_red_ai_live", "REDAI_OT_StopBridge", "REDAI_OT_StartBridge"):
        cls = getattr(bpy.types, name, None)
        if cls is not None:
            bpy.utils.unregister_class(cls)


# ---------------------------------------------------------------------------
# Host-Side Client & Controller (runs outside Blender on CLI / Web Studio)
# ---------------------------------------------------------------------------

class LiveBlenderClient:
    """Loopback TCP JSON-line client for a live RED AI Blender Bridge session."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9876,
        timeout: float = 120.0,
        auth_token: Optional[str] = None,
        allowed_roots: Optional[Sequence[Path]] = None,
    ):
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("RED AI LiveBlenderClient only connects over loopback")
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.auth_token = auth_token if auth_token is not None else os.environ.get("RED_AI_BLENDER_TOKEN", "")
        self.allowed_roots = list(allowed_roots) if allowed_roots else None

    def send(
        self,
        operations: Sequence[Dict[str, Any]],
        *,
        confirm_destructive: bool = False,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        validated = validate_batch(
            operations,
            allowed_roots=self.allowed_roots,
            confirm_destructive=confirm_destructive,
        )
        payload: Dict[str, Any] = {
            "operations": [{"action": op["action"], "params": op["params"]} for op in validated],
            "confirm_destructive": confirm_destructive,
        }
        if self.auth_token:
            payload["token"] = self.auth_token
        raw = (json.dumps(payload) + "\n").encode("utf-8")

        try:
            with socket.create_connection((self.host, self.port), timeout=timeout or self.timeout) as sock:
                sock.settimeout(timeout or self.timeout)
                sock.sendall(raw)
                chunks: List[bytes] = []
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    if b"\n" in chunk:
                        break
        except OSError as exc:
            raise ConnectionError(
                f"Cannot reach Blender Live Bridge at {self.host}:{self.port} ({exc}). "
                f"Start Blender with: blender --python redai/blender_live.py"
            ) from exc

        text = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not text:
            raise RuntimeError("Empty response from Blender Live Bridge")
        resp = json.loads(text)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "Blender operation failed")
        return resp

    def ping(self) -> Dict[str, Any]:
        return self.send([{"action": "ping", "params": {}}], timeout=3.0)["result"]

    def is_connected(self) -> bool:
        try:
            self.ping()
            return True
        except Exception:
            return False

    def inspect_scene(self, audit: bool = False) -> Dict[str, Any]:
        return self.send([{"action": "inspect_live_scene", "params": {"audit": audit}}])["result"]["scene"]

    def inspect_addons(self) -> Dict[str, Any]:
        return self.send([{"action": "inspect_addons", "params": {}}])["result"]


def launch_live_blender(blender_exe: Path, *, port: int = 9876, background: bool = False) -> subprocess.Popen:
    """Launch Blender with user preferences preserved so Hard Ops and Boxcutter load."""
    exe = Path(blender_exe)
    if not exe.is_file():
        raise FileNotFoundError(f"Blender executable not found: {exe}")
    env = {**os.environ, "RED_AI_BLENDER_HOST": "127.0.0.1", "RED_AI_BLENDER_PORT": str(port)}
    cmd = [str(exe)]
    if background:
        cmd.append("--background")
    cmd.extend(["--python", str(Path(__file__).resolve())])
    return subprocess.Popen(cmd, env=env)


def execute_headless_batch(
    blender_exe: Path,
    operations: Sequence[Dict[str, Any]],
    *,
    confirm_destructive: bool = False,
    allowed_roots: Optional[Sequence[Path]] = None,
    use_user_addons: bool = True,
    timeout: int = 180,
) -> Dict[str, Any]:
    """Run validated operations once in headless Blender when no live GUI window is open."""
    validated = validate_batch(operations, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
    with tempfile.TemporaryDirectory(prefix="redai-live-") as tmp:
        tmp_dir = Path(tmp)
        ops_path = tmp_dir / "ops.json"
        out_path = tmp_dir / "out.json"
        ops_path.write_text(
            json.dumps({"operations": [{"action": o["action"], "params": o["params"]} for o in validated], "confirm_destructive": confirm_destructive}),
            encoding="utf-8",
        )
        cmd = [str(blender_exe), "--background"]
        if not use_user_addons:
            cmd.append("--factory-startup")
        cmd.extend(["--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--run-batch", str(ops_path), str(out_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if not out_path.is_file():
            raise RuntimeError(f"Blender headless batch produced no output (exit {proc.returncode}): {proc.stderr[-500:]}")
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "Blender batch failed")
        return data


if __name__ == "__main__":
    # Invoked inside Blender: either `-- --run-batch ops.json out.json` or live persistent bridge
    if "--" in sys.argv:
        tail = sys.argv[sys.argv.index("--") + 1:]
        if len(tail) == 3 and tail[0] == "--run-batch":
            import bpy

            req_file, res_file = Path(tail[1]), Path(tail[2])
            try:
                req = json.loads(req_file.read_text(encoding="utf-8"))
                validated = validate_batch(req.get("operations", []), confirm_destructive=bool(req.get("confirm_destructive", False)))
                results = [_exec_operation_in_blender(bpy, op) for op in validated]
                res_file.write_text(json.dumps({"ok": True, "results": results, "result": results[-1] if results else None}), encoding="utf-8")
            except Exception as exc:
                res_file.write_text(json.dumps({"ok": False, "error": str(exc), "trace": traceback.format_exc()[-1200:]}), encoding="utf-8")
                sys.exit(1)
            sys.exit(0)

    import bpy

    h = os.environ.get("RED_AI_BLENDER_HOST", "127.0.0.1")
    p = int(os.environ.get("RED_AI_BLENDER_PORT", "9876"))
    pump_fn, _stop_fn = start_bridge_server(host=h, port=p)
    if bpy.app.background:
        while True:
            pump_fn()
            time.sleep(0.05)
