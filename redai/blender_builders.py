"""Rich hard-surface assemblies, modifier stack ordering, procedural PBR, lighting, camera, rigging & animation helpers.

Runs inside Blender's Python runtime (`bpy`, `bmesh`, `mathutils`), extending
existing `redai` tools cleanly for live and background execution.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Shading & Modifier Stack Helpers (Clean Hard Ops / Boxcutter Ordering)
# ---------------------------------------------------------------------------

_MODIFIER_RANK = {
    "ARRAY": 10,
    "SOLIDIFY": 15,
    "MIRROR": 20,
    "SUBSURF": 25,
    "BOOLEAN": 40,
    "BEVEL": 70,
    "EDGE_SPLIT": 80,
    "WEIGHTED_NORMAL": 90,
}


def ensure_modifier_order(bpy, obj) -> List[str]:
    """Sort modifiers cleanly: Generators -> Boolean -> Bevel(Angle) -> WeightedNormal."""
    if obj is None or not getattr(obj, "modifiers", None):
        return []
    target_order = [m.name for m in sorted(obj.modifiers, key=lambda m: _MODIFIER_RANK.get(m.type, 50))]
    for dst_idx, name in enumerate(target_order):
        src_idx = next((i for i, m in enumerate(obj.modifiers) if m.name == name), dst_idx)
        if src_idx != dst_idx and hasattr(obj.modifiers, "move"):
            obj.modifiers.move(src_idx, dst_idx)
    return [m.name for m in obj.modifiers]


def apply_clean_shading(bpy, view3d_override, obj, smooth: bool = True, auto_smooth_deg: float = 35.0) -> None:
    if obj is None or obj.type != "MESH":
        return
    for poly in obj.data.polygons:
        poly.use_smooth = smooth
    if smooth:
        if hasattr(obj.data, "use_auto_smooth"):
            obj.data.use_auto_smooth = True
            obj.data.auto_smooth_angle = math.radians(auto_smooth_deg)
        elif hasattr(bpy.ops.object, "shade_smooth_by_angle"):
            try:
                bpy.context.view_layer.objects.active = obj
                with view3d_override(bpy):
                    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(auto_smooth_deg))
            except Exception:
                pass


def add_finishing_bevel(bpy, view3d_override, obj, width: float = 0.015, segments: int = 3) -> None:
    """Apply Hard Ops-style angle-limited Bevel + Weighted Normal at the end of stack."""
    if obj is None or obj.type != "MESH":
        return
    bev = obj.modifiers.get("RED_Bevel") or obj.modifiers.get("Bevel") or obj.modifiers.new(name="RED_Bevel", type="BEVEL")
    bev.width = max(0.0005, float(width))
    bev.segments = max(1, int(segments))
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(30.0)
    bev.harden_normals = True
    if hasattr(bev, "use_clamp_overlap"):
        bev.use_clamp_overlap = True
    miter_prop = bev.bl_rna.properties.get("miter_outer")
    if miter_prop and "MITER_ARC" in {i.identifier for i in miter_prop.enum_items}:
        bev.miter_outer = "MITER_ARC"

    wn = obj.modifiers.get("WeightedNormal") or obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
    wn.keep_sharp = True
    apply_clean_shading(bpy, view3d_override, obj, smooth=True, auto_smooth_deg=35.0)
    ensure_modifier_order(bpy, obj)


def world_bounds(bpy, obj) -> Tuple[Any, Any, Any, Any]:
    """Return (min_vec, max_vec, center_vec, dims_vec) for one object in world coordinates."""
    from mathutils import Vector

    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    xs, ys, zs = [p.x for p in pts], [p.y for p in pts], [p.z for p in pts]
    lo = Vector((min(xs), min(ys), min(zs)))
    hi = Vector((max(xs), max(ys), max(zs)))
    center = (lo + hi) * 0.5
    dims = hi - lo
    return lo, hi, center, dims


def scene_bounds(bpy) -> Tuple[Any, Any, Any, float]:
    """Return (min_vec, max_vec, center_vec, diagonal) across all scene meshes."""
    from mathutils import Vector

    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_viewport and o.display_type != "WIRE"]
    if not meshes:
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        return Vector((-1, -1, 0)), Vector((1, 1, 2)), Vector((0, 0, 1)), 2.8
    pts = [ob.matrix_world @ Vector(c) for ob in meshes for c in ob.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (lo + hi) * 0.5
    diag = max((hi - lo).length, 0.25)
    return lo, hi, center, diag


def compute_cutter_transform(bpy, target, params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute proportional cutter placement from target world bounds when unspecified."""
    lo, hi, c, d = world_bounds(bpy, target)
    dx, dy, dz = max(d.x, 0.05), max(d.y, 0.05), max(d.z, 0.05)
    side = params.get("side", "auto")
    if side == "auto":
        side = "top"

    defaults = {
        "top":     ([c.x, c.y, hi.z], [dx * 0.44, dy * 0.44, dz * 0.28], "Z"),
        "bottom":  ([c.x, c.y, lo.z], [dx * 0.44, dy * 0.44, dz * 0.28], "Z"),
        "front":   ([c.x, lo.y, c.z], [dx * 0.46, dz * 0.42, dy * 0.28], "Y"),
        "back":    ([c.x, hi.y, c.z], [dx * 0.46, dz * 0.42, dy * 0.28], "Y"),
        "left":    ([lo.x, c.y, c.z], [dy * 0.46, dz * 0.42, dx * 0.28], "X"),
        "right":   ([hi.x, c.y, c.z], [dy * 0.46, dz * 0.42, dx * 0.28], "X"),
        "through": ([c.x, c.y, c.z], [dx * 0.42, dy * 0.42, dz * 1.25], "Z"),
    }
    def_center, def_size, def_axis = defaults.get(side, defaults["top"])
    axis = params.get("axis") or def_axis
    center = list(params["center"]) if "center" in params else def_center
    size = list(params["size"]) if "size" in params else def_size
    if "depth" in params:
        size[2] = float(params["depth"])
    return {"center": center, "size": size, "axis": axis, "side": side}


# ---------------------------------------------------------------------------
# Procedural Shader Nodes (Principled BSDF)
# ---------------------------------------------------------------------------

def _set_bsdf(bsdf, names: Sequence[str], value: Any) -> None:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return


_MATERIAL_SPECS = {
    "brushed_steel":   ((0.62, 0.65, 0.69, 1.0), 0.95, 0.28, "wave"),
    "gunmetal":        ((0.18, 0.20, 0.23, 1.0), 0.92, 0.34, "noise"),
    "titanium":        ((0.46, 0.48, 0.52, 1.0), 0.96, 0.25, "wave"),
    "chrome":          ((0.88, 0.90, 0.94, 1.0), 1.00, 0.06, "clean"),
    "painted_armor":   ((0.20, 0.24, 0.28, 1.0), 0.22, 0.38, "noise"),
    "weathered_metal": ((0.30, 0.32, 0.34, 1.0), 0.85, 0.42, "voronoi"),
    "carbon_fiber":    ((0.06, 0.06, 0.07, 1.0), 0.35, 0.26, "checker"),
    "matte_plastic":   ((0.14, 0.15, 0.17, 1.0), 0.00, 0.55, "noise"),
    "rubber":          ((0.04, 0.04, 0.05, 1.0), 0.00, 0.78, "noise"),
    "oak_wood":        ((0.36, 0.21, 0.10, 1.0), 0.00, 0.52, "wave"),
    "concrete":        ((0.38, 0.39, 0.38, 1.0), 0.00, 0.82, "voronoi"),
    "scifi_emissive":  ((0.92, 0.16, 0.18, 1.0), 0.00, 0.15, "emissive"),
    "glass":           ((0.76, 0.88, 0.96, 1.0), 0.00, 0.05, "glass"),
}


def create_procedural_material(
    bpy,
    preset: str = "brushed_steel",
    *,
    name: Optional[str] = None,
    base_color: Optional[Sequence[float]] = None,
    metallic: Optional[float] = None,
    roughness: Optional[float] = None,
    wear: float = 0.25,
    scale: float = 5.0,
    emission_strength: float = 4.0,
):
    """Build a multi-node procedural PBR material inside Blender."""
    spec_color, spec_metal, spec_rough, pattern = _MATERIAL_SPECS.get(preset, _MATERIAL_SPECS["brushed_steel"])
    col = tuple(base_color[:4]) if base_color else spec_color
    metal = spec_metal if metallic is None else metallic
    rough = spec_rough if roughness is None else roughness
    mat_name = name or f"RED_{preset.title()}"

    mat = bpy.data.materials.new(mat_name)
    mat.diffuse_color = col
    mat.use_nodes = True
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    bsdf = nodes.get("Principled BSDF")
    _set_bsdf(bsdf, ["Base Color"], col)
    _set_bsdf(bsdf, ["Metallic"], metal)
    _set_bsdf(bsdf, ["Roughness"], rough)

    if pattern == "emissive":
        _set_bsdf(bsdf, ["Emission Color", "Emission"], col)
        _set_bsdf(bsdf, ["Emission Strength"], emission_strength)
        return mat

    if pattern == "glass":
        _set_bsdf(bsdf, ["Transmission Weight", "Transmission"], 0.92)
        _set_bsdf(bsdf, ["IOR"], 1.48)
        return mat

    if pattern == "clean":
        return mat

    coord = nodes.new("ShaderNodeTexCoord")
    coord.location = (-950, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-760, 0)
    mapping.inputs["Scale"].default_value = (scale, scale * (8.0 if pattern == "wave" else 1.0), scale)
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])

    if pattern == "wave":
        tex = nodes.new("ShaderNodeTexWave")
        tex.wave_type = "BANDS"
        tex.inputs["Scale"].default_value = 3.5
        tex.inputs["Distortion"].default_value = 2.0 + wear * 3.0
        tex.inputs["Detail"].default_value = 6.0
        factor_out = tex.outputs["Fac"]
    elif pattern == "voronoi":
        tex = nodes.new("ShaderNodeTexVoronoi")
        tex.inputs["Scale"].default_value = 6.0
        factor_out = tex.outputs["Distance"]
    elif pattern == "checker":
        tex = nodes.new("ShaderNodeTexChecker")
        tex.inputs["Scale"].default_value = 18.0
        tex.inputs["Color1"].default_value = col
        tex.inputs["Color2"].default_value = (col[0] * 1.7 + 0.04, col[1] * 1.7 + 0.04, col[2] * 1.7 + 0.05, 1.0)
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        factor_out = tex.outputs["Fac"]
    else:
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 4.5
        tex.inputs["Detail"].default_value = 8.0
        tex.inputs["Roughness"].default_value = 0.65
        factor_out = tex.outputs["Fac"]

    tex.location = (-540, 0)
    links.new(mapping.outputs["Vector"], tex.inputs["Vector"])

    if pattern != "checker":
        mix_col = nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.location = (-280, 180)
        mix_col.inputs["Factor"].default_value = min(0.65, 0.15 + wear * 0.45)
        mix_col.inputs[6].default_value = col
        mix_col.inputs[7].default_value = (max(0.0, col[0] * 0.72), max(0.0, col[1] * 0.72), max(0.0, col[2] * 0.72), 1.0)
        links.new(factor_out, mix_col.inputs["Factor"])
        links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (-300, -40)
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (max(0.02, rough - 0.12), max(0.02, rough - 0.12), max(0.02, rough - 0.12), 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    lo_r = min(0.98, rough + 0.18 * (0.5 + wear))
    ramp.color_ramp.elements[1].color = (lo_r, lo_r, lo_r, 1.0)
    links.new(factor_out, ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])

    bump = nodes.new("ShaderNodeBump")
    bump.location = (-200, -260)
    bump.inputs["Strength"].default_value = 0.04 + wear * 0.09
    bump.inputs["Distance"].default_value = 0.012
    links.new(factor_out, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def assign_material_to_mesh(bpy, view3d_override, obj, mat, selection_only: bool = False) -> None:
    if obj is None or obj.type != "MESH":
        raise ValueError("Material assignment requires a MESH object")
    if not selection_only or not obj.data.materials:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for face in obj.data.polygons:
            face.material_index = 0
        return
    obj.data.materials.append(mat)
    slot_idx = len(obj.data.materials) - 1
    was_edit = (obj.mode == "EDIT")
    if was_edit:
        with view3d_override(bpy):
            bpy.ops.object.mode_set(mode="OBJECT")
    assigned = 0
    for face in obj.data.polygons:
        if face.select:
            face.material_index = slot_idx
            assigned += 1
    if assigned == 0:
        for face in obj.data.polygons:
            face.material_index = slot_idx
    if was_edit:
        with view3d_override(bpy):
            bpy.ops.object.mode_set(mode="EDIT")


# ---------------------------------------------------------------------------
# Multi-Part Detailed Assemblies
# ---------------------------------------------------------------------------

def _link_collection(bpy, coll_name: str, obj) -> None:
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)
    if obj.name not in coll.objects:
        coll.objects.link(obj)
    for c in list(obj.users_collection):
        if c != coll:
            c.objects.unlink(c.objects.get(obj.name) or obj)


def _new_part_box(bpy, view3d_override, name: str, center, size, mat, coll: str, parent=None, bevel: float = 0.015, rot_deg=(0, 0, 0)):
    with view3d_override(bpy):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(center))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = tuple(size)
    with view3d_override(bpy):
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj.data.materials.append(mat)
    if bevel > 0:
        add_finishing_bevel(bpy, view3d_override, obj, width=min(bevel, min(size) * 0.2), segments=2)
    else:
        apply_clean_shading(bpy, view3d_override, obj, smooth=True)
    _link_collection(bpy, coll, obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _new_part_cyl(bpy, view3d_override, name: str, center, radius: float, depth: float, mat, coll: str, parent=None, axis: str = "Z", segs: int = 28, bevel: float = 0.008):
    with view3d_override(bpy):
        bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=radius, depth=depth, location=tuple(center))
    obj = bpy.context.active_object
    obj.name = name
    if axis == "X":
        obj.rotation_euler = (0.0, math.pi / 2.0, 0.0)
    elif axis == "Y":
        obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    obj.data.materials.append(mat)
    if bevel > 0:
        add_finishing_bevel(bpy, view3d_override, obj, width=min(bevel, radius * 0.2), segments=2)
    else:
        apply_clean_shading(bpy, view3d_override, obj, smooth=True)
    _link_collection(bpy, coll, obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _cut_bool(bpy, view3d_override, target, cutter, coll_cutters: str, apply_it: bool = False):
    cutter.display_type = "WIRE"
    cutter.hide_render = True
    _link_collection(bpy, coll_cutters, cutter)
    mod = target.modifiers.new(name=f"Cut_{cutter.name}", type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter
    ensure_modifier_order(bpy, target)
    if apply_it:
        bpy.context.view_layer.objects.active = target
        with view3d_override(bpy):
            bpy.ops.object.modifier_apply(modifier=mod.name)


def build_assembly_in_blender(bpy, view3d_override, params: Dict[str, Any]) -> Dict[str, Any]:
    """Build detailed multi-part hard-surface Blender assemblies."""
    import bmesh

    preset = params["preset"]
    base_name = params.get("name") or preset.title().replace("_", "")
    coll = f"RED_{base_name}"
    cut_coll = f"{coll}_Cutters"
    sx, sy, sz = params["proportions"]
    sc = params["scale"]
    prim_col = tuple(params["primary_color"])
    acc_col = tuple(params["accent_color"])

    m_body = create_procedural_material(bpy, "painted_armor", name=f"{base_name}_Armor", base_color=prim_col, wear=0.3)
    m_frame = create_procedural_material(bpy, "gunmetal", name=f"{base_name}_Frame", wear=0.25)
    m_metal = create_procedural_material(bpy, "brushed_steel", name=f"{base_name}_Steel", wear=0.2)
    m_accent = create_procedural_material(bpy, "painted_armor", name=f"{base_name}_Accent", base_color=acc_col, metallic=0.45, roughness=0.28)
    m_glow = create_procedural_material(bpy, "scifi_emissive", name=f"{base_name}_Glow", base_color=acc_col, emission_strength=5.0)
    m_glass = create_procedural_material(bpy, "glass", name=f"{base_name}_Glass")

    with view3d_override(bpy):
        bpy.ops.object.empty_add(type="PLAIN_AXES", radius=0.4, location=tuple(params["location"]))
    root = bpy.context.active_object
    root.name = f"{base_name}_Root"
    _link_collection(bpy, coll, root)
    parts: List[Any] = []

    if preset in {"sci_fi_crate", "kitbash_prop"}:
        w, d, h = 1.6 * sx, 1.15 * sy, 1.0 * sz
        hull = _new_part_box(bpy, view3d_override, f"{base_name}_Hull", (0, 0, h * 0.5), (w, d, h), m_body, coll, root, bevel=0.04)
        # Inset + extrude top lid panel in Edit Mode
        bpy.context.view_layer.objects.active = hull
        with view3d_override(bpy):
            bpy.ops.object.mode_set(mode="EDIT")
            bm = bmesh.from_edit_mesh(hull.data)
            for f in [*bm.faces, *bm.edges, *bm.verts]:
                f.select = False
            for f in bm.faces:
                if f.normal.z > 0.7:
                    f.select = True
            bmesh.update_edit_mesh(hull.data)
            bpy.ops.mesh.inset(thickness=0.09, depth=0.0)
            bpy.ops.mesh.extrude_region_shrink_fatten(TRANSFORM_OT_shrink_fatten={"value": 0.05})
            bpy.ops.object.mode_set(mode="OBJECT")
        # Boxcutter side cooling slots (arrayed!)
        vent = _new_part_box(bpy, view3d_override, f"{base_name}_VentCutter", (0, -0.35 * d, h * 0.52), (w * 1.12, 0.07, h * 0.36), m_frame, cut_coll, root, bevel=0.0)
        arr = vent.modifiers.new(name="VentArr", type="ARRAY")
        arr.count = 4
        arr.relative_offset_displace = (0.0, 2.2, 0.0)
        _cut_bool(bpy, view3d_override, hull, vent, cut_coll)
        add_finishing_bevel(bpy, view3d_override, hull, width=0.025, segments=3)
        parts.append(hull)
        # Corner armor brackets + front latch + side handles + LED strip
        for ix in (-1, 1):
            for iy in (-1, 1):
                parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Bracket_{ix}_{iy}", (ix * w * 0.48, iy * d * 0.48, h * 0.5), (0.16 * sx, 0.16 * sy, h * 0.96), m_frame, coll, root, bevel=0.015))
            parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Handle_{ix}", (ix * w * 0.52, 0, h * 0.55), 0.035, d * 0.45, m_metal, coll, root, axis="Y"))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Latch", (0, -d * 0.51, h * 0.65), (0.36 * sx, 0.08, 0.22 * sz), m_accent, coll, root, bevel=0.015))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_StatusLED", (0, -d * 0.515, h * 0.85), (0.48 * sx, 0.03, 0.04), m_glow, coll, root, bevel=0.005))

    elif preset in {"military_vehicle", "tank"}:
        # Sloped armored tank/IFV hull via bmesh
        hull = _new_part_box(bpy, view3d_override, f"{base_name}_Hull", (0, 0, 0.55), (2.1 * sx, 3.6 * sy, 0.72), m_body, coll, root, bevel=0.0)
        bpy.context.view_layer.objects.active = hull
        with view3d_override(bpy):
            bpy.ops.object.mode_set(mode="EDIT")
            bm = bmesh.from_edit_mesh(hull.data)
            for v in bm.verts:
                if v.co.y < -0.5 and v.co.z > 0:
                    v.co.y += 0.45 * sy
                if v.co.z > 0:
                    v.co.x *= 0.86
            bmesh.update_edit_mesh(hull.data)
            bpy.ops.object.mode_set(mode="OBJECT")
        add_finishing_bevel(bpy, view3d_override, hull, width=0.04, segments=3)
        parts.append(hull)
        # Turret ring + sloped turret + barrel + muzzle + optic
        parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_TurretRing", (0, -0.15, 0.96), 0.72 * sx, 0.14, m_frame, coll, root, axis="Z"))
        turret = _new_part_box(bpy, view3d_override, f"{base_name}_Turret", (0, -0.15, 1.24), (1.35 * sx, 1.65 * sy, 0.48), m_body, coll, root, bevel=0.04)
        hatch = _new_part_cyl(bpy, view3d_override, f"{base_name}_HatchCut", (0.28, 0.1, 1.5), 0.24, 0.16, m_frame, cut_coll, root, axis="Z")
        _cut_bool(bpy, view3d_override, turret, hatch, cut_coll)
        add_finishing_bevel(bpy, view3d_override, turret, width=0.025, segments=3)
        parts.append(turret)
        parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Cannon", (0, -1.95 * sy, 1.24), 0.085, 2.2 * sy, m_metal, coll, root, axis="Y"))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Muzzle", (0, -3.05 * sy, 1.24), (0.24, 0.34, 0.22), m_frame, coll, root, bevel=0.02))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Optic", (-0.36, -0.95 * sy, 1.38), (0.22, 0.16, 0.14), m_glow, coll, root, bevel=0.01))
        # Armored skirts + 6 heavy road wheels
        for s in (-1, 1):
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Skirt_{s}", (s * 1.12 * sx, 0, 0.48), (0.14, 3.55 * sy, 0.42), m_accent, coll, root, bevel=0.02))
            for wy in (-1.2, -0.4, 0.4, 1.2):
                parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Wheel_{s}_{wy}", (s * 0.98 * sx, wy * sy, 0.32), 0.32, 0.26, m_frame, coll, root, axis="X"))

    elif preset in {"turret", "weapon"}:
        if preset == "turret":
            parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Base", (0, 0, 0.18), 0.95, 0.36, m_frame, coll, root, axis="Z"))
            body = _new_part_box(bpy, view3d_override, f"{base_name}_Head", (0, 0, 0.72), (1.1 * sx, 1.25 * sy, 0.62), m_body, coll, root, bevel=0.035)
            parts.append(body)
            for s in (-0.3, 0.3):
                parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Barrel_{s}", (s, -0.95, 0.75), 0.09, 1.4, m_metal, coll, root, axis="Y"))
                parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Shroud_{s}", (s, -0.58, 0.75), (0.24, 0.58, 0.24), m_accent, coll, root, bevel=0.015))
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Sensor", (0, -0.64, 0.88), (0.34, 0.08, 0.12), m_glow, coll, root, bevel=0.008))
        else:
            rec = _new_part_box(bpy, view3d_override, f"{base_name}_Receiver", (0, 0, 0.5), (0.22, 1.55 * sx, 0.34), m_body, coll, root, bevel=0.02)
            slot = _new_part_box(bpy, view3d_override, f"{base_name}_VentCutter", (0, -0.35, 0.58), (0.28, 0.06, 0.08), m_frame, cut_coll, root, bevel=0.0)
            arr = slot.modifiers.new(name="VentArr", type="ARRAY")
            arr.count = 5
            arr.relative_offset_displace = (0.0, 1.8, 0.0)
            _cut_bool(bpy, view3d_override, rec, slot, cut_coll)
            add_finishing_bevel(bpy, view3d_override, rec, width=0.012, segments=2)
            parts.append(rec)
            parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Barrel", (0, -1.15, 0.55), 0.045, 0.95, m_metal, coll, root, axis="Y"))
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Stock", (0, 0.95, 0.42), (0.16, 0.62, 0.36), m_frame, coll, root, bevel=0.02))
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Grip", (0, 0.35, 0.22), (0.14, 0.20, 0.42), m_frame, coll, root, bevel=0.015, rot_deg=(18, 0, 0)))
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Core", (0, -0.05, 0.52), (0.235, 0.48, 0.06), m_glow, coll, root, bevel=0.005))

    elif preset in {"drone", "spaceship"}:
        w = 1.4 if preset == "drone" else 2.2
        hull = _new_part_box(bpy, view3d_override, f"{base_name}_Fuselage", (0, 0, 0.45), (0.9 * sx, 2.1 * sy, 0.42), m_body, coll, root, bevel=0.04)
        parts.append(hull)
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Canopy", (0, -0.45 * sy, 0.66), (0.62 * sx, 0.88 * sy, 0.26), m_glass, coll, root, bevel=0.04))
        for s in (-1, 1):
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Wing_{s}", (s * 1.15 * w, 0.15, 0.44), (1.3 * w, 0.65, 0.08), m_accent, coll, root, bevel=0.015, rot_deg=(0, s * -6, s * 14)))
            parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Engine_{s}", (s * 0.72 * w, 0.75, 0.44), 0.22, 0.78, m_frame, coll, root, axis="Y"))
            parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Thruster_{s}", (s * 0.72 * w, 1.16, 0.44), 0.16, 0.06, m_glow, coll, root, axis="Y"))

    elif preset == "console":
        hull = _new_part_box(bpy, view3d_override, f"{base_name}_Stand", (0, 0, 0.52), (1.5 * sx, 0.72 * sy, 1.04), m_frame, coll, root, bevel=0.025)
        parts.append(hull)
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Desk", (0, -0.22, 0.92), (1.58 * sx, 0.55, 0.12), m_body, coll, root, bevel=0.02, rot_deg=(12, 0, 0)))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Hood", (0, 0.12, 1.38), (1.42 * sx, 0.42, 0.72), m_body, coll, root, bevel=0.025, rot_deg=(-14, 0, 0)))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Screen", (0, -0.05, 1.38), (1.24 * sx, 0.05, 0.56), m_glow, coll, root, bevel=0.008, rot_deg=(-14, 0, 0)))

    elif preset == "building":
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Plinth", (0, 0, 0.15), (3.8 * sx, 3.2 * sy, 0.30), m_frame, coll, root, bevel=0.03))
        main_b = _new_part_box(bpy, view3d_override, f"{base_name}_Structure", (0, 0, 1.55), (3.2 * sx, 2.6 * sy, 2.5 * sz), m_body, coll, root, bevel=0.04)
        win = _new_part_box(bpy, view3d_override, f"{base_name}_WindowCut", (-0.9 * sx, -1.2 * sy, 1.7), (0.65, 0.65, 0.85), m_frame, cut_coll, root, bevel=0.0)
        arr = win.modifiers.new(name="WinArr", type="ARRAY")
        arr.count = 3
        arr.relative_offset_displace = (1.4, 0.0, 0.0)
        _cut_bool(bpy, view3d_override, main_b, win, cut_coll)
        add_finishing_bevel(bpy, view3d_override, main_b, width=0.025, segments=2)
        parts.append(main_b)
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_RoofCap", (0, 0, 2.86 * sz), (3.4 * sx, 2.8 * sy, 0.22), m_frame, coll, root, bevel=0.02))
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_NeonSign", (0, -1.32 * sy, 2.45 * sz), (1.8 * sx, 0.08, 0.14), m_glow, coll, root, bevel=0.01))

    elif preset == "barrel":
        parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Body", (0, 0, 0.72), 0.48 * sx, 1.44 * sz, m_accent, coll, root, axis="Z", segs=36, bevel=0.02))
        for rz in (0.42, 1.02):
            parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Rib_{rz}", (0, 0, rz), 0.505 * sx, 0.08, m_frame, coll, root, axis="Z", segs=36, bevel=0.01))
        parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Cap", (0.2, 0.1, 1.45 * sz), 0.06, 0.05, m_metal, coll, root, axis="Z"))

    elif preset == "sword":
        blade = _new_part_box(bpy, view3d_override, f"{base_name}_Blade", (0, 0, 1.05), (0.16, 0.04, 1.55), m_metal, coll, root, bevel=0.005)
        parts.append(blade)
        parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Guard", (0, 0, 0.28), (0.56, 0.12, 0.08), m_accent, coll, root, bevel=0.015))
        parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Grip", (0, 0, 0.06), 0.04, 0.36, m_frame, coll, root, axis="Z"))
        parts.append(_new_part_cyl(bpy, view3d_override, f"{base_name}_Pommel", (0, 0, -0.14), 0.075, 0.10, m_accent, coll, root, axis="Z"))

    else:  # table / chair
        w, d, h = (1.1, 1.0, 0.95) if preset == "chair" else (2.2 * sx, 1.15 * sy, 0.85 * sz)
        top = _new_part_box(bpy, view3d_override, f"{base_name}_Top", (0, 0, h), (w, d, 0.10), m_body, coll, root, bevel=0.02)
        parts.append(top)
        for lx in (-1, 1):
            for ly in (-1, 1):
                parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Leg_{lx}_{ly}", (lx * (w * 0.44), ly * (d * 0.42), h * 0.5), (0.08, 0.08, h), m_frame, coll, root, bevel=0.01))
        if preset == "chair":
            parts.append(_new_part_box(bpy, view3d_override, f"{base_name}_Back", (0, d * 0.44, h + 0.45), (w, 0.10, 0.72), m_accent, coll, root, bevel=0.02))

    root.scale = (sc, sc, sc)
    bpy.context.view_layer.update()
    primary_mesh = parts[0] if parts else root
    bpy.context.view_layer.objects.active = primary_mesh
    return {
        "action": "build_assembly",
        "preset": preset,
        "root": root.name,
        "primary_object": primary_mesh.name,
        "collection": coll,
        "parts_created": [p.name for p in parts],
    }


# ---------------------------------------------------------------------------
# Reference Image Plane, Lighting, Camera, Render, Rigging & Animation
# ---------------------------------------------------------------------------

def place_reference_image(bpy, view3d_override, p: Dict[str, Any]) -> Dict[str, Any]:
    fp = str(Path(p["filepath"]).resolve())
    img = bpy.data.images.load(fp, check_existing=True)
    with view3d_override(bpy):
        bpy.ops.object.empty_add(type="IMAGE", location=tuple(p["offset"]))
    emp = bpy.context.active_object
    emp.name = p.get("name") or f"Ref_{p['view']}"
    emp.data = img
    emp.empty_display_size = p["size"]
    emp.use_empty_image_alpha = True
    emp.color = (1.0, 1.0, 1.0, p["opacity"])
    rot_map = {
        "FRONT": (math.pi / 2.0, 0.0, 0.0),
        "BACK": (math.pi / 2.0, 0.0, math.pi),
        "RIGHT": (math.pi / 2.0, 0.0, math.pi / 2.0),
        "LEFT": (math.pi / 2.0, 0.0, -math.pi / 2.0),
        "TOP": (0.0, 0.0, 0.0),
    }
    emp.rotation_euler = rot_map[p["view"]]
    _link_collection(bpy, "RED_References", emp)
    return {"action": "reference_image", "object": emp.name, "view": p["view"], "filepath": fp}


def setup_lighting_in_blender(bpy, view3d_override, p: Dict[str, Any]) -> Dict[str, Any]:
    from mathutils import Vector

    style = p["style"]
    intensity = p["intensity"]
    _, _, center, diag = scene_bounds(bpy)
    coll = "RED_Lighting"
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT" and obj.name.startswith("RED_Light_"):
            bpy.data.objects.remove(obj, do_unlink=True)

    styles = {
        "studio_3point":       [(center + Vector((-diag * 1.1, -diag * 1.3, diag * 1.4)), (1.0, 0.95, 0.90), 160.0),
                                (center + Vector((diag * 1.2, -diag * 0.7, diag * 0.6)), (0.72, 0.85, 1.0), 75.0),
                                (center + Vector((0.0, diag * 1.4, diag * 1.1)), (0.85, 0.92, 1.0), 190.0)],
        "cyberpunk_red_blue":  [(center + Vector((-diag * 1.2, -diag * 0.9, diag * 0.9)), (1.0, 0.16, 0.22), 185.0),
                                (center + Vector((diag * 1.2, -diag * 0.9, diag * 0.8)), (0.14, 0.45, 1.0), 175.0),
                                (center + Vector((0.0, diag * 1.3, diag * 1.2)), (0.92, 0.95, 1.0), 120.0)],
        "dramatic_rim":        [(center + Vector((-diag * 0.8, -diag * 1.4, diag * 1.5)), (1.0, 0.92, 0.84), 210.0),
                                (center + Vector((0.2, diag * 1.5, diag * 0.9)), (1.0, 0.35, 0.30), 260.0)],
        "daylight_sun":        [(center + Vector((-diag, -diag, diag * 1.8)), (1.0, 0.96, 0.88), 4.0)],
        "moody_dark":          [(center + Vector((diag * 0.9, -diag * 1.2, diag * 1.2)), (0.76, 0.84, 1.0), 110.0),
                                (center + Vector((-diag * 1.1, diag * 1.1, diag * 0.7)), (1.0, 0.24, 0.24), 95.0)],
    }
    created = []
    for idx, (loc, color, power) in enumerate(styles[style]):
        ltype = "SUN" if style == "daylight_sun" and idx == 0 else "AREA"
        with view3d_override(bpy):
            bpy.ops.object.light_add(type=ltype, location=tuple(loc))
        lamp = bpy.context.active_object
        lamp.name = f"RED_Light_{style}_{idx+1}"
        lamp.data.color = color
        lamp.data.energy = power * intensity * (1.0 if ltype == "SUN" else (diag * 0.55) ** 2)
        if ltype == "AREA":
            lamp.data.size = diag * 0.65
        lamp.rotation_euler = (center - lamp.location).to_track_quat("-Z", "Y").to_euler()
        _link_collection(bpy, coll, lamp)
        created.append(lamp.name)

    world = bpy.context.scene.world or bpy.data.worlds.new("RED_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg_col = (0.015, 0.017, 0.024, 1.0) if style != "daylight_sun" else (0.16, 0.22, 0.30, 1.0)
        bg.inputs[0].default_value = bg_col
        bg.inputs[1].default_value = p["world_strength"]
    return {"action": "setup_lighting", "style": style, "lights": created}


def setup_camera_in_blender(bpy, view3d_override, p: Dict[str, Any]) -> Dict[str, Any]:
    from mathutils import Vector

    _, _, center, diag = scene_bounds(bpy)
    dist = diag * p["distance_scale"]
    offsets = {
        "hero_3quarter": Vector((0.75 * dist, -1.05 * dist, 0.52 * dist)),
        "front":         Vector((0.0, -1.3 * dist, 0.1 * dist)),
        "side":          Vector((1.3 * dist, 0.0, 0.1 * dist)),
        "top":           Vector((0.0, -0.05 * dist, 1.45 * dist)),
        "low_angle":     Vector((0.7 * dist, -1.0 * dist, -0.15 * dist)),
    }
    cam_pos = center + offsets[p["view"]]
    tgt = bpy.data.objects.get("RED_AI_CamTarget")
    if tgt is None:
        with view3d_override(bpy):
            bpy.ops.object.empty_add(type="PLAIN_AXES", radius=0.2, location=tuple(center))
        tgt = bpy.context.active_object
        tgt.name = "RED_AI_CamTarget"
    else:
        tgt.location = tuple(center)

    cam = bpy.data.objects.get(p["name"])
    if cam is None or cam.type != "CAMERA":
        with view3d_override(bpy):
            bpy.ops.object.camera_add(location=tuple(cam_pos))
        cam = bpy.context.active_object
        cam.name = p["name"]
    else:
        cam.location = tuple(cam_pos)
    cam.data.lens = p["lens_mm"]
    cam.data.clip_end = max(100.0, diag * 20.0)
    track = next((c for c in cam.constraints if c.type == "TRACK_TO"), None) or cam.constraints.new(type="TRACK_TO")
    track.target = tgt
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    bpy.context.scene.camera = cam
    _link_collection(bpy, "RED_Camera", cam)
    _link_collection(bpy, "RED_Camera", tgt)
    return {"action": "setup_camera", "camera": cam.name, "view": p["view"], "lens_mm": p["lens_mm"]}


def render_scene_in_blender(bpy, view3d_override, p: Dict[str, Any]) -> Dict[str, Any]:
    scene = bpy.context.scene
    if scene.camera is None:
        setup_camera_in_blender(bpy, view3d_override, {"target": None, "view": "hero_3quarter", "lens_mm": 50.0, "distance_scale": 1.35, "name": "RED_AI_Camera"})
    if not any(o.type == "LIGHT" for o in scene.objects):
        setup_lighting_in_blender(bpy, view3d_override, {"style": "studio_3point", "target": None, "intensity": 1.0, "world_strength": 0.35})

    engines = [item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items]
    req = p["engine"]
    if req == "AUTO":
        chosen = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else ("BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "CYCLES")
    elif req == "EEVEE":
        chosen = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    else:
        chosen = "CYCLES"
    scene.render.engine = chosen
    if chosen == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = p["samples"]
    elif hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = p["samples"]

    fp = Path(p["filepath"])
    fp.parent.mkdir(parents=True, exist_ok=True)
    scene.render.resolution_x = scene.render.resolution_y = p["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG" if fp.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
    scene.render.filepath = str(fp)
    bpy.ops.render.render(write_still=True)
    return {"action": "render_scene", "filepath": str(fp), "engine": chosen, "bytes": fp.stat().st_size if fp.is_file() else 0}


def capture_viewport_in_blender(bpy, view3d_override, p: Dict[str, Any]) -> Dict[str, Any]:
    """Capture a fast OpenGL viewport snapshot for visual observation (falls back in background mode)."""
    scene = bpy.context.scene
    fp = Path(p["filepath"])
    fp.parent.mkdir(parents=True, exist_ok=True)
    view_mode = p.get("view", "HERO")

    saved = (
        scene.render.filepath,
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.render.resolution_percentage,
        scene.render.image_settings.file_format,
    )
    method = "opengl"
    try:
        if view_mode != "ACTIVE" or scene.camera is None:
            view_map = {"HERO": "hero_3quarter", "FRONT": "front", "SIDE": "side", "TOP": "top"}
            setup_camera_in_blender(
                bpy, view3d_override,
                {"target": None, "view": view_map.get(view_mode, "hero_3quarter"), "lens_mm": 50.0, "distance_scale": 1.35, "name": "RED_AI_Camera"},
            )
            if not any(o.type == "LIGHT" for o in scene.objects):
                setup_lighting_in_blender(bpy, view3d_override, {"style": "studio_3point", "target": None, "intensity": 1.0, "world_strength": 0.35})

        scene.render.resolution_x = scene.render.resolution_y = p["resolution"]
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "JPEG" if fp.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
        scene.render.filepath = str(fp)

        use_opengl = not bool(bpy.app.background) and hasattr(bpy.ops.render, "opengl")
        if use_opengl:
            try:
                with view3d_override(bpy):
                    bpy.ops.render.opengl(write_still=True, view_context=(view_mode == "ACTIVE"))
            except Exception:
                use_opengl = False
        if not use_opengl:
            method = "render_fallback"
            res = render_scene_in_blender(
                bpy, view3d_override,
                {"filepath": str(fp), "engine": "AUTO", "resolution": p["resolution"], "samples": 4},
            )
            return {**res, "action": "capture_viewport", "method": method, "view": view_mode}
        return {
            "action": "capture_viewport",
            "filepath": str(fp),
            "method": method,
            "view": view_mode,
            "bytes": fp.stat().st_size if fp.is_file() else 0,
        }
    finally:
        (
            scene.render.filepath,
            scene.render.resolution_x,
            scene.render.resolution_y,
            scene.render.resolution_percentage,
            scene.render.image_settings.file_format,
        ) = saved


def animate_turntable_in_blender(bpy, view3d_override, resolve_obj, p: Dict[str, Any]) -> Dict[str, Any]:
    scene = bpy.context.scene
    scene.frame_start = p["frame_start"]
    scene.frame_end = p["frame_end"]
    scene.render.fps = p["fps"]
    target_name = p.get("target")
    obj = resolve_obj(bpy, target_name)
    if obj is None:
        raise ValueError("No object in scene for turntable animation")
    if not target_name or not target_name.endswith("_Root"):
        while getattr(obj, "parent", None) is not None and obj.parent.name.endswith("_Root"):
            obj = obj.parent
    idx = {"X": 0, "Y": 1, "Z": 2}[p["axis"]]
    base_rot = list(obj.rotation_euler)
    obj.rotation_mode = "XYZ"

    scene.frame_set(p["frame_start"])
    obj.rotation_euler = tuple(base_rot)
    obj.keyframe_insert(data_path="rotation_euler", index=idx, frame=p["frame_start"])

    scene.frame_set(p["frame_end"])
    end_rot = list(base_rot)
    end_rot[idx] += 2.0 * math.pi * p["revolutions"]
    obj.rotation_euler = tuple(end_rot)
    obj.keyframe_insert(data_path="rotation_euler", index=idx, frame=p["frame_end"])

    if obj.animation_data and obj.animation_data.action and hasattr(obj.animation_data.action, "fcurves"):
        for fc in obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    scene.frame_set(p["frame_start"])
    return {"action": "animate_turntable", "object": obj.name, "frames": [p["frame_start"], p["frame_end"]], "fps": p["fps"]}


def create_armature_in_blender(bpy, view3d_override, resolve_obj, p: Dict[str, Any]) -> Dict[str, Any]:
    from mathutils import Vector

    target = resolve_obj(bpy, p.get("target"))
    if target is not None and target.type == "MESH":
        lo, hi, c, d = world_bounds(bpy, target)
        base_pos = Vector((c.x, c.y, lo.z))
        span = max(d.z, 0.5)
    else:
        base_pos = Vector((0.0, 0.0, 0.0))
        span = 2.0

    with view3d_override(bpy):
        bpy.ops.object.armature_add(enter_editmode=True, location=tuple(base_pos))
    arm = bpy.context.active_object
    arm.name = p["name"]
    arm.show_in_front = True
    ed = arm.data.edit_bones
    ed.remove(ed[0])

    count = 1 if p["preset"] == "single_bone" else p["bones_count"]
    step = span / max(1, count)
    parent_bone = None
    for i in range(count):
        b = ed.new(f"Bone_{i+1:02d}")
        b.head = Vector((0.0, 0.0, i * step))
        b.tail = Vector((0.0, 0.0, (i + 1) * step))
        if parent_bone is not None:
            b.parent = parent_bone
            b.use_connect = True
        parent_bone = b

    with view3d_override(bpy):
        bpy.ops.object.mode_set(mode="OBJECT")

    if target is not None and target.type == "MESH" and p["bind_weights"] != "NONE":
        for o in bpy.context.scene.objects:
            o.select_set(False)
        target.select_set(True)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        ptype = "ARMATURE_AUTO" if p["bind_weights"] == "AUTOMATIC" else "ARMATURE_ENVELOPE"
        with view3d_override(bpy):
            bpy.ops.object.parent_set(type=ptype)
    return {"action": "create_armature", "armature": arm.name, "bones": len(arm.data.bones), "bound_to": target.name if target else None}
