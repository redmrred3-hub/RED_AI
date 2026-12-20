"""Validated, allowlisted Blender 5.1 operation schema (including Hard Ops & Boxcutter).

Zero external dependencies: pure Python stdlib so both host CLI/Studio and
Blender's embedded Python runtime can import and enforce the exact same schema.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class SchemaError(ValueError):
    """Base validation/security error for RED AI Blender operations."""


class BlenderSecurityError(SchemaError):
    """Raised when an instruction violates the allowlist, path sandbox, or safety gate."""


class BlenderValidationError(SchemaError):
    """Raised when an allowlisted operation carries invalid parameters."""


DESTRUCTIVE_ACTIONS = frozenset({"delete_object", "clear_scene"})

ALLOWED_ACTIONS = frozenset({
    "ping",
    "inspect_live_scene",
    "inspect_addons",
    "build_assembly",
    "reference_image",
    "create_primitive",
    "duplicate_object",
    "select_objects",
    "set_mode",
    "transform_object",
    "apply_transforms",
    "set_origin",
    "set_shading",
    "join_objects",
    "organize_collection",
    "parent_objects",
    "edit_select",
    "edit_extrude",
    "edit_inset",
    "edit_bevel",
    "edit_subdivide",
    "edit_mirror_symmetrize",
    "edit_loop_merge",
    "edit_bisect",
    "add_modifier",
    "configure_modifier",
    "apply_modifier",
    "boolean_cut",
    "invoke_addon_operator",
    "hardops_workflow",
    "boxcutter_workflow",
    "unwrap_uvs",
    "assign_quick_material",
    "assign_procedural_material",
    "mixer_apply_maps",
    "setup_lighting",
    "setup_camera",
    "render_scene",
    "capture_viewport",
    "setup_timeline",
    "keyframe_transform",
    "animate_turntable",
    "create_armature",
    "import_asset",
    "export_asset",
    "undo_step",
    "redo_step",
    "delete_object",
    "clear_scene",
})

ASSEMBLY_PRESETS = frozenset({
    "sci_fi_crate", "military_vehicle", "tank", "turret", "drone",
    "spaceship", "building", "console", "weapon", "sword", "barrel", "table", "chair", "kitbash_prop",
})
REFERENCE_VIEWS = frozenset({"FRONT", "BACK", "RIGHT", "LEFT", "TOP"})
BOXCUTTER_SIDES = frozenset({"auto", "top", "bottom", "front", "back", "left", "right", "through"})
MATERIAL_PRESETS = frozenset({
    "brushed_steel", "gunmetal", "titanium", "chrome", "painted_armor",
    "weathered_metal", "carbon_fiber", "matte_plastic", "rubber", "oak_wood",
    "concrete", "scifi_emissive", "glass",
})
LIGHTING_STYLES = frozenset({
    "studio_3point", "dramatic_rim", "cyberpunk_red_blue", "daylight_sun", "moody_dark",
})
CAMERA_VIEWS = frozenset({"hero_3quarter", "front", "side", "top", "low_angle"})
CAPTURE_VIEWS = frozenset({"ACTIVE", "HERO", "FRONT", "SIDE", "TOP"})
RENDER_ENGINES = frozenset({"AUTO", "EEVEE", "CYCLES"})
KEYFRAME_INTERP = frozenset({"BEZIER", "LINEAR", "CONSTANT"})
ARMATURE_PRESETS = frozenset({"single_bone", "spine_chain", "mech_limb", "turret_rig"})
BIND_WEIGHTS = frozenset({"NONE", "AUTOMATIC", "ENVELOPE"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})

PRIMITIVE_TYPES = frozenset({
    "cube", "sphere", "ico_sphere", "cylinder", "cone", "torus", "plane", "grid", "monkey", "empty",
})
MODES = frozenset({"OBJECT", "EDIT", "SCULPT", "POSE", "WEIGHT_PAINT"})
ORIGIN_TYPES = frozenset({
    "ORIGIN_GEOMETRY", "ORIGIN_CURSOR", "GEOMETRY_ORIGIN", "ORIGIN_CENTER_OF_MASS",
})
EDIT_SELECT_MODES = frozenset({"VERT", "EDGE", "FACE"})
EDIT_SELECTIONS = frozenset({
    "all", "none", "boundary", "non_manifold", "sharp_edges",
    "top_faces", "bottom_faces", "front_faces", "back_faces", "side_faces", "by_normal",
})
SYMMETRIZE_DIRECTIONS = frozenset({
    "NEGATIVE_X", "POSITIVE_X", "NEGATIVE_Y", "POSITIVE_Y", "NEGATIVE_Z", "POSITIVE_Z",
})
MODIFIER_TYPES = frozenset({
    "BEVEL", "SOLIDIFY", "MIRROR", "ARRAY", "SUBSURF", "BOOLEAN",
    "WEIGHTED_NORMAL", "DECIMATE", "REMESH", "SHRINKWRAP", "CAST",
    "SIMPLE_DEFORM", "WIREFRAME", "TRIANGULATE", "EDGE_SPLIT", "SMOOTH", "SKIN", "DISPLACE", "SCREW",
})
BOOLEAN_OPS = frozenset({"DIFFERENCE", "UNION", "INTERSECT"})
BOOLEAN_SOLVERS = frozenset({"EXACT", "FAST", "FLOAT"})
ADDON_NAMESPACES = frozenset({"hops", "boxcutter", "bc"})
HARDOPS_OPS = frozenset({
    "sharpen", "bevel_finish", "mirror", "array", "solidify",
    "boolean_diff", "boolean_union", "boolean_slice",
    "weighted_normals", "clean_mesh", "smart_apply",
})
BOXCUTTER_OPS = frozenset({
    "box_cut", "circle_cut", "ngon_cut", "slice_cut", "inset_cut", "extract_bevel",
})
UV_METHODS = frozenset({"smart_project", "cube_project"})
EXPORT_FORMATS = frozenset({"glb", "obj", "fbx", "blend"})
IMPORT_EXTENSIONS = frozenset({".glb", ".gltf", ".obj", ".fbx", ".blend"})
MAP_ROLES = frozenset({
    "color", "roughness", "metallic", "normal", "normal_gl", "normal_dx", "ao", "displacement",
})

_SUSPICIOUS_KEYS = frozenset({"code", "python", "script", "shell", "command", "cmd", "exec", "eval"})
_CODE_PATTERNS = re.compile(
    r"(?:__import__|os\.system|subprocess\.|eval\s*\(|exec\s*\(|open\s*\(|bpy\.ops\.wm\.sysinfo|\n\s*import\s+)",
    re.I,
)
_SAFE_IDENT = re.compile(r"^[A-Za-z0-9_.\- ]{1,120}$")
_SAFE_OP = re.compile(r"^[a-z0-9_]{1,80}$")


def _scan_payload_safety(value: Any, path: str = "params") -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            key = str(k)
            if key.lower() in _SUSPICIOUS_KEYS:
                raise BlenderSecurityError(f"Rejected restricted parameter key '{key}' at {path}")
            _scan_payload_safety(v, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _scan_payload_safety(item, f"{path}[{i}]")
    elif isinstance(value, str):
        if _CODE_PATTERNS.search(value):
            raise BlenderSecurityError(f"Rejected arbitrary code-like payload at {path}")


def _finite_float(val: Any, name: str, lo: float = -1e6, hi: float = 1e6) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BlenderValidationError(f"'{name}' must be a number")
    out = float(val)
    if not math.isfinite(out) or not (lo <= out <= hi):
        raise BlenderValidationError(f"'{name}' out of range [{lo}, {hi}]: {out}")
    return out


def _int_val(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise BlenderValidationError(f"'{name}' must be an integer")
    if not (lo <= val <= hi):
        raise BlenderValidationError(f"'{name}' out of range [{lo}, {hi}]: {val}")
    return int(val)


def _bool_val(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise BlenderValidationError(f"'{name}' must be a boolean")
    return val


def _vec(val: Any, name: str, length: int = 3, lo: float = -1e5, hi: float = 1e5) -> List[float]:
    if not isinstance(val, (list, tuple)) or len(val) != length:
        raise BlenderValidationError(f"'{name}' must have {length} numbers")
    return [_finite_float(v, f"{name}[{i}]", lo, hi) for i, v in enumerate(val)]


def _color_rgba(val: Any, name: str) -> List[float]:
    if not isinstance(val, (list, tuple)) or len(val) not in (3, 4):
        raise BlenderValidationError(f"'{name}' must be RGB or RGBA list")
    rgba = [_finite_float(v, f"{name}[{i}]", 0.0, 1.0) for i, v in enumerate(val)]
    if len(rgba) == 3:
        rgba.append(1.0)
    return rgba


def _enum_val(val: Any, name: str, allowed: Iterable[str], upper: bool = False) -> str:
    if not isinstance(val, str) or not val.strip():
        raise BlenderValidationError(f"'{name}' must be a non-empty string")
    text = val.strip().upper() if upper else val.strip().lower()
    if text not in allowed:
        raise BlenderValidationError(f"'{name}' invalid value '{val}'. Allowed: {sorted(allowed)}")
    return text


def _opt_ident(val: Any, name: str, max_len: int = 120) -> Optional[str]:
    if val is None:
        return None
    if not isinstance(val, str):
        raise BlenderValidationError(f"'{name}' must be a string")
    text = val.strip()
    if not text:
        return None
    if len(text) > max_len or "\n" in text or "\x00" in text:
        raise BlenderValidationError(f"'{name}' contains invalid identifier characters")
    return text


def _str_list(val: Any, name: str) -> List[str]:
    if not isinstance(val, (list, tuple)):
        raise BlenderValidationError(f"'{name}' must be a list of object names")
    out: List[str] = []
    for i, item in enumerate(val):
        ident = _opt_ident(item, f"{name}[{i}]")
        if ident is None:
            raise BlenderValidationError(f"'{name}[{i}]' cannot be empty")
        out.append(ident)
    return out


def _flat_params(val: Any, name: str) -> Dict[str, Any]:
    if not isinstance(val, dict):
        raise BlenderValidationError(f"'{name}' must be a key-value dict")
    clean: Dict[str, Any] = {}
    for k, v in val.items():
        key = str(k).strip()
        if not _SAFE_OP.match(key.lower()):
            raise BlenderSecurityError(f"Invalid property name '{key}' in '{name}'")
        if isinstance(v, (bool, int, float)):
            if isinstance(v, float) and not math.isfinite(v):
                raise BlenderValidationError(f"Non-finite number in '{name}.{key}'")
            clean[key] = v
        elif isinstance(v, str):
            if not _SAFE_IDENT.match(v):
                raise BlenderSecurityError(f"Unsafe string value in '{name}.{key}'")
            clean[key] = v
        elif isinstance(v, (list, tuple)) and len(v) <= 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            clean[key] = [_finite_float(x, f"{name}.{key}") for x in v]
        else:
            raise BlenderValidationError(f"Unsupported value type for '{name}.{key}'")
    return clean


def _safe_path(raw: Any, name: str, allowed_roots: Optional[Sequence[Path]] = None, must_exist: bool = False, allowed_exts: Optional[Iterable[str]] = None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise BlenderValidationError(f"'{name}' must be a non-empty filepath")
    if "\x00" in raw or "\n" in raw:
        raise BlenderSecurityError(f"Invalid control character in '{name}'")
    resolved = Path(raw).expanduser().resolve()
    if allowed_exts is not None:
        exts = {e.lower() for e in allowed_exts}
        if resolved.suffix.lower() not in exts:
            raise BlenderValidationError(f"Unsupported extension '{resolved.suffix}' for '{name}'")
    if allowed_roots:
        roots = [Path(r).expanduser().resolve() for r in allowed_roots]
        if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
            raise BlenderSecurityError(f"Path '{resolved}' is outside allowed workspace directories")
    if must_exist and not resolved.is_file():
        raise BlenderValidationError(f"File not found: {resolved}")
    return str(resolved)


def _validate_params(
    action: str,
    raw: Dict[str, Any],
    allowed_roots: Optional[Sequence[Path]],
    confirm_destructive: bool,
) -> Dict[str, Any]:
    p: Dict[str, Any] = {}
    if action == "ping":
        return {}
    if action == "inspect_live_scene":
        p["audit"] = _bool_val(raw.get("audit", False), "audit")
        return p
    if action == "inspect_addons":
        return {}
    if action == "build_assembly":
        p["preset"] = _enum_val(raw.get("preset", "sci_fi_crate"), "preset", ASSEMBLY_PRESETS)
        if raw.get("name") is not None:
            p["name"] = _opt_ident(raw["name"], "name")
        p["location"] = _vec(raw.get("location", [0.0, 0.0, 0.0]), "location")
        p["scale"] = _finite_float(raw.get("scale", 1.0), "scale", 0.05, 50.0)
        p["proportions"] = _vec(raw.get("proportions", [1.0, 1.0, 1.0]), "proportions", lo=0.2, hi=5.0)
        p["primary_color"] = _color_rgba(raw.get("primary_color", [0.22, 0.25, 0.29, 1.0]), "primary_color")
        p["accent_color"] = _color_rgba(raw.get("accent_color", [0.85, 0.14, 0.16, 1.0]), "accent_color")
        p["detail_level"] = _enum_val(raw.get("detail_level", "high"), "detail_level", {"standard", "high"})
        return p
    if action == "reference_image":
        p["filepath"] = _safe_path(
            raw.get("filepath"), "filepath", allowed_roots=allowed_roots,
            must_exist=False, allowed_exts=IMAGE_EXTENSIONS,
        )
        p["view"] = _enum_val(raw.get("view", "FRONT"), "view", REFERENCE_VIEWS, upper=True)
        p["size"] = _finite_float(raw.get("size", 3.0), "size", 0.2, 100.0)
        p["opacity"] = _finite_float(raw.get("opacity", 0.55), "opacity", 0.05, 1.0)
        p["offset"] = _vec(raw.get("offset", [0.0, 0.0, 0.0]), "offset")
        if raw.get("name") is not None:
            p["name"] = _opt_ident(raw["name"], "name")
        return p
    if action == "create_primitive":
        p["primitive"] = _enum_val(raw.get("primitive", "cube"), "primitive", PRIMITIVE_TYPES)
        if raw.get("name") is not None:
            p["name"] = _opt_ident(raw["name"], "name")
        p["location"] = _vec(raw.get("location", [0.0, 0.0, 0.0]), "location")
        p["rotation_deg"] = _vec(raw.get("rotation_deg", [0.0, 0.0, 0.0]), "rotation_deg", lo=-3600, hi=3600)
        p["scale"] = _vec(raw.get("scale", [1.0, 1.0, 1.0]), "scale", lo=0.001, hi=1000.0)
        p["size"] = _finite_float(raw.get("size", 2.0), "size", 0.001, 1000.0)
        p["segments"] = _int_val(raw.get("segments", 32), "segments", 3, 256)
        return p
    if action == "duplicate_object":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        if raw.get("new_name") is not None:
            p["new_name"] = _opt_ident(raw["new_name"], "new_name")
        p["linked"] = _bool_val(raw.get("linked", False), "linked")
        p["offset"] = _vec(raw.get("offset", [0.0, 0.0, 0.0]), "offset")
        return p
    if action == "select_objects":
        p["names"] = _str_list(raw.get("names", []), "names")
        if raw.get("active") is not None:
            p["active"] = _opt_ident(raw["active"], "active")
        p["deselect_all"] = _bool_val(raw.get("deselect_all", True), "deselect_all")
        return p
    if action == "set_mode":
        p["mode"] = _enum_val(raw.get("mode", "OBJECT"), "mode", MODES, upper=True)
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        return p
    if action == "transform_object":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        if "location" in raw and raw["location"] is not None:
            p["location"] = _vec(raw["location"], "location")
        if "rotation_deg" in raw and raw["rotation_deg"] is not None:
            p["rotation_deg"] = _vec(raw["rotation_deg"], "rotation_deg", lo=-3600, hi=3600)
        if "scale" in raw and raw["scale"] is not None:
            p["scale"] = _vec(raw["scale"], "scale", lo=0.001, hi=1000.0)
        p["delta"] = _bool_val(raw.get("delta", False), "delta")
        return p
    if action == "apply_transforms":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["location"] = _bool_val(raw.get("location", False), "location")
        p["rotation"] = _bool_val(raw.get("rotation", True), "rotation")
        p["scale"] = _bool_val(raw.get("scale", True), "scale")
        return p
    if action == "set_origin":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["origin_type"] = _enum_val(raw.get("origin_type", "ORIGIN_GEOMETRY"), "origin_type", ORIGIN_TYPES, upper=True)
        return p
    if action == "set_shading":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["smooth"] = _bool_val(raw.get("smooth", True), "smooth")
        if raw.get("auto_smooth_deg") is not None:
            p["auto_smooth_deg"] = _finite_float(raw["auto_smooth_deg"], "auto_smooth_deg", 0.0, 180.0)
        return p
    if action == "join_objects":
        p["targets"] = _str_list(raw.get("targets", []), "targets")
        if len(p["targets"]) < 2:
            raise BlenderValidationError("'join_objects' requires at least 2 target object names")
        if raw.get("active") is not None:
            p["active"] = _opt_ident(raw["active"], "active")
        return p
    if action == "organize_collection":
        coll = _opt_ident(raw.get("collection", "RED_AI_Assets"), "collection")
        p["collection"] = coll or "RED_AI_Assets"
        p["targets"] = _str_list(raw.get("targets", []), "targets")
        if raw.get("hide_viewport") is not None:
            p["hide_viewport"] = _bool_val(raw["hide_viewport"], "hide_viewport")
        if raw.get("hide_render") is not None:
            p["hide_render"] = _bool_val(raw["hide_render"], "hide_render")
        return p
    if action == "parent_objects":
        p["children"] = _str_list(raw.get("children", []), "children")
        parent = _opt_ident(raw.get("parent"), "parent")
        if not parent:
            raise BlenderValidationError("'parent_objects' requires 'parent'")
        p["parent"] = parent
        p["keep_transform"] = _bool_val(raw.get("keep_transform", True), "keep_transform")
        return p
    if action == "edit_select":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["select_mode"] = _enum_val(raw.get("select_mode", "FACE"), "select_mode", EDIT_SELECT_MODES, upper=True)
        p["selection"] = _enum_val(raw.get("selection", "all"), "selection", EDIT_SELECTIONS)
        if raw.get("direction") is not None:
            p["direction"] = _vec(raw["direction"], "direction", lo=-10.0, hi=10.0)
        p["angle_deg"] = _finite_float(raw.get("angle_deg", 35.0), "angle_deg", 1.0, 179.0)
        return p
    if action == "edit_extrude":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["distance"] = _finite_float(raw.get("distance", 0.25), "distance", -100.0, 100.0)
        p["axis"] = _enum_val(raw.get("axis", "NORMAL"), "axis", {"NORMAL", "X", "Y", "Z"}, upper=True)
        if raw.get("direction") is not None:
            p["direction"] = _vec(raw["direction"], "direction", lo=-100.0, hi=100.0)
        return p
    if action == "edit_inset":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["thickness"] = _finite_float(raw.get("thickness", 0.08), "thickness", 0.0001, 50.0)
        p["depth"] = _finite_float(raw.get("depth", 0.0), "depth", -50.0, 50.0)
        p["individual"] = _bool_val(raw.get("individual", False), "individual")
        p["use_even_offset"] = _bool_val(raw.get("use_even_offset", True), "use_even_offset")
        return p
    if action == "edit_bevel":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["offset"] = _finite_float(raw.get("offset", 0.02), "offset", 0.0001, 10.0)
        p["segments"] = _int_val(raw.get("segments", 3), "segments", 1, 32)
        p["affect"] = _enum_val(raw.get("affect", "EDGES"), "affect", {"EDGES", "VERTICES"}, upper=True)
        p["clamp_overlap"] = _bool_val(raw.get("clamp_overlap", True), "clamp_overlap")
        return p
    if action == "edit_subdivide":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["cuts"] = _int_val(raw.get("cuts", 1), "cuts", 1, 32)
        p["smoothness"] = _finite_float(raw.get("smoothness", 0.0), "smoothness", 0.0, 1.0)
        return p
    if action == "edit_mirror_symmetrize":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["direction"] = _enum_val(raw.get("direction", "NEGATIVE_X"), "direction", SYMMETRIZE_DIRECTIONS, upper=True)
        return p
    if action == "edit_loop_merge":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["distance"] = _finite_float(raw.get("distance", 0.0005), "distance", 1e-6, 1.0)
        p["remove_doubles"] = _bool_val(raw.get("remove_doubles", True), "remove_doubles")
        return p
    if action == "edit_bisect":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["plane_co"] = _vec(raw.get("plane_co", [0.0, 0.0, 0.0]), "plane_co")
        p["plane_no"] = _vec(raw.get("plane_no", [1.0, 0.0, 0.0]), "plane_no", lo=-10.0, hi=10.0)
        p["clear_inner"] = _bool_val(raw.get("clear_inner", False), "clear_inner")
        p["clear_outer"] = _bool_val(raw.get("clear_outer", False), "clear_outer")
        p["fill"] = _bool_val(raw.get("fill", True), "fill")
        return p
    if action == "add_modifier":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["modifier_type"] = _enum_val(raw.get("modifier_type", "BEVEL"), "modifier_type", MODIFIER_TYPES, upper=True)
        if raw.get("name") is not None:
            p["name"] = _opt_ident(raw["name"], "name")
        p["params"] = _flat_params(raw.get("params", {}), "params")
        if raw.get("boolean_object") is not None:
            p["boolean_object"] = _opt_ident(raw["boolean_object"], "boolean_object")
        if raw.get("operation") is not None:
            p["operation"] = _enum_val(raw["operation"], "operation", BOOLEAN_OPS, upper=True)
        if raw.get("solver") is not None:
            p["solver"] = _enum_val(raw["solver"], "solver", BOOLEAN_SOLVERS, upper=True)
        return p
    if action == "configure_modifier":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        mod_name = _opt_ident(raw.get("modifier_name"), "modifier_name")
        if not mod_name:
            raise BlenderValidationError("'configure_modifier' requires 'modifier_name'")
        p["modifier_name"] = mod_name
        p["params"] = _flat_params(raw.get("params", {}), "params")
        return p
    if action == "apply_modifier":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        mod_name = _opt_ident(raw.get("modifier_name"), "modifier_name")
        if not mod_name:
            raise BlenderValidationError("'apply_modifier' requires 'modifier_name'")
        p["modifier_name"] = mod_name
        return p
    if action == "boolean_cut":
        target = _opt_ident(raw.get("target"), "target")
        cutter = _opt_ident(raw.get("cutter"), "cutter")
        if not target or not cutter:
            raise BlenderValidationError("'boolean_cut' requires both 'target' and 'cutter'")
        p["target"] = target
        p["cutter"] = cutter
        p["operation"] = _enum_val(raw.get("operation", "DIFFERENCE"), "operation", BOOLEAN_OPS, upper=True)
        p["solver"] = _enum_val(raw.get("solver", "EXACT"), "solver", BOOLEAN_SOLVERS, upper=True)
        p["apply_cut"] = _bool_val(raw.get("apply_cut", False), "apply_cut")
        p["hide_cutter"] = _bool_val(raw.get("hide_cutter", True), "hide_cutter")
        p["bevel_after"] = _bool_val(raw.get("bevel_after", False), "bevel_after")
        p["bevel_width"] = _finite_float(raw.get("bevel_width", 0.015), "bevel_width", 0.0001, 5.0)
        p["bevel_segments"] = _int_val(raw.get("bevel_segments", 3), "bevel_segments", 1, 16)
        return p
    if action == "invoke_addon_operator":
        p["namespace"] = _enum_val(raw.get("namespace", "hops"), "namespace", ADDON_NAMESPACES)
        op = raw.get("operator", "")
        if not isinstance(op, str) or not _SAFE_OP.match(op.strip()):
            raise BlenderSecurityError(f"Invalid add-on operator name: '{op}'")
        p["operator"] = op.strip()
        p["kwargs"] = _flat_params(raw.get("kwargs", {}), "kwargs")
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        if raw.get("mode") is not None:
            p["mode"] = _enum_val(raw["mode"], "mode", MODES, upper=True)
        if raw.get("fallback_action") is not None:
            fb = raw["fallback_action"]
            if not isinstance(fb, dict) or fb.get("action") == "invoke_addon_operator":
                raise BlenderValidationError("'fallback_action' must be a direct native operation dict")
            p["fallback_action"] = validate_operation(fb, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
        return p
    if action == "hardops_workflow":
        p["operation"] = _enum_val(raw.get("operation", "sharpen"), "operation", HARDOPS_OPS)
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        if raw.get("cutter") is not None:
            p["cutter"] = _opt_ident(raw["cutter"], "cutter")
        p["axis"] = _enum_val(raw.get("axis", "X"), "axis", {"X", "Y", "Z"}, upper=True)
        p["width"] = _finite_float(raw.get("width", 0.02), "width", 0.0001, 10.0)
        p["thickness"] = _finite_float(raw.get("thickness", 0.04), "thickness", -10.0, 10.0)
        p["count"] = _int_val(raw.get("count", 3), "count", 1, 200)
        p["segments"] = _int_val(raw.get("segments", 3), "segments", 1, 16)
        p["offset"] = _vec(raw.get("offset", [2.2, 0.0, 0.0]), "offset")
        p["prefer_addon"] = _bool_val(raw.get("prefer_addon", True), "prefer_addon")
        return p
    if action == "boxcutter_workflow":
        p["operation"] = _enum_val(raw.get("operation", "box_cut"), "operation", BOXCUTTER_OPS)
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["side"] = _enum_val(raw.get("side", "auto"), "side", BOXCUTTER_SIDES)
        if raw.get("center") is not None:
            p["center"] = _vec(raw["center"], "center")
        if raw.get("size") is not None:
            p["size"] = _vec(raw["size"], "size", lo=0.001, hi=500.0)
        if raw.get("depth") is not None:
            p["depth"] = _finite_float(raw["depth"], "depth", 0.001, 500.0)
        if raw.get("axis") is not None:
            p["axis"] = _enum_val(raw["axis"], "axis", {"X", "Y", "Z"}, upper=True)
        p["segments"] = _int_val(raw.get("segments", 24), "segments", 3, 128)
        p["count"] = _int_val(raw.get("count", 1), "count", 1, 16)
        p["spacing"] = _finite_float(raw.get("spacing", 1.4), "spacing", 0.5, 10.0)
        p["bevel_after"] = _bool_val(raw.get("bevel_after", True), "bevel_after")
        p["apply_cut"] = _bool_val(raw.get("apply_cut", False), "apply_cut")
        p["prefer_addon"] = _bool_val(raw.get("prefer_addon", True), "prefer_addon")
        return p
    if action == "unwrap_uvs":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["method"] = _enum_val(raw.get("method", "smart_project"), "method", UV_METHODS)
        p["angle_limit_deg"] = _finite_float(raw.get("angle_limit_deg", 66.0), "angle_limit_deg", 1.0, 89.0)
        p["island_margin"] = _finite_float(raw.get("island_margin", 0.006), "island_margin", 0.0, 0.5)
        return p
    if action == "assign_quick_material":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["name"] = _opt_ident(raw.get("name", "RED_AI_Material"), "name") or "RED_AI_Material"
        p["base_color"] = _color_rgba(raw.get("base_color", [0.75, 0.14, 0.16, 1.0]), "base_color")
        p["metallic"] = _finite_float(raw.get("metallic", 0.2), "metallic", 0.0, 1.0)
        p["roughness"] = _finite_float(raw.get("roughness", 0.35), "roughness", 0.0, 1.0)
        return p
    if action == "assign_procedural_material":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["preset"] = _enum_val(raw.get("preset", "brushed_steel"), "preset", MATERIAL_PRESETS)
        if raw.get("name") is not None:
            p["name"] = _opt_ident(raw["name"], "name")
        if raw.get("base_color") is not None:
            p["base_color"] = _color_rgba(raw["base_color"], "base_color")
        if raw.get("metallic") is not None:
            p["metallic"] = _finite_float(raw["metallic"], "metallic", 0.0, 1.0)
        if raw.get("roughness") is not None:
            p["roughness"] = _finite_float(raw["roughness"], "roughness", 0.0, 1.0)
        p["wear"] = _finite_float(raw.get("wear", 0.25), "wear", 0.0, 1.0)
        p["scale"] = _finite_float(raw.get("scale", 5.0), "scale", 0.1, 200.0)
        p["emission_strength"] = _finite_float(raw.get("emission_strength", 4.0), "emission_strength", 0.0, 50.0)
        p["selection_only"] = _bool_val(raw.get("selection_only", False), "selection_only")
        return p
    if action == "setup_lighting":
        p["style"] = _enum_val(raw.get("style", "studio_3point"), "style", LIGHTING_STYLES)
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["intensity"] = _finite_float(raw.get("intensity", 1.0), "intensity", 0.05, 25.0)
        p["world_strength"] = _finite_float(raw.get("world_strength", 0.35), "world_strength", 0.0, 5.0)
        return p
    if action == "setup_camera":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["view"] = _enum_val(raw.get("view", "hero_3quarter"), "view", CAMERA_VIEWS)
        p["lens_mm"] = _finite_float(raw.get("lens_mm", 50.0), "lens_mm", 10.0, 250.0)
        p["distance_scale"] = _finite_float(raw.get("distance_scale", 1.35), "distance_scale", 0.4, 8.0)
        p["name"] = _opt_ident(raw.get("name", "RED_AI_Camera"), "name") or "RED_AI_Camera"
        return p
    if action == "render_scene":
        p["filepath"] = _safe_path(
            raw.get("filepath"), "filepath", allowed_roots=allowed_roots,
            must_exist=False, allowed_exts={".png", ".jpg", ".jpeg"},
        )
        p["engine"] = _enum_val(raw.get("engine", "AUTO"), "engine", RENDER_ENGINES, upper=True)
        p["resolution"] = _int_val(raw.get("resolution", 768), "resolution", 128, 2048)
        p["samples"] = _int_val(raw.get("samples", 16), "samples", 1, 256)
        return p
    if action == "capture_viewport":
        p["filepath"] = _safe_path(
            raw.get("filepath"), "filepath", allowed_roots=allowed_roots,
            must_exist=False, allowed_exts={".png", ".jpg", ".jpeg"},
        )
        p["resolution"] = _int_val(raw.get("resolution", 512), "resolution", 128, 1024)
        p["view"] = _enum_val(raw.get("view", "HERO"), "view", CAPTURE_VIEWS, upper=True)
        return p
    if action == "setup_timeline":
        p["frame_start"] = _int_val(raw.get("frame_start", 1), "frame_start", 0, 100000)
        p["frame_end"] = _int_val(raw.get("frame_end", 120), "frame_end", 1, 100000)
        if p["frame_end"] < p["frame_start"]:
            raise BlenderValidationError("'frame_end' must be >= 'frame_start'")
        p["fps"] = _int_val(raw.get("fps", 24), "fps", 1, 240)
        if raw.get("current_frame") is not None:
            p["current_frame"] = _int_val(raw["current_frame"], "current_frame", 0, 100000)
        return p
    if action == "keyframe_transform":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["frame"] = _int_val(raw.get("frame", 1), "frame", 0, 100000)
        if raw.get("location") is not None:
            p["location"] = _vec(raw["location"], "location")
        if raw.get("rotation_deg") is not None:
            p["rotation_deg"] = _vec(raw["rotation_deg"], "rotation_deg", lo=-36000, hi=36000)
        if raw.get("scale") is not None:
            p["scale"] = _vec(raw["scale"], "scale", lo=0.001, hi=1000.0)
        p["interpolation"] = _enum_val(raw.get("interpolation", "BEZIER"), "interpolation", KEYFRAME_INTERP, upper=True)
        return p
    if action == "animate_turntable":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["frame_start"] = _int_val(raw.get("frame_start", 1), "frame_start", 0, 100000)
        p["frame_end"] = _int_val(raw.get("frame_end", 120), "frame_end", 2, 100000)
        if p["frame_end"] <= p["frame_start"]:
            raise BlenderValidationError("'frame_end' must exceed 'frame_start'")
        p["fps"] = _int_val(raw.get("fps", 24), "fps", 1, 120)
        p["axis"] = _enum_val(raw.get("axis", "Z"), "axis", {"X", "Y", "Z"}, upper=True)
        p["revolutions"] = _finite_float(raw.get("revolutions", 1.0), "revolutions", -10.0, 10.0)
        return p
    if action == "create_armature":
        p["preset"] = _enum_val(raw.get("preset", "spine_chain"), "preset", ARMATURE_PRESETS)
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        p["name"] = _opt_ident(raw.get("name", "RED_AI_Rig"), "name") or "RED_AI_Rig"
        p["bind_weights"] = _enum_val(raw.get("bind_weights", "NONE"), "bind_weights", BIND_WEIGHTS, upper=True)
        p["bones_count"] = _int_val(raw.get("bones_count", 3), "bones_count", 1, 12)
        return p
    if action == "mixer_apply_maps":
        if raw.get("target") is not None:
            p["target"] = _opt_ident(raw["target"], "target")
        maps = raw.get("maps", {})
        if not isinstance(maps, dict) or not maps:
            raise BlenderValidationError("'mixer_apply_maps' requires a non-empty 'maps' dict")
        clean_maps: Dict[str, str] = {}
        for role, path_val in maps.items():
            role_key = _enum_val(role, "map_role", MAP_ROLES)
            clean_maps[role_key] = _safe_path(
                path_val, f"maps.{role_key}", allowed_roots=allowed_roots,
                must_exist=False, allowed_exts={".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr"},
            )
        p["maps"] = clean_maps
        return p
    if action == "import_asset":
        p["filepath"] = _safe_path(
            raw.get("filepath"), "filepath", allowed_roots=allowed_roots,
            must_exist=False, allowed_exts=IMPORT_EXTENSIONS,
        )
        if raw.get("format") is not None:
            p["format"] = _enum_val(raw["format"], "format", {"glb", "gltf", "obj", "fbx", "blend"})
        return p
    if action == "export_asset":
        fmt = _enum_val(raw.get("format", "glb"), "format", EXPORT_FORMATS)
        p["format"] = fmt
        p["filepath"] = _safe_path(
            raw.get("filepath"), "filepath", allowed_roots=allowed_roots,
            must_exist=False, allowed_exts={f".{fmt}"},
        )
        p["selected_only"] = _bool_val(raw.get("selected_only", False), "selected_only")
        return p
    if action in {"undo_step", "redo_step"}:
        p["steps"] = _int_val(raw.get("steps", 1), "steps", 1, 10)
        return p
    if action == "delete_object":
        target = _opt_ident(raw.get("target"), "target")
        if not target:
            raise BlenderValidationError("'delete_object' requires 'target'")
        p["target"] = target
        return p
    if action == "clear_scene":
        return {"confirm": _bool_val(confirm_destructive, "confirm")}
    raise BlenderSecurityError(f"Unhandled allowlisted action: {action}")


def validate_operation(
    operation: Dict[str, Any],
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Validate and normalize a single structured Blender action dict."""
    if not isinstance(operation, dict):
        raise BlenderValidationError("Operation must be a JSON object")
    action = str(operation.get("action", "")).strip()
    if not action:
        raise BlenderValidationError("Missing 'action' field")
    if action not in ALLOWED_ACTIONS:
        raise BlenderSecurityError(f"Action '{action}' is not in the RED AI Blender allowlist")
    raw_params = operation.get("params") or {}
    if not isinstance(raw_params, dict):
        raise BlenderValidationError("'params' must be a JSON object")
    _scan_payload_safety(raw_params)
    destructive = action in DESTRUCTIVE_ACTIONS
    if destructive and not confirm_destructive:
        raise BlenderSecurityError(f"Destructive action '{action}' requires explicit user confirmation")
    clean_params = _validate_params(action, raw_params, allowed_roots, confirm_destructive)
    return {"action": action, "params": clean_params, "destructive": destructive}


def validate_batch(
    operations: Sequence[Dict[str, Any]],
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
) -> List[Dict[str, Any]]:
    """Validate an entire ordered list of Blender actions."""
    if not isinstance(operations, (list, tuple)) or not operations:
        raise BlenderValidationError("Operations list must be non-empty")
    return [
        validate_operation(op, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
        for op in operations
    ]


def describe_schema_for_prompt() -> str:
    """Return a concise JSON-oriented summary of allowed actions for optional LLM planners."""
    return (
        "Allowed RED AI Blender 5.1 actions (output ONLY a JSON array of objects "
        '{"action": "<name>", "params": {...}}):\n'
        "- inspect_live_scene: {audit: bool}\n"
        "- inspect_addons: {}\n"
        "- build_assembly: {preset: sci_fi_crate|military_vehicle|tank|turret|drone|spaceship|building|console|weapon|sword|barrel|table|chair|kitbash_prop, name, location:[x,y,z], scale, proportions:[sx,sy,sz], primary_color:[r,g,b], accent_color:[r,g,b], detail_level: standard|high}\n"
        "- reference_image: {filepath, view: FRONT|BACK|RIGHT|LEFT|TOP, size, opacity, offset:[x,y,z], name}\n"
        "- create_primitive: {primitive: cube|sphere|ico_sphere|cylinder|cone|torus|plane|grid|monkey|empty, name, location:[x,y,z], rotation_deg:[x,y,z], scale:[x,y,z], size, segments}\n"
        "- duplicate_object: {target, linked:bool, offset:[x,y,z], new_name}\n"
        "- select_objects: {names:[str], active:str, deselect_all:bool}\n"
        "- set_mode: {mode: OBJECT|EDIT|SCULPT|POSE|WEIGHT_PAINT, target}\n"
        "- transform_object: {target, location:[x,y,z], rotation_deg:[x,y,z], scale:[x,y,z], delta:bool}\n"
        "- apply_transforms: {target, location:bool, rotation:bool, scale:bool}\n"
        "- set_origin: {target, origin_type: ORIGIN_GEOMETRY|ORIGIN_CURSOR|GEOMETRY_ORIGIN|ORIGIN_CENTER_OF_MASS}\n"
        "- set_shading: {target, smooth:bool, auto_smooth_deg:float}\n"
        "- join_objects: {targets:[str], active}\n"
        "- organize_collection: {collection, targets:[str], hide_viewport, hide_render}\n"
        "- parent_objects: {children:[str], parent, keep_transform:bool}\n"
        "- edit_select: {target, select_mode: VERT|EDGE|FACE, selection: all|none|boundary|non_manifold|sharp_edges|top_faces|bottom_faces|front_faces|back_faces|side_faces|by_normal, direction:[x,y,z], angle_deg}\n"
        "- edit_extrude: {target, distance, axis: NORMAL|X|Y|Z, direction:[x,y,z]}\n"
        "- edit_inset: {target, thickness, depth, individual:bool}\n"
        "- edit_bevel: {target, offset, segments, affect: EDGES|VERTICES}\n"
        "- edit_subdivide: {target, cuts, smoothness}\n"
        "- edit_mirror_symmetrize: {target, direction: NEGATIVE_X|POSITIVE_X|NEGATIVE_Y|POSITIVE_Y|NEGATIVE_Z|POSITIVE_Z}\n"
        "- edit_loop_merge: {target, distance, remove_doubles:bool}\n"
        "- edit_bisect: {target, plane_co:[x,y,z], plane_no:[x,y,z], clear_inner, clear_outer, fill}\n"
        "- add_modifier: {target, modifier_type: BEVEL|SOLIDIFY|MIRROR|ARRAY|SUBSURF|BOOLEAN|WEIGHTED_NORMAL|DECIMATE|REMESH|SHRINKWRAP|CAST|SIMPLE_DEFORM|WIREFRAME|TRIANGULATE|EDGE_SPLIT|SMOOTH|SKIN|DISPLACE|SCREW, name, params:{...}, boolean_object, operation, solver}\n"
        "- configure_modifier: {target, modifier_name, params:{...}}\n"
        "- apply_modifier: {target, modifier_name}\n"
        "- boolean_cut: {target, cutter, operation: DIFFERENCE|UNION|INTERSECT, solver: EXACT|FAST|FLOAT, apply_cut:bool, hide_cutter:bool, bevel_after:bool, bevel_width, bevel_segments}\n"
        "- hardops_workflow: {operation: sharpen|bevel_finish|mirror|array|solidify|boolean_diff|boolean_union|boolean_slice|weighted_normals|clean_mesh|smart_apply, target, cutter, axis: X|Y|Z, width, thickness, count, segments, offset:[x,y,z], prefer_addon:bool}\n"
        "- boxcutter_workflow: {operation: box_cut|circle_cut|ngon_cut|slice_cut|inset_cut|extract_bevel, target, side: auto|top|bottom|front|back|left|right|through, center:[x,y,z], size:[x,y,z], depth, axis: X|Y|Z, segments, count:1..16, spacing, bevel_after:bool, apply_cut:bool, prefer_addon:bool}\n"
        "- invoke_addon_operator: {namespace: hops|boxcutter|bc, operator, kwargs:{...}, target, mode}\n"
        "- unwrap_uvs: {target, method: smart_project|cube_project, angle_limit_deg, island_margin}\n"
        "- assign_quick_material: {target, name, base_color:[r,g,b], metallic, roughness}\n"
        "- assign_procedural_material: {target, preset: brushed_steel|gunmetal|titanium|chrome|painted_armor|weathered_metal|carbon_fiber|matte_plastic|rubber|oak_wood|concrete|scifi_emissive|glass, base_color:[r,g,b], roughness, metallic, wear, scale, emission_strength, selection_only:bool}\n"
        "- setup_lighting: {style: studio_3point|dramatic_rim|cyberpunk_red_blue|daylight_sun|moody_dark, target, intensity, world_strength}\n"
        "- setup_camera: {target, view: hero_3quarter|front|side|top|low_angle, lens_mm, distance_scale}\n"
        "- render_scene: {filepath, engine: AUTO|EEVEE|CYCLES, resolution, samples}\n"
        "- capture_viewport: {filepath, resolution, view: ACTIVE|HERO|FRONT|SIDE|TOP}\n"
        "- setup_timeline: {frame_start, frame_end, fps, current_frame}\n"
        "- keyframe_transform: {target, frame, location:[x,y,z], rotation_deg:[x,y,z], scale:[x,y,z], interpolation: BEZIER|LINEAR|CONSTANT}\n"
        "- animate_turntable: {target, frame_start, frame_end, fps, axis: X|Y|Z, revolutions}\n"
        "- create_armature: {preset: single_bone|spine_chain|mech_limb|turret_rig, target, name, bind_weights: NONE|AUTOMATIC|ENVELOPE, bones_count}\n"
        "- undo_step / redo_step: {steps:int}\n"
        "- delete_object (destructive): {target}\n"
        "- clear_scene (destructive): {}"
    )
