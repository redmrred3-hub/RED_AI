"""Hybrid human-like Blender 5.1 + Hard Ops / Boxcutter action planner.

Stage A: Deterministic multi-step command compiler (pure stdlib Python, zero
downloads, ideal for 8 GB RAM / Intel i3 PCs).
Stage B: Optional local Ollama LLM decomposer (opt-in via model name or env),
strictly schema-validated via `redai.blender_schema.validate_batch` with clean
fallback to Stage A when unavailable.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from redai.blender_schema import (
    describe_schema_for_prompt,
    validate_batch,
)

ASSEMBLY_KEYWORDS = [
    (r"\b(?:sci[- ]?fi\s+crate|ammo\s+box|cargo\s+(?:crate|box)|crate)\b", "sci_fi_crate"),
    (r"\b(?:tank|military\s+vehicle|armored\s+vehicle|apc|ifv|rover|buggy)\b", "military_vehicle"),
    (r"\b(?:turret|sentry|autocannon|artillery)\b", "turret"),
    (r"\b(?:spaceship|starfighter|shuttle|spacecraft)\b", "spaceship"),
    (r"\b(?:drone|quadcopter|uav)\b", "drone"),
    (r"\b(?:abandoned\s+building|building|bunker|outpost|tower|house|structure)\b", "building"),
    (r"\b(?:console|terminal|control\s+panel|computer\s+desk|server\s+rack)\b", "console"),
    (r"\b(?:rifle|blaster|gun|weapon|carbine|pistol)\b", "weapon"),
    (r"\b(?:sword|katana|blade)\b", "sword"),
    (r"\b(?:barrel|drum|oil\s+drum)\b", "barrel"),
    (r"\b(?:desk|table|workbench)\b", "table"),
    (r"\b(?:chair|seat|throne)\b", "chair"),
]

PROCEDURAL_MAT_PATTERNS = [
    (r"\bbrushed\s+(?:steel|metal)\b", "brushed_steel"),
    (r"\bgunmetal\b", "gunmetal"),
    (r"\btitanium\b", "titanium"),
    (r"\bchrome\b", "chrome"),
    (r"\bpainted\s+armor\b|\barmor\s+paint\b", "painted_armor"),
    (r"\bweathered\b|\brusted\b|\bworn\b", "weathered_metal"),
    (r"\bcarbon\s*fiber\b", "carbon_fiber"),
    (r"\bmatte\s+plastic\b|\bpolymer\b", "matte_plastic"),
    (r"\brubber\b|\btire\b", "rubber"),
    (r"\boak\b|\bwood(?:en)?\b", "oak_wood"),
    (r"\bconcrete\b|\bstone\b|\bcement\b", "concrete"),
    (r"\bemissive\b|\bglow(?:ing)?\b|\bneon\b|\bled\b", "scifi_emissive"),
    (r"\bglass\b|\bvisor\b|\bcanopy\b|\btransparent\b", "glass"),
]


def _png_size_header(path: Path) -> Optional[Tuple[int, int]]:
    with path.open("rb") as f:
        head = f.read(24)
    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        return struct.unpack(">II", head[16:24])
    return None


def inspect_reference_image(image_path: Path | str) -> Dict[str, Any]:
    """Analyze a reference image for aspect ratio, proportions, and dominant colors."""
    p = Path(image_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Reference image not found: {p}")

    width, height = 1024, 1024
    primary_rgb = [0.22, 0.25, 0.29, 1.0]
    accent_rgb = [0.85, 0.14, 0.16, 1.0]
    used_pil = False

    try:
        from PIL import Image
        with Image.open(p) as im:
            width, height = im.size
            thumb = im.convert("RGBA")
            thumb.thumbnail((48, 48))
            raw_pixels = thumb.get_flattened_data() if hasattr(thumb, "get_flattened_data") else thumb.getdata()
            pixels = [px for px in raw_pixels if px[3] > 32]
            if pixels:
                # Bucket pixels coarsely to pick base body color and brightest saturated accent
                dark_cands = []
                sat_cands = []
                for r, g, b, _a in pixels:
                    rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
                    mx, mn = max(rn, gn, bn), min(rn, gn, bn)
                    sat = (mx - mn) / mx if mx > 1e-4 else 0.0
                    lum = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn
                    if lum < 0.92 and sat < 0.35:
                        dark_cands.append((rn, gn, bn))
                    if sat >= 0.30 and 0.15 <= lum <= 0.90:
                        sat_cands.append((sat * lum, rn, gn, bn))
                if dark_cands:
                    n = len(dark_cands)
                    primary_rgb = [
                        round(sum(c[0] for c in dark_cands) / n, 3),
                        round(sum(c[1] for c in dark_cands) / n, 3),
                        round(sum(c[2] for c in dark_cands) / n, 3),
                        1.0,
                    ]
                if sat_cands:
                    sat_cands.sort(reverse=True)
                    _, ar, ag, ab = sat_cands[0]
                    accent_rgb = [round(ar, 3), round(ag, 3), round(ab, 3), 1.0]
            used_pil = True
    except Exception:
        dims = _png_size_header(p)
        if dims:
            width, height = dims

    aspect = round(max(0.25, min(4.0, width / max(1, height))), 3)
    orientation = "wide" if aspect > 1.2 else ("tall" if aspect < 0.85 else "balanced")
    if aspect >= 1.0:
        proportions = [min(2.2, round(aspect, 2)), 1.0, max(0.55, round(1.0 / aspect, 2))]
    else:
        proportions = [max(0.55, round(aspect, 2)), 1.0, min(2.2, round(1.0 / aspect, 2))]
    return {
        "filepath": str(p),
        "width": int(width),
        "height": int(height),
        "aspect_ratio": aspect,
        "orientation": orientation,
        "proportions": proportions,
        "primary_color": primary_rgb,
        "accent_color": accent_rgb,
        "pil_analyzed": used_pil,
    }

COLOR_RGB = {
    "red": [0.85, 0.08, 0.08, 1.0],
    "blue": [0.06, 0.30, 0.92, 1.0],
    "green": [0.08, 0.65, 0.25, 1.0],
    "gold": [0.92, 0.62, 0.12, 1.0],
    "yellow": [0.94, 0.78, 0.12, 1.0],
    "orange": [0.95, 0.30, 0.05, 1.0],
    "white": [0.86, 0.88, 0.92, 1.0],
    "black": [0.04, 0.04, 0.05, 1.0],
    "dark": [0.08, 0.09, 0.11, 1.0],
    "silver": [0.78, 0.81, 0.85, 1.0],
    "steel": [0.55, 0.59, 0.64, 1.0],
    "titanium": [0.60, 0.62, 0.65, 1.0],
    "copper": [0.85, 0.44, 0.28, 1.0],
    "purple": [0.46, 0.12, 0.84, 1.0],
}

PRIMITIVE_ALIASES = {
    "cube": "cube",
    "box": "cube",
    "block": "cube",
    "sphere": "sphere",
    "ball": "sphere",
    "icosphere": "ico_sphere",
    "ico_sphere": "ico_sphere",
    "cylinder": "cylinder",
    "pipe": "cylinder",
    "tube": "cylinder",
    "cone": "cone",
    "torus": "torus",
    "donut": "torus",
    "plane": "plane",
    "floor": "plane",
    "grid": "grid",
    "monkey": "monkey",
    "suzanne": "monkey",
    "empty": "empty",
}


@dataclass
class PlannerContext:
    """Tracks live Blender scene awareness across multi-step / follow-up prompts."""

    active_object: Optional[str] = None
    scene_objects: List[str] = field(default_factory=list)
    hops_available: bool = False
    boxcutter_available: bool = False
    in_edit_mode: bool = False
    last_created: Optional[str] = None
    reference_image: Optional[Dict[str, Any]] = None
    output_dir: Optional[Path] = None
    place_reference_plane: bool = True
    history: List[str] = field(default_factory=list)

    @classmethod
    def from_live_ping(cls, ping_data: Dict[str, Any], scene_data: Optional[Dict[str, Any]] = None) -> "PlannerContext":
        objs = [o["name"] for o in (scene_data or {}).get("objects", [])]
        return cls(
            active_object=ping_data.get("active_object"),
            scene_objects=objs,
            hops_available=bool(ping_data.get("hops_available", False)),
            boxcutter_available=bool(ping_data.get("boxcutter_available", False)),
            in_edit_mode=str(ping_data.get("mode", "")).startswith("EDIT"),
        )


def _split_clauses(prompt: str) -> List[str]:
    """Split compound human Blender instructions into ordered clauses."""
    normalized = re.sub(r"\s*;\s*|\n+|,\s*(?:then\s+)?|\s+then\s+|\s+and\s+", "|", prompt.strip(), flags=re.I)
    return [part.strip() for part in normalized.split("|") if part.strip()]


def _first_float(text: str, patterns: Sequence[str], default: Optional[float] = None) -> Optional[float]:
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return default


def _first_int(text: str, patterns: Sequence[str], default: Optional[int] = None) -> Optional[int]:
    val = _first_float(text, patterns, None)
    return int(round(val)) if val is not None else default


def _extract_vec3(text: str, keyword: str) -> Optional[List[float]]:
    m = re.search(
        rf"\b{keyword}\b[^0-9\-\.\[\(]*[\[\(]?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*[\]\)]?",
        text,
        re.I,
    )
    if m:
        return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
    return None


def _extract_axis(text: str, default: str = "X") -> str:
    m = re.search(r"\b(?:on|along|axis)\s+(?:the\s+)?([xyz])\b", text, re.I) or re.search(r"\b([xyz])\s+axis\b", text, re.I)
    if m:
        return m.group(1).upper()
    if re.search(r"\b[-+]x\b", text, re.I):
        return "X"
    if re.search(r"\b[-+]y\b", text, re.I):
        return "Y"
    if re.search(r"\b[-+]z\b", text, re.I):
        return "Z"
    return default


def _infer_target(text: str, ctx: PlannerContext) -> Optional[str]:
    for obj_name in ctx.scene_objects:
        if re.search(rf"\b{re.escape(obj_name)}\b", text, re.I):
            return obj_name
    m = re.search(r"\b(?:named|called|object|target|on)\s+[\"']?([A-Za-z][A-Za-z0-9_.\-]*)[\"']?", text, re.I)
    if m:
        candidate = m.group(1)
        if candidate.lower() not in {"x", "y", "z", "top", "bottom", "front", "back", "side", "all", "edit", "object", "the"}:
            return candidate
    return ctx.active_object or ctx.last_created


def _compile_clause(clause: str, ctx: PlannerContext) -> List[Dict[str, Any]]:
    low = clause.lower().strip()
    ops: List[Dict[str, Any]] = []

    # 1. Explicit add-on operator invocation: "run hops.soft_sharpen" or "invoke bc.box"
    op_match = re.search(r"\b(?:run|invoke|call)\s+(hops|boxcutter|bc)\.([a-z0-9_]+)\b", low)
    if op_match:
        tgt = _infer_target(clause, ctx)
        params: Dict[str, Any] = {"namespace": op_match.group(1), "operator": op_match.group(2)}
        if tgt:
            params["target"] = tgt
        ops.append({"action": "invoke_addon_operator", "params": params})
        return ops

    # 2. Undo / Redo & Diagnostics
    if re.fullmatch(r"(?:please\s+)?undo(?:\s+(\d+)(?:\s+steps?)?)?", low):
        steps = _first_int(low, [r"undo\s+(\d+)"], 1) or 1
        return [{"action": "undo_step", "params": {"steps": min(10, max(1, steps))}}]
    if re.fullmatch(r"(?:please\s+)?redo(?:\s+(\d+)(?:\s+steps?)?)?", low):
        steps = _first_int(low, [r"redo\s+(\d+)"], 1) or 1
        return [{"action": "redo_step", "params": {"steps": min(10, max(1, steps))}}]
    if re.search(r"\b(?:inspect|check|list)\b.*\b(?:add-?ons?|hops|hard\s*ops|box\s*cutter|bc)\b", low):
        return [{"action": "inspect_addons", "params": {}}]
    if re.search(r"\b(?:inspect|audit|check|report)\b.*\b(?:scene|mesh|topology|uvs?)\b", low):
        return [{"action": "inspect_live_scene", "params": {"audit": "audit" in low or "topology" in low}}]

    # 3. Destructive ops (validated downstream with confirm_destructive flag)
    if re.search(r"\bclear\s+(?:the\s+)?scene\b|\breset\s+scene\b", low):
        ctx.active_object = None
        ctx.last_created = None
        return [{"action": "clear_scene", "params": {}}]
    if re.search(r"\b(?:delete|remove)\s+(?:object\s+)?", low) and "modifier" not in low and "doubles" not in low:
        tgt = _infer_target(clause, ctx)
        if tgt:
            return [{"action": "delete_object", "params": {"target": tgt}}]

    # 4. Mode switches
    if re.search(r"\b(?:enter|switch\s+to|go\s+to|set)\s+edit\s+mode\b", low):
        ctx.in_edit_mode = True
        p = {"mode": "EDIT"}
        tgt = _infer_target(clause, ctx)
        if tgt:
            p["target"] = tgt
        return [{"action": "set_mode", "params": p}]
    if re.search(r"\b(?:enter|switch\s+to|go\s+to|set|exit\s+to)\s+object\s+mode\b", low):
        ctx.in_edit_mode = False
        p = {"mode": "OBJECT"}
        tgt = _infer_target(clause, ctx)
        if tgt:
            p["target"] = tgt
        return [{"action": "set_mode", "params": p}]

    # 5. Boxcutter hard-surface cuts (target-bounds-aware side + optional array count)
    is_boxcutter = bool(re.search(r"\b(?:box\s*cutter|boxcutter|bc)\b|\b(?:circle|ngon|slice|inset)\s+cut\b|\bcut\s+(?:\d+\s+)?(?:box|hole|holes|vent|vents|slot|slots|circle|cylinder|ngon|slice)\b|\bextract\s+bevel\b", low))
    if is_boxcutter:
        tgt = _infer_target(clause, ctx)
        if re.search(r"\b(?:circle|round|cylinder|holes?)\b", low):
            wf = "circle_cut"
        elif "ngon" in low:
            wf = "ngon_cut"
        elif "slice" in low:
            wf = "slice_cut"
        elif "inset" in low:
            wf = "inset_cut"
        elif "extract" in low:
            wf = "extract_bevel"
        else:
            wf = "box_cut"
        side = "auto"
        for sname in ("top", "bottom", "front", "back", "left", "right", "through"):
            if re.search(rf"\b{sname}\b", low):
                side = sname
                break
        if "side" in low and side == "auto":
            side = "right"
        segs = _first_int(low, [r"\bsegments?\s+(\d+)"], 24) or 24
        count = _first_int(low, [r"\b(\d+)\s+(?:vents?|slots?|holes?|cuts?)\b", r"\bcount\s+(\d+)\b"], 1) or 1
        params: Dict[str, Any] = {
            "operation": wf,
            "side": side,
            "segments": segs,
            "count": min(16, max(1, count)),
            "bevel_after": "no bevel" not in low,
            "apply_cut": bool(re.search(r"\bapply\b", low)),
            "prefer_addon": True,
        }
        center = _extract_vec3(clause, "at|center")
        if center is not None:
            params["center"] = center
        size = _extract_vec3(clause, "size")
        if size is not None:
            params["size"] = size
        depth = _first_float(low, [r"\bdepth\s+(-?\d+(?:\.\d+)?)"])
        if depth is not None:
            params["depth"] = abs(depth)
        if re.search(r"\b(?:on|along|axis)\s+(?:the\s+)?[xyz]\b|\b[xyz]\s+axis\b", low):
            params["axis"] = _extract_axis(low, "Z")
        if tgt:
            params["target"] = tgt
        return [{"action": "boxcutter_workflow", "params": params}]

    # 6. Hard Ops workflows
    is_hardops = bool(re.search(r"\b(?:hard\s*ops|hardops|hops)\b|\b(?:c?sharpen|weighted\s+normals?|smart\s+apply|clean\s+mesh)\b", low))
    if is_hardops:
        tgt = _infer_target(clause, ctx)
        if "smart apply" in low or "apply all" in low:
            wf = "smart_apply"
        elif "clean" in low:
            wf = "clean_mesh"
        elif "weighted" in low:
            wf = "weighted_normals"
        elif "mirror" in low:
            wf = "mirror"
        elif "array" in low:
            wf = "array"
        elif "solidify" in low:
            wf = "solidify"
        elif "slice" in low:
            wf = "boolean_slice"
        elif "union" in low:
            wf = "boolean_union"
        elif "diff" in low or "boolean" in low:
            wf = "boolean_diff"
        elif "bevel" in low:
            wf = "bevel_finish"
        else:
            wf = "sharpen"
        params = {
            "operation": wf,
            "axis": _extract_axis(low, "X"),
            "width": _first_float(low, [r"\b(?:width|bevel)\s+(-?\d+(?:\.\d+)?)", r"\b(\d+(?:\.\d+)?)\s*(?:m|units?)?\b"], 0.02) or 0.02,
            "thickness": _first_float(low, [r"\bthickness\s+(-?\d+(?:\.\d+)?)"], 0.04) or 0.04,
            "count": _first_int(low, [r"\b(?:count|x)\s*(\d+)", r"(\d+)\s+(?:copies|times)\b"], 3) or 3,
            "segments": _first_int(low, [r"\bsegments?\s+(\d+)"], 3) or 3,
            "prefer_addon": True,
        }
        if tgt:
            params["target"] = tgt
        return [{"action": "hardops_workflow", "params": params}]

    # 6.5 Multi-part detailed 3D assemblies (before plain primitive fallback)
    is_non_build_verb = bool(
        re.search(r"\b(?:armature|rig|skeleton|camera|lighting|lights?|turntable|render|unwrap|uv\s*map)\b", low)
        and not re.search(r"\b(?:with|plus)\b", low)
    )
    matched_assembly = None if is_non_build_verb else next(
        (preset for pat, preset in ASSEMBLY_KEYWORDS if re.search(pat, low)), None
    )
    if matched_assembly and not re.search(r"\bprimitive\b", low):
        name_m = re.search(r"\b(?:named|called)\s+([A-Za-z][A-Za-z0-9_.\-]*)", clause, re.I)
        obj_name = name_m.group(1) if name_m else matched_assembly.title().replace("_", "")
        scale_val = _first_float(low, [r"\bscale\s+(\d+(?:\.\d+)?)", r"\bsize\s+(\d+(?:\.\d+)?)"], 1.0) or 1.0
        loc = _extract_vec3(clause, "at|location") or [0.0, 0.0, 0.0]
        ref = ctx.reference_image or {}
        prim_color = list(ref.get("primary_color") or [0.22, 0.25, 0.29, 1.0])
        acc_color = list(ref.get("accent_color") or [0.85, 0.14, 0.16, 1.0])
        for cname, rgba in COLOR_RGB.items():
            if re.search(rf"\b{cname}\b", low):
                acc_color = list(rgba)
                break
        props_vec = list(ref.get("proportions") or [1.0, 1.0, 1.0])
        ctx.last_created = f"{obj_name}_Hull" if matched_assembly in {"sci_fi_crate", "military_vehicle"} else obj_name
        ctx.active_object = ctx.last_created
        ctx.in_edit_mode = False
        return [{
            "action": "build_assembly",
            "params": {
                "preset": matched_assembly,
                "name": obj_name,
                "location": loc,
                "scale": scale_val,
                "proportions": props_vec,
                "primary_color": prim_color,
                "accent_color": acc_color,
                "detail_level": "high",
            },
        }]

    # 7. Create primitives
    _adjs = "|".join(
        list(COLOR_RGB)
        + ["metallic", "metal", "matte", "glossy", "shiny", "polished", "rough", "smooth", "small", "large", "big", "tall", "wide", "new", "clean"]
    )
    create_match = re.search(
        rf"\b(?:create|add|make|spawn|insert)\s+(?:a\s+|an\s+)?(?:(?:{_adjs})\s+){{0,4}}(" + "|".join(PRIMITIVE_ALIASES) + r")\b",
        low,
    )
    if create_match:
        prim = PRIMITIVE_ALIASES[create_match.group(1)]
        name_m = re.search(r"\b(?:named|called)\s+([A-Za-z][A-Za-z0-9_.\-]*)", clause, re.I)
        obj_name = name_m.group(1) if name_m else prim.title().replace("_", "")
        size = _first_float(low, [r"\bsize\s+(\d+(?:\.\d+)?)", r"\bradius\s+(\d+(?:\.\d+)?)"], 2.0) or 2.0
        loc = _extract_vec3(clause, "at|location") or [0.0, 0.0, 0.0]
        segs = _first_int(low, [r"\bsegments?\s+(\d+)", r"\bvertices\s+(\d+)"], 32) or 32
        params: Dict[str, Any] = {
            "primitive": prim,
            "name": obj_name,
            "size": size,
            "location": loc,
            "segments": segs,
        }
        ctx.last_created = obj_name
        ctx.active_object = obj_name
        ctx.in_edit_mode = False
        if obj_name not in ctx.scene_objects:
            ctx.scene_objects.append(obj_name)
        ops.append({"action": "create_primitive", "params": params})
        # Also apply inline color if mentioned alongside creation (e.g. "create a red metallic cube")
        for cname, rgba in COLOR_RGB.items():
            if re.search(rf"\b{cname}\b", low):
                ops.append({
                    "action": "assign_quick_material",
                    "params": {
                        "target": obj_name,
                        "name": f"{obj_name}_{cname.title()}",
                        "base_color": rgba,
                        "metallic": 0.85 if any(k in low for k in ("metal", "metallic", "steel", "titanium", "chrome", "gold", "copper")) else 0.1,
                        "roughness": 0.25 if any(k in low for k in ("gloss", "shiny", "polished", "chrome")) else 0.42,
                    },
                })
                break
        return ops

    # 8. Duplicate / Join / Origin / Apply / Organize / Parent
    if re.search(r"\bduplicate\b|\bclone\b", low):
        tgt = _infer_target(clause, ctx)
        offset = _extract_vec3(clause, "offset|by|at") or [2.0, 0.0, 0.0]
        p: Dict[str, Any] = {"linked": "linked" in low, "offset": offset}
        if tgt:
            p["target"] = tgt
        return [{"action": "duplicate_object", "params": p}]

    if re.search(r"\bapply\s+(?:all\s+)?(?:transforms?|scale|rotation|location)\b", low):
        tgt = _infer_target(clause, ctx)
        p = {
            "location": "location" in low or "all" in low or "transform" in low,
            "rotation": "rotation" in low or "all" in low or "transform" in low,
            "scale": "scale" in low or "all" in low or "transform" in low,
        }
        if tgt:
            p["target"] = tgt
        return [{"action": "apply_transforms", "params": p}]

    if re.search(r"\borigin\b", low):
        tgt = _infer_target(clause, ctx)
        otype = "ORIGIN_CURSOR" if "cursor" in low else ("ORIGIN_CENTER_OF_MASS" if "mass" in low else "ORIGIN_GEOMETRY")
        p = {"origin_type": otype}
        if tgt:
            p["target"] = tgt
        return [{"action": "set_origin", "params": p}]

    # 9. Edit-mode operations (select faces/edges, inset, extrude, bevel, subdivide, symmetrize)
    sel_match = re.search(r"\bselect\s+(all|none|boundary|non[- ]manifold|sharp\s+edges?|top\s+faces?|bottom\s+faces?|front\s+faces?|back\s+faces?|side\s+faces?)\b", low)
    if sel_match:
        tgt = _infer_target(clause, ctx)
        phrase = sel_match.group(1).replace(" ", "_").replace("-", "_")
        mapping = {
            "sharp_edge": "sharp_edges",
            "sharp_edges": "sharp_edges",
            "top_face": "top_faces",
            "top_faces": "top_faces",
            "bottom_face": "bottom_faces",
            "bottom_faces": "bottom_faces",
            "front_face": "front_faces",
            "front_faces": "front_faces",
            "back_face": "back_faces",
            "back_faces": "back_faces",
            "side_face": "side_faces",
            "side_faces": "side_faces",
        }
        sel_key = mapping.get(phrase, phrase)
        smode = "EDGE" if "edge" in sel_key or sel_key == "boundary" else "FACE"
        ctx.in_edit_mode = True
        p = {"select_mode": smode, "selection": sel_key}
        if tgt:
            p["target"] = tgt
        return [{"action": "edit_select", "params": p}]

    if re.search(r"\binset\b", low):
        tgt = _infer_target(clause, ctx)
        thickness = _first_float(low, [r"\bthickness\s+(\d+(?:\.\d+)?)", r"\binset\s+(?:by\s+)?(\d+(?:\.\d+)?)"], 0.08) or 0.08
        depth = _first_float(low, [r"\bdepth\s+(-?\d+(?:\.\d+)?)"], 0.0) or 0.0
        p = {"thickness": thickness, "depth": depth, "individual": "individual" in low}
        if tgt:
            p["target"] = tgt
        return [{"action": "edit_inset", "params": p}]

    if re.search(r"\bextrude\b", low):
        tgt = _infer_target(clause, ctx)
        dist = _first_float(low, [r"\bextrude(?:\s+along\s+[xyz])?\s+(?:by\s+)?(-?\d+(?:\.\d+)?)"], 0.35) or 0.35
        axis = _extract_axis(low, "NORMAL")
        p = {"distance": dist, "axis": axis}
        if tgt:
            p["target"] = tgt
        return [{"action": "edit_extrude", "params": p}]

    if re.search(r"\bsubdivide\b", low):
        tgt = _infer_target(clause, ctx)
        cuts = _first_int(low, [r"\bsubdivide\s+(?:by\s+)?(\d+)", r"\bcuts?\s+(\d+)"], 2) or 2
        p = {"cuts": cuts, "smoothness": _first_float(low, [r"\bsmooth(?:ness)?\s+(\d+(?:\.\d+)?)"], 0.0) or 0.0}
        if tgt:
            p["target"] = tgt
        return [{"action": "edit_subdivide", "params": p}]

    if re.search(r"\bsymmetrize\b", low):
        tgt = _infer_target(clause, ctx)
        direction = "POSITIVE_X" if "+x" in low or "positive x" in low else "NEGATIVE_X"
        p = {"direction": direction}
        if tgt:
            p["target"] = tgt
        return [{"action": "edit_mirror_symmetrize", "params": p}]

    if re.search(r"\bremove\s+doubles\b|\bmerge\s+(?:by\s+distance|vertices)\b", low):
        tgt = _infer_target(clause, ctx)
        dist = _first_float(low, [r"\bdistance\s+(\d+(?:\.\d+)?)"], 0.0005) or 0.0005
        p = {"distance": dist, "remove_doubles": True}
        if tgt:
            p["target"] = tgt
        return [{"action": "edit_loop_merge", "params": p}]

    # 10. Shading
    if re.search(r"\b(?:shade\s+smooth|smooth\s+shade|auto\s*smooth)\b", low):
        tgt = _infer_target(clause, ctx)
        p: Dict[str, Any] = {"smooth": True, "auto_smooth_deg": _first_float(low, [r"(\d+(?:\.\d+)?)\s*(?:deg|degree|°)"], 35.0)}
        if tgt:
            p["target"] = tgt
        return [{"action": "set_shading", "params": p}]
    if re.search(r"\b(?:shade\s+flat|flat\s+shade)\b", low):
        tgt = _infer_target(clause, ctx)
        p = {"smooth": False}
        if tgt:
            p["target"] = tgt
        return [{"action": "set_shading", "params": p}]

    # 11. Modifiers (Boolean / Bevel / Solidify / Mirror / Array / Subsurf / Decimate / Remesh / Wireframe)
    bool_m = re.search(
        r"\bboolean\s+(diff(?:erence)?|cut|union|intersect)\s+([A-Za-z0-9_.\-]+)\s+(?:with|by|using)\s+([A-Za-z0-9_.\-]+)",
        clause,
        re.I,
    )
    if bool_m:
        op_word = bool_m.group(1).upper()
        op_code = "UNION" if op_word == "UNION" else ("INTERSECT" if op_word == "INTERSECT" else "DIFFERENCE")
        return [{
            "action": "boolean_cut",
            "params": {
                "target": bool_m.group(2),
                "cutter": bool_m.group(3),
                "operation": op_code,
                "apply_cut": "apply" in low,
                "hide_cutter": True,
                "bevel_after": "bevel" in low,
            },
        }]

    if re.search(r"\bapply\s+modifier\s+([A-Za-z0-9_.\-]+)", clause, re.I):
        m = re.search(r"\bapply\s+modifier\s+([A-Za-z0-9_.\-]+)", clause, re.I)
        p = {"modifier_name": m.group(1)}
        tgt = _infer_target(clause, ctx)
        if tgt:
            p["target"] = tgt
        return [{"action": "apply_modifier", "params": p}]

    if re.search(r"\bbevel\b", low):
        tgt = _infer_target(clause, ctx)
        width = _first_float(low, [r"\bbevel\s+(?:by\s+|width\s+)?(\d+(?:\.\d+)?)", r"\bwidth\s+(\d+(?:\.\d+)?)"], 0.02) or 0.02
        segs = _first_int(low, [r"\bsegments?\s+(\d+)"], 3) or 3
        if "edit" in low or ctx.in_edit_mode:
            p = {"offset": width, "segments": segs}
            if tgt:
                p["target"] = tgt
            return [{"action": "edit_bevel", "params": p}]
        p = {"modifier_type": "BEVEL", "params": {"width": width, "segments": segs, "limit_method": "ANGLE"}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    if re.search(r"\bsolidify\b", low):
        tgt = _infer_target(clause, ctx)
        thickness = _first_float(low, [r"\b(?:solidify|thickness)\s+(?:by\s+)?(-?\d+(?:\.\d+)?)"], 0.04) or 0.04
        p = {"modifier_type": "SOLIDIFY", "params": {"thickness": thickness}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    if re.search(r"\bmirror\b", low):
        tgt = _infer_target(clause, ctx)
        axis = _extract_axis(low, "X")
        flags = [axis == "X", axis == "Y", axis == "Z"]
        p = {"modifier_type": "MIRROR", "params": {"use_axis": flags}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    if re.search(r"\barray\b", low):
        tgt = _infer_target(clause, ctx)
        count = _first_int(low, [r"\b(?:count|array)\s+(\d+)"], 3) or 3
        p = {"modifier_type": "ARRAY", "params": {"count": count}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    if re.search(r"\b(?:subsurf|subdivision(?:\s+surface)?)\b", low):
        tgt = _infer_target(clause, ctx)
        levels = _first_int(low, [r"\blevels?\s+(\d+)", r"\b(\d+)\s+levels?\b"], 2) or 2
        p = {"modifier_type": "SUBSURF", "params": {"levels": min(4, levels), "render_levels": min(4, levels)}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    if re.search(r"\bdecimate\b", low):
        tgt = _infer_target(clause, ctx)
        ratio = _first_float(low, [r"\b(?:decimate|ratio)\s+(\d+(?:\.\d+)?)"], 0.5) or 0.5
        p = {"modifier_type": "DECIMATE", "params": {"ratio": min(1.0, max(0.05, ratio))}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    if re.search(r"\bwireframe\b", low):
        tgt = _infer_target(clause, ctx)
        thickness = _first_float(low, [r"\bthickness\s+(\d+(?:\.\d+)?)"], 0.02) or 0.02
        p = {"modifier_type": "WIREFRAME", "params": {"thickness": thickness}}
        if tgt:
            p["target"] = tgt
        return [{"action": "add_modifier", "params": p}]

    # 12. Transforms: move / rotate / scale
    if re.search(r"\b(?:move|translate|position|rotate|turn|scale|resize)\b", low):
        tgt = _infer_target(clause, ctx)
        p: Dict[str, Any] = {"delta": " by " in low or "move " in low or "turn " in low or "rotate " in low}
        if tgt:
            p["target"] = tgt
        loc = _extract_vec3(clause, r"(?:move|translate|location|to|by)")
        if loc:
            p["location"] = loc
        elif re.search(r"\b(?:move|translate)\b", low):
            val = _first_float(low, [r"(-?\d+(?:\.\d+)?)"])
            if val is not None:
                axis = _extract_axis(low, "Z")
                p["location"] = [val if axis == "X" else 0.0, val if axis == "Y" else 0.0, val if axis == "Z" else 0.0]
        if re.search(r"\b(?:rotate|turn)\b", low):
            deg = _first_float(low, [r"(?:rotate|turn)\s+(?:by\s+)?(-?\d+(?:\.\d+)?)"], 45.0) or 45.0
            axis = _extract_axis(low, "Z")
            p["rotation_deg"] = [deg if axis == "X" else 0.0, deg if axis == "Y" else 0.0, deg if axis == "Z" else 0.0]
        if re.search(r"\b(?:scale|resize)\b", low):
            svec = _extract_vec3(clause, "scale")
            if svec:
                p["scale"] = svec
                p["delta"] = False
            else:
                fac = _first_float(low, [r"(?:scale|resize)\s+(?:by\s+)?(\d+(?:\.\d+)?)"], 1.5) or 1.5
                p["scale"] = [fac, fac, fac]
                p["delta"] = False
        if any(k in p for k in ("location", "rotation_deg", "scale")):
            return [{"action": "transform_object", "params": p}]

    # 13. UVs, Procedural PBR Materials, Lighting, Camera, Animation, Rigging & Render
    if re.search(r"\b(?:unwrap|uv\s*map|smart\s*uv|cube\s*project)\b", low):
        tgt = _infer_target(clause, ctx)
        p = {"method": "cube_project" if "cube" in low else "smart_project"}
        if tgt:
            p["target"] = tgt
        return [{"action": "unwrap_uvs", "params": p}]

    if re.search(r"\b(?:lighting|lights?|illumination)\b|\bcyberpunk\b.*\blight", low):
        style = "studio_3point"
        if "cyberpunk" in low or ("red" in low and "blue" in low):
            style = "cyberpunk_red_blue"
        elif "rim" in low or "dramatic" in low:
            style = "dramatic_rim"
        elif "sun" in low or "daylight" in low:
            style = "daylight_sun"
        elif "moody" in low or "dark" in low:
            style = "moody_dark"
        return [{"action": "setup_lighting", "params": {"style": style, "intensity": _first_float(low, [r"\bintensity\s+(\d+(?:\.\d+)?)"], 1.0) or 1.0}}]

    if re.search(r"\b(?:add|setup|frame|create)\s+(?:a\s+)?(?:hero|front|side|top|low\s+angle)?\s*camera\b|\bframe\s+(?:scene|shot|camera)\b", low):
        view = "hero_3quarter"
        for kw, v in (("front", "front"), ("side", "side"), ("top", "top"), ("low angle", "low_angle")):
            if kw in low:
                view = v
                break
        lens = _first_float(low, [r"\b(\d+(?:\.\d+)?)\s*mm\b", r"\blens\s+(\d+(?:\.\d+)?)"], 50.0) or 50.0
        return [{"action": "setup_camera", "params": {"view": view, "lens_mm": lens}}]

    if re.search(r"\b(?:turntable|spin\s+animation|360\s+animation)\b", low):
        tgt = _infer_target(clause, ctx)
        frames = _first_int(low, [r"\b(\d+)\s+frames?\b", r"\bend\s+(\d+)\b"], 120) or 120
        fps = _first_int(low, [r"\b(\d+)\s*fps\b"], 24) or 24
        p: Dict[str, Any] = {"frame_start": 1, "frame_end": max(12, frames), "fps": fps, "axis": _extract_axis(low, "Z")}
        if tgt:
            p["target"] = tgt
        return [{"action": "animate_turntable", "params": p}]

    if re.search(r"\b(?:armature|rig(?:\s+it)?|skeleton|add\s+bones?)\b", low):
        tgt = _infer_target(clause, ctx)
        preset = "turret_rig" if "turret" in low else ("mech_limb" if "limb" in low else ("single_bone" if "single" in low else "spine_chain"))
        weights = "ENVELOPE" if "envelope" in low else ("NONE" if "no weight" in low else "AUTOMATIC")
        p = {"preset": preset, "bind_weights": weights, "bones_count": _first_int(low, [r"\b(\d+)\s+bones?\b"], 3) or 3}
        if tgt:
            p["target"] = tgt
        return [{"action": "create_armature", "params": p}]

    if re.search(r"\brender\b", low):
        out_dir = ctx.output_dir or Path("outputs")
        out_file = str((out_dir / "_live_render.png").resolve())
        engine = "CYCLES" if "cycles" in low else ("EEVEE" if "eevee" in low else "AUTO")
        res = _first_int(low, [r"\b(512|768|1024|1080|1280)\b"], 768) or 768
        return [{"action": "render_scene", "params": {"filepath": out_file, "engine": engine, "resolution": res}}]

    matched_proc = next((preset for pat, preset in PROCEDURAL_MAT_PATTERNS if re.search(pat, low)), None)
    if matched_proc and not re.search(r"\bcube|cylinder|sphere\b", low):
        tgt = _infer_target(clause, ctx)
        p: Dict[str, Any] = {
            "preset": matched_proc,
            "wear": 0.45 if "weathered" in low or "worn" in low else 0.25,
            "selection_only": bool(re.search(r"\bselected\b|\bselection\b|\btop faces\b", low)),
        }
        matched_c = next((rgba for c, rgba in COLOR_RGB.items() if re.search(rf"\b{c}\b", low)), None)
        if matched_c:
            p["base_color"] = matched_c
        if tgt:
            p["target"] = tgt
        return [{"action": "assign_procedural_material", "params": p}]

    matched_color = next(((c, rgba) for c, rgba in COLOR_RGB.items() if re.search(rf"\b{c}\b", low)), None)
    if matched_color or re.search(r"\b(?:material|paint|color|shade)\b", low):
        cname, mat_rgba = matched_color or ("steel", COLOR_RGB["steel"])
        tgt = _infer_target(clause, ctx)
        p = {
            "name": f"RED_AI_{cname.title()}",
            "base_color": mat_rgba,
            "metallic": 0.85 if any(k in low for k in ("metal", "metallic", "steel", "titanium", "chrome", "gold", "copper", "silver")) else 0.12,
            "roughness": 0.25 if any(k in low for k in ("gloss", "shiny", "polished")) else 0.4,
        }
        if tgt:
            p["target"] = tgt
        return [{"action": "assign_quick_material", "params": p}]

    # 14. Rich Creative Noun Fallback (e.g. "build a futuristic reactor core")
    generic_build = re.search(r"\b(?:create|build|make|design|model|generate)\s+(?:a\s+|an\s+|the\s+)?(.{3,60})", low)
    if generic_build:
        label = re.sub(r"[^A-Za-z0-9_]+", "", generic_build.group(1).title())[:24] or "KitbashProp"
        ref = ctx.reference_image or {}
        props_vec = list(ref.get("proportions") or [1.0, 1.0, 1.0])
        acc = list(ref.get("accent_color") or [0.85, 0.14, 0.16, 1.0])
        for cname, rgba in COLOR_RGB.items():
            if re.search(rf"\b{cname}\b", low):
                acc = list(rgba)
                break
        ctx.last_created = label
        ctx.active_object = label
        return [{
            "action": "build_assembly",
            "params": {
                "preset": "kitbash_prop",
                "name": label,
                "proportions": props_vec,
                "primary_color": list(ref.get("primary_color") or [0.22, 0.25, 0.29, 1.0]),
                "accent_color": acc,
                "detail_level": "high",
            },
        }]

    return ops


def plan_deterministic(
    prompt: str,
    context: Optional[PlannerContext] = None,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Deterministically compile multi-step natural language (and optional reference image) into Blender ops."""
    ctx = context or PlannerContext()
    raw_ops: List[Dict[str, Any]] = []
    if ctx.reference_image and ctx.place_reference_plane:
        raw_ops.append({
            "action": "reference_image",
            "params": {
                "filepath": ctx.reference_image["filepath"],
                "view": "FRONT",
                "size": 3.0,
                "opacity": 0.45,
                "offset": [0.0, 1.8, 1.0],
            },
        })

    clauses = _split_clauses(prompt) if prompt.strip() else []
    if not clauses and ctx.reference_image:
        clauses = ["build kitbash prop from reference image", "setup studio lighting", "add hero camera"]

    unrecognized: List[str] = []
    for clause in clauses:
        compiled = _compile_clause(clause, ctx)
        if compiled:
            raw_ops.extend(compiled)
        else:
            unrecognized.append(clause)

    if not raw_ops:
        raise ValueError(
            "Could not parse Blender operations from prompt. Try describing an asset, "
            "reference image build, modifier, Hard Ops, Boxcutter, material, lighting, camera, or animation."
        )

    validated = validate_batch(raw_ops, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
    return {
        "schema_version": "redai.blender_ops.v1",
        "planner": "deterministic",
        "prompt": prompt,
        "reference_image": ctx.reference_image,
        "operations": [{"action": o["action"], "params": o["params"]} for o in validated],
        "destructive_actions": [o["action"] for o in validated if o["destructive"]],
        "unrecognized_clauses": unrecognized,
        "context": {
            "active_object": ctx.active_object,
            "last_created": ctx.last_created,
            "hops_available": ctx.hops_available,
            "boxcutter_available": ctx.boxcutter_available,
        },
    }


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        arr = re.search(r"(\[[\s\S]*\])", cleaned)
        if arr:
            cleaned = arr.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("LLM response JSON is not a list of operations")
    return parsed


def _encode_image_b64(path_str: str) -> str:
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _post_chat_completion(
    system_prompt: str,
    user_text: str,
    image_paths: Sequence[str],
    model: str,
    url: str,
    api_key: Optional[str] = None,
    timeout: float = 45.0,
) -> str:
    """Send multimodal chat message to Ollama (/api/chat) or OpenAI-compatible (/v1/chat/completions)."""
    clean_url = url.rstrip("/")
    is_openai_api = clean_url.endswith("/v1") or "/v1/" in clean_url or bool(api_key)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if is_openai_api:
        endpoint = clean_url if clean_url.endswith("/chat/completions") else (
            clean_url + ("/chat/completions" if clean_url.endswith("/v1") else "/v1/chat/completions")
        )
        if image_paths:
            user_content: Any = [{"type": "text", "text": user_text}]
            for img_p in image_paths:
                ext = Path(img_p).suffix.lower().lstrip(".") or "png"
                b64 = _encode_image_b64(img_p)
                user_content.append({"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}})
        else:
            user_content = user_text
        body = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.15,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    user_msg: Dict[str, Any] = {"role": "user", "content": user_text}
    if image_paths:
        user_msg["images"] = [_encode_image_b64(p) for p in image_paths]
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, user_msg],
        "stream": False,
        "options": {"temperature": 0.15},
    }).encode("utf-8")
    endpoint = clean_url + "/api/chat"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("message", {}).get("content", "")


def _query_llm(
    prompt: str,
    ctx: PlannerContext,
    model: str,
    url: str,
    api_key: Optional[str] = None,
    timeout: float = 45.0,
) -> List[Dict[str, Any]]:
    ref_summary = (
        f"Reference image analyzed: {ctx.reference_image['width']}x{ctx.reference_image['height']} "
        f"(orientation={ctx.reference_image['orientation']}, proportions={ctx.reference_image['proportions']}, "
        f"primary_color={ctx.reference_image['primary_color']}, accent_color={ctx.reference_image['accent_color']})."
        if ctx.reference_image else "No reference image attached."
    )
    system_prompt = (
        "You are RED AI's senior Blender 5.1 hard-surface artist, Hard Ops/Boxcutter specialist, lookdev & animation planner. "
        "Convert the user's request (and any attached reference image) into a rich multi-step JSON array of allowlisted Blender actions.\n"
        "Prefer `build_assembly` or compound multi-step edit/modifier/Hard Ops/Boxcutter/procedural material/lighting steps instead of bare primitives.\n\n"
        f"{describe_schema_for_prompt()}\n\n"
        f"Current live context: active_object={ctx.active_object!r}, "
        f"scene_objects={ctx.scene_objects[:25]!r}, "
        f"hops_available={ctx.hops_available}, boxcutter_available={ctx.boxcutter_available}.\n"
        f"{ref_summary}\n"
        "Respond with ONLY a valid JSON array."
    )
    images = [ctx.reference_image["filepath"]] if ctx.reference_image else []
    user_text = prompt or "Model this reference image as a multi-part Blender assembly with procedural materials and lighting."
    raw = _post_chat_completion(system_prompt, user_text, images, model=model, url=url, api_key=api_key, timeout=timeout)
    return _extract_json_array(raw)


def _extract_vision_decision(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
        if obj_match:
            cleaned = obj_match.group(1)
    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
        return {"done": False, "critique": "Planned iterative operations.", "operations": parsed}
    if isinstance(parsed, dict):
        return {
            "done": bool(parsed.get("done", False)),
            "critique": str(parsed.get("critique", "")).strip() or "Inspected viewport.",
            "operations": parsed.get("operations") if isinstance(parsed.get("operations"), list) else [],
        }
    raise ValueError("Vision LLM output must be a JSON object or operations list")


def _query_vision_step(
    prompt: str,
    ctx: PlannerContext,
    viewport_path: Path | str,
    prior_steps: Sequence[Dict[str, Any]],
    step_num: int,
    max_iterations: int,
    model: str,
    url: str,
    api_key: Optional[str] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    images: List[str] = []
    img_desc = []
    if ctx.reference_image:
        images.append(ctx.reference_image["filepath"])
        img_desc.append(f"Image {len(images)} is the TARGET REFERENCE IMAGE.")
    images.append(str(Path(viewport_path).resolve()))
    img_desc.append(f"Image {len(images)} is the CURRENT LIVE BLENDER 3D VIEWPORT.")

    history_summary = "; ".join(
        f"Step {s['step']}: {s.get('critique', '')}" for s in prior_steps[-4:]
    ) or "None yet (initial viewport state)."

    system_prompt = (
        "You are RED AI's visual Blender 5.1 artist running an Observe -> Critique -> Act loop.\n"
        f"{' '.join(img_desc)}\n"
        "Compare the current Blender 3D Viewport visually against the user's goal (and Target Reference Image if provided). "
        "Suggest the next concrete improvement steps using allowlisted Blender actions, or set done=true when the result matches well.\n\n"
        f"{describe_schema_for_prompt()}\n\n"
        f"Step {step_num} of {max_iterations}. Active object: {ctx.active_object!r}. "
        f"Scene objects: {ctx.scene_objects[:25]!r}. "
        f"HOps available={ctx.hops_available}, BoxCutter available={ctx.boxcutter_available}.\n"
        f"Prior steps: {history_summary}\n\n"
        'Respond with ONLY a JSON object: {"done": false, "critique": "what needs improvement visually", "operations": [...]}.'
    )
    user_text = prompt or "Build and visually refine the 3D scene in Blender to match the reference image."
    raw = _post_chat_completion(system_prompt, user_text, images, model=model, url=url, api_key=api_key, timeout=timeout)
    return _extract_vision_decision(raw)


def run_vision_loop(
    prompt: str,
    capture_fn,
    execute_fn,
    *,
    context_fn=None,
    image_path: Optional[Path | str] = None,
    place_reference_plane: bool = True,
    ollama_model: Optional[str] = None,
    ollama_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    max_iterations: int = 3,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
    stop_event=None,
    on_progress=None,
) -> Dict[str, Any]:
    """Iteratively observe the Blender viewport, visually critique against goal/reference, and execute next edits."""
    steps_limit = max(1, min(8, int(max_iterations)))
    model = (ollama_model or os.environ.get("RED_AI_LLM_MODEL") or os.environ.get("RED_AI_OLLAMA_MODEL") or "").strip()
    url = (ollama_url or os.environ.get("RED_AI_LLM_URL") or os.environ.get("RED_AI_OLLAMA_URL") or "http://127.0.0.1:11434").strip()
    api_key = (llm_api_key or os.environ.get("RED_AI_LLM_API_KEY") or "").strip() or None

    ref_info = inspect_reference_image(image_path) if image_path else None
    iterations: List[Dict[str, Any]] = []
    status = "completed"
    fallback_reason = None

    def _emit(cur_status: str, step: int, latest_vp: Optional[str] = None):
        if on_progress is not None:
            on_progress({
                "status": cur_status,
                "step": step,
                "max_iterations": steps_limit,
                "planner": f"vision:{model}" if model else "deterministic_single_pass",
                "latest_viewport": latest_vp,
                "iterations": list(iterations),
                "fallback_reason": fallback_reason,
            })

    latest_vp: Optional[str] = None
    for step in range(1, steps_limit + 1):
        if stop_event is not None and stop_event.is_set():
            status = "stopped"
            break

        before_vp = str(capture_fn(f"step{step}_observe"))
        latest_vp = before_vp
        ctx = context_fn() if context_fn is not None else PlannerContext()
        ctx.place_reference_plane = place_reference_plane and step == 1
        ctx.reference_image = ref_info

        if not model:
            plan = plan_deterministic(
                prompt, ctx, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive
            )
            ops = plan["operations"]
            exec_res = execute_fn(ops, confirm_destructive)
            after_vp = str(capture_fn(f"step{step}_after"))
            latest_vp = after_vp
            iterations.append({
                "step": step,
                "before_viewport": before_vp,
                "viewport": after_vp,
                "critique": "No external Vision LLM configured: built initial multi-step scene and captured Blender viewport. Configure Ollama/OpenAI Vision for iterative visual critique.",
                "done": True,
                "operations": ops,
                "execution": exec_res,
            })
            status = "completed_no_vlm"
            _emit(status, step, after_vp)
            break

        try:
            decision = _query_vision_step(
                prompt, ctx, before_vp, iterations, step, steps_limit,
                model=model, url=url, api_key=api_key,
            )
        except Exception as exc:
            fallback_reason = str(exc)
            if step == 1:
                plan = plan_deterministic(
                    prompt, ctx, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive
                )
                ops = plan["operations"]
                exec_res = execute_fn(ops, confirm_destructive)
                after_vp = str(capture_fn(f"step{step}_after"))
                latest_vp = after_vp
                iterations.append({
                    "step": step,
                    "before_viewport": before_vp,
                    "viewport": after_vp,
                    "critique": f"Vision LLM unavailable ({fallback_reason}); executed deterministic fallback and captured viewport.",
                    "done": True,
                    "operations": ops,
                    "execution": exec_res,
                })
                status = "completed_fallback"
            else:
                status = "stopped_on_error"
            _emit(status, step, latest_vp)
            break

        if stop_event is not None and stop_event.is_set():
            status = "stopped"
            break

        raw_ops = decision.get("operations", [])
        if not raw_ops:
            iterations.append({
                "step": step,
                "before_viewport": before_vp,
                "viewport": before_vp,
                "critique": decision.get("critique", "Scene matches target."),
                "done": True,
                "operations": [],
                "execution": None,
            })
            status = "completed"
            _emit(status, step, before_vp)
            break

        validated = validate_batch(raw_ops, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
        ops = [{"action": o["action"], "params": o["params"]} for o in validated]
        exec_res = execute_fn(ops, confirm_destructive)
        after_vp = str(capture_fn(f"step{step}_after"))
        latest_vp = after_vp
        iterations.append({
            "step": step,
            "before_viewport": before_vp,
            "viewport": after_vp,
            "critique": decision.get("critique", ""),
            "done": bool(decision.get("done", False)),
            "operations": ops,
            "execution": exec_res,
        })
        _emit("running" if not decision.get("done") and step < steps_limit else "completed", step, after_vp)
        if decision.get("done"):
            status = "completed"
            break

    return {
        "schema_version": "redai.vision_loop.v1",
        "status": status,
        "prompt": prompt,
        "planner": f"vision:{model}" if model else "deterministic_single_pass",
        "reference_image": ref_info,
        "latest_viewport": latest_vp,
        "iterations": iterations,
        "fallback_reason": fallback_reason,
    }


def plan_instructions(
    prompt: str,
    context: Optional[PlannerContext] = None,
    *,
    image_path: Optional[Path | str] = None,
    place_reference_plane: bool = True,
    ollama_model: Optional[str] = None,
    ollama_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Plan Blender instructions via optional Ollama/OpenAI-compatible LLM/VLM with smart deterministic fallback."""
    ctx = context or PlannerContext()
    ctx.place_reference_plane = place_reference_plane
    if image_path:
        ctx.reference_image = inspect_reference_image(image_path)

    model = (ollama_model or os.environ.get("RED_AI_LLM_MODEL") or os.environ.get("RED_AI_OLLAMA_MODEL") or "").strip()
    url = (ollama_url or os.environ.get("RED_AI_LLM_URL") or os.environ.get("RED_AI_OLLAMA_URL") or "http://127.0.0.1:11434").strip()
    api_key = (llm_api_key or os.environ.get("RED_AI_LLM_API_KEY") or "").strip() or None

    if model:
        try:
            llm_ops = _query_llm(prompt, ctx, model=model, url=url, api_key=api_key)
            validated = validate_batch(llm_ops, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
            provider = "llm" if ("/v1" in url or api_key) else "ollama"
            return {
                "schema_version": "redai.blender_ops.v1",
                "planner": f"{provider}:{model}",
                "prompt": prompt,
                "reference_image": ctx.reference_image,
                "operations": [{"action": o["action"], "params": o["params"]} for o in validated],
                "destructive_actions": [o["action"] for o in validated if o["destructive"]],
                "unrecognized_clauses": [],
                "context": {
                    "active_object": ctx.active_object,
                    "hops_available": ctx.hops_available,
                    "boxcutter_available": ctx.boxcutter_available,
                },
            }
        except Exception as exc:
            plan = plan_deterministic(
                prompt, ctx, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive
            )
            plan["planner"] = "deterministic_fallback"
            plan["llm_fallback_reason"] = str(exc)
            plan["ollama_fallback_reason"] = str(exc)
            return plan

    return plan_deterministic(
        prompt, ctx, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive
    )
