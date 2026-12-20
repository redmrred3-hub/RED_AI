"""Hybrid human-like Blender 5.1 + Hard Ops / Boxcutter action planner.

Stage A: Deterministic multi-step command compiler (pure stdlib Python, zero
downloads, ideal for 8 GB RAM / Intel i3 PCs).
Stage B: Optional local Ollama LLM decomposer (opt-in via model name or env),
strictly schema-validated via `redai.blender_schema.validate_batch` with clean
fallback to Stage A when unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.request

from redai.blender_schema import (
    describe_schema_for_prompt,
    validate_batch,
)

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

    # 5. Boxcutter hard-surface cuts
    is_boxcutter = bool(re.search(r"\b(?:box\s*cutter|boxcutter|bc)\b|\b(?:circle|ngon|slice|inset)\s+cut\b|\bcut\s+(?:a\s+)?(?:box|hole|slot|circle|cylinder|ngon|slice)\b|\bextract\s+bevel\b", low))
    if is_boxcutter:
        tgt = _infer_target(clause, ctx)
        if re.search(r"\b(?:circle|round|cylinder|hole)\b", low):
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
        center = _extract_vec3(clause, "at|center") or [0.0, 0.0, 0.5]
        size = _extract_vec3(clause, "size") or [0.8, 0.8, 1.2]
        depth = _first_float(low, [r"\bdepth\s+(-?\d+(?:\.\d+)?)"], size[2]) or 1.2
        segs = _first_int(low, [r"\bsegments?\s+(\d+)"], 24) or 24
        params = {
            "operation": wf,
            "axis": _extract_axis(low, "Z"),
            "center": center,
            "size": size,
            "depth": abs(depth),
            "segments": segs,
            "apply_cut": bool(re.search(r"\bapply\b", low)),
            "prefer_addon": True,
        }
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

    # 13. UVs & Materials
    if re.search(r"\b(?:unwrap|uv\s*map|smart\s*uv|cube\s*project)\b", low):
        tgt = _infer_target(clause, ctx)
        p = {"method": "cube_project" if "cube" in low else "smart_project"}
        if tgt:
            p["target"] = tgt
        return [{"action": "unwrap_uvs", "params": p}]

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

    return ops


def plan_deterministic(
    prompt: str,
    context: Optional[PlannerContext] = None,
    *,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Deterministically compile multi-step natural language into validated Blender ops."""
    ctx = context or PlannerContext()
    clauses = _split_clauses(prompt)
    raw_ops: List[Dict[str, Any]] = []
    unrecognized: List[str] = []
    for clause in clauses:
        compiled = _compile_clause(clause, ctx)
        if compiled:
            raw_ops.extend(compiled)
        else:
            unrecognized.append(clause)

    if not raw_ops:
        raise ValueError(
            "Could not parse Blender operations from prompt. Try concrete modeling, "
            "modifier, edit-mode, Hard Ops, Boxcutter, UV, or material instructions."
        )

    validated = validate_batch(raw_ops, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
    return {
        "schema_version": "redai.blender_ops.v1",
        "planner": "deterministic",
        "prompt": prompt,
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


def _query_ollama(
    prompt: str,
    ctx: PlannerContext,
    model: str,
    url: str,
    timeout: float = 30.0,
) -> List[Dict[str, Any]]:
    system_prompt = (
        "You are RED AI's Blender 5.1 Assistant. Convert the user's 3D instruction into a concise JSON array "
        "of allowlisted Blender actions.\n\n"
        f"{describe_schema_for_prompt()}\n\n"
        f"Current live context: active_object={ctx.active_object!r}, "
        f"scene_objects={ctx.scene_objects[:25]!r}, "
        f"hops_available={ctx.hops_available}, boxcutter_available={ctx.boxcutter_available}.\n"
        "Respond with ONLY the JSON array and nothing else."
    )
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    endpoint = url.rstrip("/") + "/api/chat"
    req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "")
    return _extract_json_array(content)


def plan_instructions(
    prompt: str,
    context: Optional[PlannerContext] = None,
    *,
    ollama_model: Optional[str] = None,
    ollama_url: Optional[str] = None,
    allowed_roots: Optional[Sequence[Path]] = None,
    confirm_destructive: bool = False,
) -> Dict[str, Any]:
    """Plan Blender instructions via optional local Ollama LLM with safe deterministic fallback."""
    ctx = context or PlannerContext()
    model = (ollama_model or os.environ.get("RED_AI_OLLAMA_MODEL") or "").strip()
    url = (ollama_url or os.environ.get("RED_AI_OLLAMA_URL") or "http://127.0.0.1:11434").strip()

    if model:
        try:
            llm_ops = _query_ollama(prompt, ctx, model=model, url=url)
            validated = validate_batch(llm_ops, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
            return {
                "schema_version": "redai.blender_ops.v1",
                "planner": f"ollama:{model}",
                "prompt": prompt,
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
            plan["ollama_fallback_reason"] = str(exc)
            return plan

    return plan_deterministic(
        prompt, ctx, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive
    )
