"""Inspect mounted inputs without loading any weights or starting CUDA."""
import json
import re
from pathlib import Path


def maps_in(folder):
    maps = {}
    for file in sorted(Path(folder).iterdir()):
        if file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".exr"} or not file.is_file():
            continue
        key = re.sub("[^a-z0-9]", "", file.stem.lower())
        for role, terms in {
            "normal_gl": ("normalgl", "normalopengl"), "normal_dx": ("normaldx", "normaldirectx"),
            "ao": ("ambientocclusion", "occlusion"), "color": ("basecolor", "albedo", "color", "diffuse"),
            "roughness": ("roughness",), "metallic": ("metalness", "metallic"),
            "displacement": ("displacement", "height"), "normal": ("normal",)
        }.items():
            if any(term in key for term in terms) or (role == "ao" and re.search(r"(^|[_ -])ao($|[_ -])", file.stem, re.I)):
                if file.stat().st_size:
                    maps.setdefault(role, str(file.resolve()))
                break
    return maps


def model_info(root):
    info = {}
    for key, minimum in (("dit", 6_000_000_000), ("vae", 500_000_000)):
        folder = root / f"hunyuan3d-{key}-v2-1"
        configs = [p for p in folder.glob("*.y*ml") if p.is_file() and p.stat().st_size]
        choices = [p for p in folder.glob("*") if p.is_file() and
                   p.suffix.lower() in {".ckpt", ".safetensors", ".pth", ".bin", ".pt"}]
        choices.sort(key=lambda p: ("fp16" not in p.name, p.suffix != ".safetensors", p.name))
        weight = next((p for p in choices if p.stat().st_size >= minimum), None)
        config = next((p for p in configs if p.name == "config.yaml"), None)
        if not config and len(configs) == 1:
            config = configs[0]
        info[key] = {"config": str(config) if config else None,
                     "checkpoint": str(weight) if weight else None,
                     "files": {p.name: p.stat().st_size for p in choices}}
    return {"root": str(root), **info, "ready": all(v["config"] and v["checkpoint"] for v in info.values())}


def library_info(root):
    errors = []
    for name in ("materials", "records"):
        if not (root / name).is_dir() or not any((root / name).iterdir()):
            errors.append(f"Missing or empty {name}/")
    if not (root / "README.md").is_file():
        errors.append("Missing README.md")
    try:
        index = json.loads((root / "dataset_index.json").read_text(encoding="utf-8-sig"))
        if not isinstance(index, (dict, list)) or not index:
            errors.append("Empty material index")
    except (OSError, ValueError):
        errors.append("Missing or invalid dataset_index.json")
    packs = {}
    base = root / "materials"
    if base.is_dir():
        for folder in [base, *(p for p in base.rglob("*") if p.is_dir())]:
            maps = maps_in(folder)
            if maps:
                packs[str(folder.relative_to(base))] = maps
    if not packs:
        errors.append("No unpacked texture maps")
    return {"root": str(root), "packs": packs, "errors": errors}


def discover(path):
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError(f"Input folder unavailable: {path}")
    models, materials = set(), set()
    for entry in [path, *path.rglob("hunyuan3d-dit-v2-1"), *path.rglob("hunyuan3d-vae-v2-1")]:
        if entry.name in {"hunyuan3d-dit-v2-1", "hunyuan3d-vae-v2-1"}:
            models.add(entry.parent)
    for name in ("dataset_index.json", "RED_AI_QUIXEL_MIXER_DATASET"):
        for entry in path.rglob(name):
            materials.add(entry if entry.is_dir() else entry.parent)
    if (path / "materials").is_dir():
        materials.add(path)
    return {"models": [model_info(root) for root in sorted(models)],
            "libraries": [library_info(root) for root in sorted(materials)]}
