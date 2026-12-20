"""Shared CLI, notebook and browser entry points for RED AI creation."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid
import zipfile

from .resources import discover, maps_in
from .shape import check_glb, generate_shape

COLORS = {"red": (.9,.032,.027), "blue": (.015,.20,.95), "orange": (1,.21,.01),
          "gold": (.94,.5,.07), "green": (.028,.61,.25), "black": (.02,.025,.04),
          "white": (.85,.87,.91), "purple": (.44,.08,.86)}
NOUNS = {"robot":"robot", "bot":"robot", "character":"robot", "drone":"drone",
         "chair":"chair", "desk":"desk", "table":"desk", "box":"crate",
         "crate":"crate", "sphere":"sphere", "ball":"sphere", "cube":"cube"}
PRODUCTS = ("asset.glb","asset.blend","Mixer.obj","Unreal.fbx","report.json",
            "render.png","AmbientOcclusion.png","shape.reference.png","bundle.zip")


def plan(options, source=None, maps=None):
    prompt = options.get("prompt","").lower()
    words = re.findall("[a-z]+",prompt)
    kind = next((NOUNS[w] for w in words if w in NOUNS), None)
    if source:
        suffix = source.suffix.lower()
        kind = {".glb":"glb",".blend":"blend",".jpg":"relief",".jpeg":"relief",".png":"relief"}.get(suffix)
        if not kind or not source.is_file():
            raise ValueError("Use a GLB, Blender project, PNG or JPEG")
        if kind == "glb":
            check_glb(source)
    if not kind:
        raise ValueError("Choose robot, drone, chair, desk, crate, sphere or cube, or supply a file.")
    color = next((COLORS[w] for w in words if w in COLORS),COLORS["red"])
    def number(pattern, default):
        match = re.search(r"\b(?:" + pattern + r")\s+(?:by\s+)?(-?\d+(?:\.\d+)?)",prompt)
        return float(match[1]) if match else float(default)
    scale = number("scale",options.get("scale",1))
    turn = number("turn|rotate",options.get("turn",0))
    bevel = number("bevel",options.get("bevel",0))
    if not 0 <= bevel <= .25:
        raise ValueError("Use a bevel width between 0 and 0.25 Blender units")
    if not .05 <= scale <= 10 or not -360 <= turn <= 360:
        raise ValueError("Scale or rotation outside allowed range")
    return dict(kind=kind,accent=color,scale=scale,turn=turn,maps=maps or {},
                smooth="smooth" in words or bool(options.get("smooth")),bevel=bevel,
                target=options.get("target"),recolor=any(w in COLORS for w in words),
                input=str(source.resolve()) if source else None,
                animate=bool(options.get("animate") or {"wave","waving"} & set(words)),
                **{k:bool(options.get(k)) or k in words for k in ("bake","render","unwrap")})


def new_folder(parent):
    path = Path(parent).resolve()/uuid.uuid4().hex[:16]
    path.mkdir(parents=True,exist_ok=False)
    return path


def build(blender, folder, options, source=None, maps=None, model=None):
    if not blender:
        raise ValueError("Blender unavailable. Set RED_AI_BLENDER to the executable.")
    def stage(label):
        (folder/"progress.txt").write_text(label)
    if options.get("ai"):
        if not model:
            raise ValueError("Attach a checked Hunyuan model folder first")
        if source and source.suffix.lower() not in {".png",".jpg",".jpeg"}:
            raise ValueError("Hunyuan requires an image")
        stage("Generating shape")
        source = generate_shape(model,folder/"shape.glb",image=source,
                                prompt=options.get("prompt",""),text_model=os.environ.get("RED_AI_TEXT_MODEL"),
                                steps=int(options.get("steps",20)))
    spec = plan(options,source,maps)
    if spec["maps"] and (spec["unwrap"] or spec["bake"]):
        raise ValueError("Unwrap and bake before painting. Applying maps must preserve painted UVs.")
    spec_path = folder/"job.json"
    spec_path.write_text(json.dumps(spec),encoding="utf8")
    stage("Starting Blender")
    command = [str(blender),"--background","--factory-startup","--disable-autoexec","--threads","2"]
    if spec["kind"] == "blend":
        command.append(spec["input"])
    script = Path(__file__).with_name("blender_build.py").resolve()
    with (folder/"blender.log").open("wb") as log, tempfile.TemporaryDirectory() as config:
        run = subprocess.run([*command,"--python-exit-code","1","--python",str(script),"--",str(spec_path)],
                             stdout=log,stderr=subprocess.STDOUT,timeout=600,
                             env={**os.environ,"BLENDER_USER_RESOURCES":config})
    if run.returncode:
        error = folder/"error.txt"
        raise RuntimeError(error.read_text(encoding="utf8") if error.exists() else "Blender failed. See blender.log")
    for name in PRODUCTS[:5]:
        if not (folder/name).stat().st_size:
            raise RuntimeError(f"Empty export: {name}")
    check_glb(folder/"asset.glb")
    report = json.loads((folder/"report.json").read_text(encoding="utf8"))
    with zipfile.ZipFile(folder/"bundle.zip","x",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as bundle:
        for name in PRODUCTS[:-1]:
            if (folder/name).is_file():
                bundle.write(folder/name,name)
        for key,file in spec["maps"].items():
            bundle.write(file,"maps/"+key+Path(file).suffix)
    stage("Ready")
    return {"folder":str(folder),"counts":report["mesh_totals"],"issues":report["issue_counts"],
            "files":[name for name in PRODUCTS if (folder/name).is_file()]}


def add_commands(commands):
    inputs = commands.add_parser("inputs", help="Inspect dataset folders without loading weights")
    inputs.add_argument("root",type=Path)
    studio = commands.add_parser("studio",help="Start local RED AI browser workspace")
    studio.add_argument("--port",type=int,default=8765)
    create = commands.add_parser("create", help="Build or edit an asset and export a new bundle")
    create.add_argument("prompt",nargs="?",default="")
    create.add_argument("--input",type=Path)
    create.add_argument("--maps",type=Path,help="One Quixel Mixer export folder")
    create.add_argument("--turn",type=float,default=0)
    create.add_argument("--bevel",type=float,default=0)
    create.add_argument("--target",help="Exact mesh name for smooth, bevel or recolor edits")
    create.add_argument("--smooth",action="store_true")
    create.add_argument("--scale",type=float,default=1)
    create.add_argument("--steps",type=int,default=20)
    for key in ("bake","render","animate","unwrap","ai"):
        create.add_argument("--"+key,action="store_true")
    for parser in (studio,create):
        parser.add_argument("--blender")
        parser.add_argument("--datasets",type=Path)
        parser.add_argument("--outputs",type=Path,default=Path("outputs"))


def execute(args,blender):
    if args.command == "inputs":
        print(json.dumps(discover(args.root),indent=2))
        return 0
    data = discover(args.datasets) if args.datasets else {"models":[],"libraries":[]}
    models = [m for m in data["models"] if m["ready"]]
    model = models[0] if len(models)==1 else None
    if args.command == "studio":
        from .studio import serve
        serve(blender,args.outputs,args.port,model,data["libraries"])
        return 0
    maps = maps_in(args.maps) if args.maps else {}
    if args.maps and not maps:
        raise ValueError("No recognized PBR maps")
    result = build(blender,new_folder(args.outputs),vars(args),args.input,maps,model)
    print(json.dumps(result,indent=2))
    return 0
