# RED AI · Kaggle to Studio

Paste each Python block into its own Kaggle cell. For automatic Studio jobs, use the notebook and connector in this kit together.

## Cell 1 — Settings and job input

Keep this notebook private. Enable Internet. Attach the trusted Hunyuan3D 2.1 weights as a dataset. For a manual run, attach an image dataset containing reference.png or set IMAGE_PATH below. First use CPU and leave RUN_GPU off. Once checks pass, select a T4, set RUN_GPU to True and run from the top. The optional Studio launcher fills JOB automatically.

```python
from pathlib import Path
import base64, gc, importlib.util, json, os, re, subprocess, sys, tempfile, uuid

RUN_GPU = False
IMAGE_PATH = ""       # e.g. /kaggle/input/.../reference.png
MODEL_ROOT = ""       # only needed if more than one model is detected
STEPS, SEED = 20, 42
JOB = None

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
assert INPUT.is_dir() and WORK.is_dir(), "Use a Kaggle notebook with the weight dataset attached"
CACHE = Path(tempfile.mkdtemp(prefix="redai-"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GIT_LFS_SKIP_SMUDGE="1",
                  GIT_TERMINAL_PROMPT="0", TOKENIZERS_PARALLELISM="false")
if JOB is not None:
    assert re.fullmatch("[a-f0-9]{16}", JOB["id"])
    RUN_GPU, STEPS, SEED = True, int(JOB["steps"]), int(JOB["seed"])
assert 1 <= STEPS <= 50
job_id = JOB["id"] if JOB is not None else uuid.uuid4().hex[:16]
print("Job", job_id, "|", "GPU run" if RUN_GPU else "CPU checks only")
```

## Cell 2 — Pull RED AI from GitHub

The two source revisions below match this handoff. Temporary checkouts keep model files and Git history out of saved notebook outputs.

```python
def pull_source(repo, revision, folder, paths):
    target = CACHE / folder
    if not target.exists():
        def git(*args):
            subprocess.run(["git", *args], cwd=target, check=True, timeout=240)
        target.mkdir()
        git("init","-q")
        git("remote","add","origin","https://github.com/" + repo + ".git")
        git("fetch","--quiet","--depth=1","--filter=blob:none","origin",revision)
        git("checkout","-q","FETCH_HEAD","--",*paths)
    print(repo, revision[:12])
    return target

RED = pull_source("redmrred3-hub/RED_AI","04dd2f1e70a3e2b647646eceaac4ba8b0f0bfbdc","RED_AI",["redai"])
sys.path.insert(0, str(RED))
from redai.resources import discover, model_info
from redai.shape import check_glb
```

## Cell 3 — Locate mounted model files

The scanner checks for DiT and VAE directories and nonempty YAML files. File sizes are a sanity check only. Use the official combined shape checkpoint, which includes the inference VAE. The Quixel library is optional here.

```python
inventory = discover(INPUT)
print(json.dumps(inventory["models"], indent=2))
for lib in inventory["libraries"]:
    print("Material library", lib["root"], len(lib["packs"]), "packs", lib["errors"])
candidates = [model_info(Path(MODEL_ROOT))] if MODEL_ROOT else inventory["models"]
ready = [m for m in candidates if m["ready"]]
if len(ready) != 1:
    raise ValueError("Need one complete set. Check the dataset mount, file sizes and config.yaml. Set MODEL_ROOT to disambiguate.")
model = ready[0]
for component in ("dit","vae"):
    for field in ("config","checkpoint"):
        with Path(model[component][field]).open("rb") as stream:
            assert stream.read(1), "Unreadable file"
print("Using",model["root"])
```

## Cell 4 — Pull the official Hunyuan shape runtime

This fetches the shape code only. It does not download Tencent model weights or texture generation packages.

```python
TENCENT = pull_source("Tencent-Hunyuan/Hunyuan3D-2.1","82920d643c0dc2f7bfd7255f45f62d386edfe60c",
                      "Hunyuan3D-2.1",["hy3dshape/hy3dshape"])
sys.path.insert(0, str(TENCENT/"hy3dshape"))
assert (TENCENT/"hy3dshape/hy3dshape/pipelines.py").is_file()
```

## Cell 5 — Check dependencies and import the runtime

Only missing shape dependencies are requested. The installed torch and torchvision versions are constrained. If this fails, keep the traceback, stop the GPU and check the Kaggle image. Do not blindly reinstall CUDA.

```python
from importlib.metadata import version
import torch, torchvision
print("Torch",torch.__version__,"Torchvision",torchvision.__version__,"CUDA build",torch.version.cuda)
pins = CACHE/"constraints.txt"
pins.write_text("\n".join(f"{name}=={version(name)}" for name in ("torch","torchvision")))
deps = {"PIL":"Pillow","numpy":"numpy","cv2":"opencv-python-headless","einops":"einops",
        "safetensors":"safetensors","yaml":"PyYAML","tqdm":"tqdm","timm":"timm",
        "transformers":"transformers>=4.46,<5","diffusers":"diffusers>=0.30,<0.37",
        "accelerate":"accelerate","skimage":"scikit-image","scipy":"scipy",
        "trimesh":"trimesh>=4","pymeshlab":"pymeshlab","omegaconf":"omegaconf"}
missing = [package for module,package in deps.items() if importlib.util.find_spec(module) is None]
print("Missing packages",missing)
if missing:
    subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                    "--quiet","-c",str(pins),*missing],check=True,timeout=420)
    importlib.invalidate_caches()
from PIL import Image, ImageOps
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
print("Hunyuan3D 2.1 shape runtime imported")
```

## Cell 6 — Prepare the image

A centered transparent PNG with one visible object is best. There is no hidden background-removal download. The model is image-conditioned. Text edits can be applied later in Blender.

```python
from IPython.display import display, FileLink
if JOB is not None:
    reference = CACHE/"source.png"
    reference.write_bytes(base64.b64decode(JOB.pop("image"),validate=True))
elif IMAGE_PATH:
    reference = Path(IMAGE_PATH)
else:
    files = [p for p in INPUT.rglob("reference.png") if p.is_file()]
    reference = files[0] if len(files)==1 else None
if reference is None or not reference.is_file():
    print("Attach a reference.png dataset or fill IMAGE_PATH, then rerun this cell.")
    if RUN_GPU:
        raise ValueError("Missing or ambiguous input image")
else:
    with Image.open(reference) as raw:
        assert raw.width*raw.height <= 25000000, "Resize the input first"
        image = ImageOps.exif_transpose(raw).convert("RGBA")
    image.thumbnail((1024,1024))
    if image.getchannel("A").getbbox() is None:
        raise ValueError("The image is fully transparent")
    print("Image ready",image.size)
    if JOB is None:
        preview = image.copy()
        preview.thumbnail((300,300))
        display(preview)
```

## Cell 7 — Load Hunyuan3D 2.1 in FP16

The model loads only if RUN_GPU is enabled. A 10 GiB free-memory check cannot guarantee that a run fits. Use only trusted Tencent weights and configuration files.

```python
if RUN_GPU:
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU T4 notebook accelerator and restart from cell 1.")
    if "pipeline" in globals():
        del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(0)[0]/2**30
    print(torch.cuda.get_device_name(0),round(free,2),"GiB free")
    if free < 10:
        raise MemoryError("Release other GPU models first")
    dit = model["dit"]
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        dit["checkpoint"], dit["config"], device="cuda", dtype=torch.float16,
        use_safetensors=dit["checkpoint"].endswith(".safetensors"))
    print("Hunyuan3D 2.1 loaded")
else:
    print("Preflight only. No model loaded.")
```

## Cell 8 — Generate one mesh and validate the GLB

Uses the RED AI shape settings. The job writes one uniquely named GLB. The automatic Studio connector reads this filename directly.

```python
if RUN_GPU:
    output = WORK / f"redai-{job_id}.glb"
    if output.exists():
        raise FileExistsError("Run from cell 1 for a new job ID")
    try:
        with torch.inference_mode():
            mesh = pipeline(image=image, num_inference_steps=STEPS, octree_resolution=256,
                            num_chunks=4000, generator=torch.Generator(device="cuda").manual_seed(SEED))[0]
        if mesh is None or len(mesh.faces)==0:
            raise RuntimeError("No mesh. Try a better foreground cutout.")
        with output.open("xb") as f:
            f.write(mesh.export(file_type="glb"))
        print("Meshes",check_glb(output),"Faces",len(mesh.faces),"Bytes",output.stat().st_size)
    finally:
        if "pipeline" in globals():
            del pipeline
        gc.collect()
        torch.cuda.empty_cache()
```

## Cell 9 — Return the asset to RED AI Studio

For a manual test, download the GLB or save notebook outputs before ending the session. Open Studio → Edit 3D, clear Use current preview, select the GLB, then Generate asset. For automatic mode, the companion launcher downloads the matching output and runs Blender locally. No public server is exposed.

```python
if RUN_GPU:
    print("Saved", output)
    if JOB is None:
        os.chdir(WORK)
        display(FileLink(output.name))
else:
    print("CPU checks finished. Next select a T4 and set RUN_GPU = True for one manual test.")
```
