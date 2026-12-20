"""Optional local-weights image-to-shape adapter. No downloads on import."""
import gc
import importlib.util
import json
import os
from pathlib import Path
import struct


def check_glb(path):
    with Path(path).open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("Incomplete GLB header")
        magic, version, size, length, kind = struct.unpack("<4sIII4s", header)
        if (magic, version, kind) != (b"glTF", 2, b"JSON") or size != Path(path).stat().st_size or not 0 < length <= 16_777_216:
            raise ValueError("Expected a self-contained GLB 2 file")
        doc = json.loads(stream.read(length))
        if not doc.get("meshes") or any("uri" in entry for k in ("buffers", "images") for entry in doc.get(k, [])):
            raise ValueError("Use a mesh GLB with embedded buffers and images")
        return len(doc["meshes"])


def availability():
    missing = [name for name in ("torch", "hy3dshape", "trimesh", "PIL")
               if not importlib.util.find_spec(name)]
    info = {"missing": missing, "gpu": None, "free_gib": 0}
    if "torch" not in missing:
        import torch
        if torch.cuda.is_available():
            info.update(gpu=torch.cuda.get_device_name(), free_gib=round(torch.cuda.mem_get_info()[0] / 2**30, 2))
    return info


def generate_shape(model, output, *, image=None, prompt="", text_model=None, steps=20, seed=42):
    """Return the path of a new GLB. Text-only needs a local Diffusers pipeline."""
    info = availability()
    if not model.get("ready") or info["missing"] or info["free_gib"] < 10:
        raise RuntimeError(f"Check model files, runtime and at least 10 GiB free VRAM. {info}")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= steps <= 50:
        raise ValueError("Use 1 to 50 steps")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from PIL import Image
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    if image is None:
        if not prompt.strip() or not text_model or not Path(text_model).is_dir():
            raise ValueError("Provide an image or configure a local text-to-image model")
        from diffusers import AutoPipelineForText2Image
        painter = AutoPipelineForText2Image.from_pretrained(
            str(text_model), torch_dtype=torch.float16, local_files_only=True, use_safetensors=True)
        painter.enable_model_cpu_offload()
        image = painter(prompt + ", isolated object, centered, plain white background",
                        width=512, height=512, num_inference_steps=steps,
                        generator=torch.Generator().manual_seed(seed)).images[0]
        with output.with_suffix(".reference.png").open("xb") as reference_file:
            image.save(reference_file,format="PNG")
        del painter
        gc.collect()
        torch.cuda.empty_cache()
    else:
        with Image.open(image) as reference:
            reference.thumbnail((1024, 1024))
            image = reference.convert("RGBA")
    # The official DiT pipeline checkpoint contains the inference VAE.
    dit = model["dit"]
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        dit["checkpoint"], dit["config"], device="cuda", dtype=torch.float16,
        use_safetensors=dit["checkpoint"].endswith(".safetensors"))
    try:
        with torch.inference_mode():
            mesh = pipeline(image=image, num_inference_steps=steps, octree_resolution=256,
                            num_chunks=4000, generator=torch.Generator(device="cuda").manual_seed(seed))[0]
            data = mesh.export(file_type="glb")
            with output.open("xb") as stream:
                stream.write(data)
            check_glb(output)
            return output
    finally:
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
