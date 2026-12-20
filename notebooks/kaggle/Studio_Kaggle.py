"""Optional local launcher for the existing RED AI studio. No jobs run at startup."""
import argparse
import base64
from functools import partial
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from redai import studio
from redai.__main__ import find_blender
from redai.engine import build as local_build
from redai.shape import check_glb


def make_job(directory, source, owner, dataset, uid, steps):
    from PIL import Image, ImageOps
    if source is None or source.suffix.lower() not in (".png",".jpeg",".jpg"):
        raise ValueError("Select Image and use a PNG or JPG")
    if not 1 <= steps <= 50:
        raise ValueError("Use 1–50 steps")
    with Image.open(source) as raw:
        if raw.width*raw.height > 25000000:
            raise ValueError("Resize the image to under 25 megapixels.")
        image = ImageOps.exif_transpose(raw).convert("RGBA")
    image.thumbnail((512,512))
    if not image.getchannel("A").getbbox():
        raise ValueError("The image is completely transparent")
    buf = io.BytesIO()
    image.save(buf,format="PNG")
    payload = {"id":uid,"steps":steps,"seed":42,"image":base64.b64encode(buf.getvalue()).decode("ascii")}
    notebook = json.loads((HERE/"RED_AI_Kaggle.ipynb").read_text(encoding="utf8"))
    settings = next(c for c in notebook["cells"] if c["id"]=="code-1")
    code = "".join(settings["source"])
    if code.count("\nJOB = None\n") != 1:
        raise ValueError("Use the unedited notebook from this kit")
    settings["source"] = code.replace("\nJOB = None\n","\nJOB = "+repr(payload)+"\n").splitlines(True)
    name = "red-ai-shape-"+uid
    handle = owner+"/"+name
    meta = {"id":handle,"title":"Red AI Shape "+uid,"code_file":"shape.ipynb",
            "is_private":True,"enable_gpu":True,"enable_internet":True,"language":"python",
            "kernel_type":"notebook","dataset_sources":[dataset],"kernel_sources":[],
            "competition_sources":[],"model_sources":[]}
    (directory/"shape.ipynb").write_text(json.dumps(notebook),encoding="utf8")
    (directory/"kernel-metadata.json").write_text(json.dumps(meta),encoding="utf8")
    return handle


def cli(*args):
    # Suppress raw CLI output in UI errors, including credentials and signed links.
    proc = subprocess.run(["kaggle","kernels",*args],capture_output=True,text=True,
                          encoding="utf8",errors="replace",timeout=180)
    if proc.returncode:
        raise RuntimeError("Kaggle CLI "+args[0]+" failed. Check account, dataset access and job status on Kaggle.")
    return proc.stdout


def submit(folder,source,owner,dataset,steps):
    def progress(message):
        (folder/"progress.txt").write_text(message,encoding="utf8")
    uid = uuid.uuid4().hex[:16]
    filename = "redai-"+uid+".glb"
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp)
        handle = make_job(job,source,owner,dataset,uid,steps)
        link = "https://www.kaggle.com/code/"+handle
        print("Job page",link,flush=True)
        (folder/"kaggle-job.txt").write_text(link)
        progress("Submitting private Kaggle run")
        cli("push","-p",str(job),"--accelerator","NvidiaTeslaT4","--timeout","1200")
    deadline = time.monotonic()+1800
    failures = 0
    while time.monotonic()<deadline:
        time.sleep(15)
        try:
            status = cli("status",handle).lower()
            failures = 0
        except (RuntimeError,subprocess.TimeoutExpired):
            failures += 1
            if failures < 5:
                continue
            raise RuntimeError("Unable to check the run. Check before retrying: "+link)
        if re.search(r"\b(error|failed|failure|canceled|cancelled|aborted|timed_out)\b",status):
            raise RuntimeError("Kaggle job stopped. Review the notebook logs: "+link)
        if re.search(r"\b(complete|completed|success|succeeded)\b",status):
            break
        progress("Kaggle is running" if "running" in status else "Waiting for Kaggle")
    else:
        raise RuntimeError("Local wait timed out. Check or stop the remote run: "+link)
    progress("Downloading GLB")
    dest = folder/"cloud"
    dest.mkdir()
    cli("output",handle,"-p",str(dest),"--file-pattern","^"+re.escape(filename)+"$")
    result = dest/filename
    if not result.is_file():
        raise RuntimeError("Output missing. Check notebook outputs: "+link)
    check_glb(result)
    return result


def runner(owner,dataset):
    def build(blender,folder,options,source=None,maps=None,model=None):
        if options.get("ai"):
            if not blender:
                raise RuntimeError("Configure local Blender before submitting a job")
            source = submit(folder,source,owner,dataset,int(options.get("steps",20)))
            options = {**options,"ai":False}
        return local_build(blender,folder,options,source,maps,model)
    return build


class ConnectedHandler(studio.Handler):
    def do_GET(self):
        if self.path!="/app.js":
            return super().do_GET()
        if not self.trusted():
            return self.send_error(403)
        script = (studio.WEB/"app.js").read_text(encoding="utf8")
        # Adapt the existing Studio controls for explicit, per-job GPU consent.
        if "await generate(data);" not in script:
            return self.send_error(409,"Use the matching RED AI version")
        script = script.replace("await generate(data);", """
        if(data.ai && !confirm("Upload this image into a new private Kaggle notebook and start a T4 run? The image and result stay on your Kaggle account until you delete the notebook."))return;
        await generate(data);""")
        script = script.replace("route();\n  if(info.history.length)", """route();
  $('gpu').textContent='Kaggle · batch mode';
  if(info.history.length)""")
        script = script.replace("Hunyuan3D 2.1","Hunyuan3D 2.1 · Kaggle")
        data = script.encode()
        self.headers_for("text/javascript",len(data))
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description="Start RED AI Studio with on-demand private Kaggle jobs.")
    parser.add_argument("--owner",required=True,help="Your own authenticated Kaggle username")
    parser.add_argument("--dataset",required=True,help="Exact attached dataset owner/slug")
    parser.add_argument("--blender")
    parser.add_argument("--port",type=int,default=8767)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.owner) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",args.dataset):
        parser.error("Provide a Kaggle username and dataset owner/slug")
    if not shutil.which("kaggle"):
        parser.error("Install the Kaggle CLI and sign in on this machine first")
    if not (studio.THREE/"build/three.module.js").is_file():
        parser.error("Run npm ci --omit=dev --ignore-scripts in RED_AI")
    blender = find_blender(args.blender)
    if not blender:
        parser.error("Point --blender at your local Blender executable")
    from PIL import Image
    if "--accelerator" not in cli("push","--help") or "--file-pattern" not in cli("output","--help"):
        parser.error("Update the Kaggle CLI")
    # Override only the worker reference in this process. All Blender work stays in RED AI.
    studio.build = runner(args.owner,args.dataset)
    app = studio.Studio(blender,Path("outputs"),None,[])
    app.info.update(ai=True,text_model=False)
    with ThreadingHTTPServer(("127.0.0.1",args.port),partial(ConnectedHandler,studio=app)) as server:
        print(f"Open http://127.0.0.1:{server.server_port} — Image → Hunyuan3D 2.1 · Kaggle",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
