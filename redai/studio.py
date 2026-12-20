"""Single-user loopback studio. No shell, arbitrary project paths or public endpoints."""
import base64
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
from threading import Lock, Thread
from urllib.parse import urlsplit

from .engine import build, new_folder, PRODUCTS
from .resources import maps_in
from .shape import availability

WEB = Path(__file__).with_name("web")
THREE = WEB.parent.parent / "node_modules" / "three"
LIMIT = 72 * 1024**2


def upload(folder, item, *, texture=False):
    name = item["name"]
    if not re.fullmatch(r"[\w .()-]{1,140}\.(png|jpg|jpeg|glb)",name,re.I) or name.startswith("."):
        raise ValueError("Use a simple PNG, JPG or GLB filename")
    ext = Path(name).suffix.lower()
    if texture and ext == ".glb":
        raise ValueError("Mixer maps must be PNG or JPG")
    folder.mkdir(exist_ok=True)
    path = folder/name
    data = base64.b64decode(item["data"],validate=True)
    if not data or (ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n")) or (
            ext in {".jpeg",".jpg"} and not data.startswith(b"\xff\xd8")):
        raise ValueError("Invalid image data")
    with path.open("xb") as stream:
        stream.write(data)
    return path


class Studio:
    def __init__(self, blender, root, model, libraries):
        self.root = root.resolve()
        self.root.mkdir(exist_ok=True,parents=True)
        self.blender, self.model = blender, model
        self.busy = Lock()
        self.packs = {f"{i+1} / {name}": maps for i,lib in enumerate(libraries)
                      for name,maps in lib["packs"].items()}
        gpu = availability()
        self.info = {"gpu":gpu, "blender":bool(blender), "packs":sorted(self.packs),
                     "ai":bool(model and not gpu["missing"] and gpu["free_gib"]>=10),
                     "text_model":bool(os.environ.get("RED_AI_TEXT_MODEL"))}

    def job(self, key):
        if not re.fullmatch("[a-f0-9]{16}",key):
            raise ValueError("Invalid job")
        path = self.root/key
        if not path.is_dir() or path.resolve().parent != self.root:
            raise ValueError("Unknown job")
        return path

    def status(self, key):
        folder = self.job(key)
        result = {"id":key,"state":"Starting"}
        if (folder/"failed.txt").exists():
            result.update(state="Failed",error=(folder/"failed.txt").read_text(encoding="utf8"))
        elif (folder/"progress.txt").exists():
            result["state"] = (folder/"progress.txt").read_text().strip()
            if result["state"] == "Ready":
                report = json.loads((folder/"report.json").read_text(encoding="utf8"))
                result.update(files=[n for n in PRODUCTS if (folder/n).is_file()],
                              report=report)
        return result

    def history(self):
        entries = sorted(self.root.glob("*/progress.txt"),key=lambda f:f.stat().st_mtime,reverse=True)
        return [p.parent.name for p in entries if re.fullmatch("[a-f0-9]{16}",p.parent.name)
                and p.read_text().strip()=="Ready"][:24]

    def start(self, data):
        if not self.busy.acquire(blocking=False):
            raise ValueError("A job is running. Wait for it to finish.")
        try:
            folder = new_folder(self.root)
            source = upload(folder/"input",data["file"]) if data.get("file") else None
            if data.get("reuse"):
                source = self.job(data["reuse"])/"asset.glb"
            maps = self.packs.get(data.get("pack"),{})
            if data.get("maps"):
                for texture in data["maps"]:
                    upload(folder/"textures",texture,texture=True)
                maps = maps_in(folder/"textures")
                if not maps:
                    raise ValueError("Name textures Color, Roughness, NormalGL, NormalDX, Metallic, Displacement or AO")
            if data.get("ai") and not self.info["ai"]:
                raise ValueError("Model or GPU unavailable")
            options = {key:data[key] for key in ("prompt","ai","animate","scale","turn","bake","render","unwrap","steps") if key in data}
            def run():
                try:
                    build(self.blender,folder,options,source,maps,self.model)
                except Exception as exc:
                    (folder/"failed.txt").write_text(str(exc)[:500],encoding="utf8")
                finally:
                    self.busy.release()
            Thread(target=run,daemon=True).start()
            return folder.name
        except Exception:
            self.busy.release()
            raise


class Handler(BaseHTTPRequestHandler):
    def __init__(self,*args,studio,**kwargs):
        self.studio = studio
        super().__init__(*args,**kwargs)

    def trusted(self):
        host = self.headers.get("Host")
        return host in {f"{h}:{self.server.server_port}" for h in ("127.0.0.1","localhost")} and (
            self.headers.get("Origin") in (None,"http://"+host))

    def headers_for(self, mime, length, code=200):
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(length))
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Cache-Control","no-store")
        self.end_headers()

    def respond(self, value, code=200):
        data = json.dumps(value).encode()
        self.headers_for("application/json",len(data),code)
        self.wfile.write(data)

    def do_POST(self):
        if not self.trusted() or not self.headers.get("Origin") or self.path!="/api/jobs" or self.headers.get("Content-Type")!="application/json":
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length",0))
            if not 0 < length <= LIMIT:
                raise ValueError("Upload exceeds 52 MB. Use the CLI for larger assets.")
            data = json.loads(self.rfile.read(length))
            self.respond({"id":self.studio.start(data)},202)
        except (ValueError,TypeError,KeyError,AttributeError,OSError) as exc:
            self.respond({"error":str(exc)},400)

    def do_GET(self):
        if not self.trusted():
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route == "/api/status":
            return self.respond({**self.studio.info,"history":self.studio.history(),"busy":self.studio.busy.locked()})
        try:
            if route.startswith("/api/job/"):
                return self.respond(self.studio.status(route.split("/")[-1]))
            if route.startswith("/files/"):
                _,_,key,name = route.split("/")
                if name not in PRODUCTS:
                    raise ValueError()
                path = self.studio.job(key)/name
            elif route in {"/","/app.js","/style.css","/viewer.js","/backdrop.js"}:
                path = WEB / (route[1:] or "index.html")
            elif route.startswith("/three/") and route.endswith(".js"):
                path = (THREE/route[7:]).resolve()
                if not path.is_relative_to(THREE.resolve()):
                    raise ValueError()
            else:
                raise ValueError()
            if not path.is_file() or path.is_symlink():
                raise ValueError()
            mime = "text/javascript" if path.suffix==".js" else mimetypes.guess_type(path.name)[0]
            with path.open("rb") as stream:
                self.headers_for(mime or "application/octet-stream",path.stat().st_size)
                shutil.copyfileobj(stream,self.wfile)
        except (OSError,ValueError):
            self.send_error(404)


def serve(blender,root,port,model,libraries):
    if not (THREE/"build/three.module.js").is_file():
        raise ValueError("Run npm ci --omit=dev in the repository to install the local viewer.")
    studio = Studio(blender,root,model,libraries)
    with ThreadingHTTPServer(("127.0.0.1",port),partial(Handler,studio=studio)) as server:
        print(f"RED AI studio at http://127.0.0.1:{server.server_port}",flush=True)
        server.serve_forever()
