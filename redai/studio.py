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
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit
import uuid

from .blender_live import LiveBlenderClient, execute_headless_batch, launch_live_blender
from .blender_planner import PlannerContext, plan_instructions, run_vision_loop
from .engine import build, new_folder, PRODUCTS
from .resources import maps_in
from .shape import availability, check_glb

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
        self.vision_lock = Lock()
        self.vision_jobs = {}
        self.active_vision_id = None
        self.vision_dir = (self.root / "_live_vision").resolve()
        self.vision_dir.mkdir(exist_ok=True)
        self.live_port = int(os.environ.get("RED_AI_BLENDER_PORT", "9876"))
        self.live_client = LiveBlenderClient(port=self.live_port, allowed_roots=[self.root])
        self.packs = {f"{i+1} / {name}": maps for i,lib in enumerate(libraries)
                      for name,maps in lib["packs"].items()}
        gpu = availability()
        self.info = {"gpu":gpu, "blender":bool(blender), "packs":sorted(self.packs),
                     "ai":bool(model and not gpu["missing"] and gpu["free_gib"]>=10),
                     "text_model":bool(os.environ.get("RED_AI_TEXT_MODEL"))}

    def live_status(self):
        connected = self.live_client.is_connected()
        data = {
            "connected": connected,
            "port": self.live_port,
            "blender_configured": bool(self.blender),
            "ping": None,
            "scene": None,
        }
        if connected:
            try:
                data["ping"] = self.live_client.ping()
                data["scene"] = self.live_client.inspect_scene(audit=False)
            except Exception as exc:
                data["error"] = str(exc)
        return data

    def live_context(self):
        ctx = PlannerContext(output_dir=self.root)
        if self.live_client.is_connected():
            try:
                ctx = PlannerContext.from_live_ping(self.live_client.ping(), self.live_client.inspect_scene(audit=False))
                ctx.output_dir = self.root
            except Exception:
                pass
        return ctx

    def _save_live_reference(self, data):
        ref = data.get("ref_image")
        if not ref:
            return None
        refs_dir = self.root / "_live_refs"
        refs_dir.mkdir(exist_ok=True)
        # Ensure unique filename so repeated uploads never fail with FileExistsError
        item = {"name": f"{int(time.time()*1000)}_{Path(ref['name']).name}", "data": ref["data"]}
        return upload(refs_dir, item, texture=True)

    def live_plan(self, data):
        prompt = str(data.get("prompt", "")).strip()
        ref_path = self._save_live_reference(data)
        if not prompt and not ref_path:
            raise ValueError("Enter a Blender instruction or upload a reference image.")
        model = str(data.get("ollama_model", "")).strip() or None
        url = str(data.get("llm_url", "")).strip() or None
        api_key = str(data.get("llm_api_key", "")).strip() or None
        confirm = bool(data.get("confirm_destructive", False))
        place_plane = bool(data.get("place_reference_plane", True))
        return plan_instructions(
            prompt, self.live_context(),
            image_path=ref_path, place_reference_plane=place_plane,
            ollama_model=model, ollama_url=url, llm_api_key=api_key,
            allowed_roots=[self.root], confirm_destructive=confirm,
        )

    def live_execute(self, data):
        confirm = bool(data.get("confirm_destructive", False))
        ops = data.get("operations")
        plan_res = None
        if not ops:
            plan_res = self.live_plan(data)
            ops = plan_res["operations"]
        if self.live_client.is_connected():
            exec_res = self.live_client.send(ops, confirm_destructive=confirm)
            mode = "live"
        elif data.get("fallback_headless") and self.blender:
            exec_res = execute_headless_batch(
                Path(self.blender), ops, confirm_destructive=confirm, allowed_roots=[self.root]
            )
            mode = "headless_fallback"
        else:
            raise RuntimeError("Live Blender Bridge is offline. Click Launch Blender or start redai live.")
        return {"mode": mode, "plan": plan_res, "execution": exec_res, "live": self.live_status()}

    def live_launch(self):
        if self.live_client.is_connected():
            return {"status": "already_running", **self.live_status()}
        if not self.blender:
            raise ValueError("Blender executable not configured. Pass --blender or set RED_AI_BLENDER.")
        proc = launch_live_blender(Path(self.blender), port=self.live_port, background=False)
        return {"status": "launched", "pid": proc.pid, "port": self.live_port}

    def live_preview_glb(self):
        if not self.live_client.is_connected():
            raise RuntimeError("Connect to Live Blender first.")
        preview_path = self.root / "_live_preview.glb"
        self.live_client.send([{"action": "export_asset", "params": {"filepath": str(preview_path), "format": "glb", "selected_only": False}}])
        scene = self.live_client.inspect_scene(audit=False)
        return {"url": "/live-preview.glb?t=" + str(int(os.stat(preview_path).st_mtime_ns)), "scene": scene}

    def live_render_png(self, data):
        if not self.live_client.is_connected():
            raise RuntimeError("Connect to Live Blender first.")
        render_path = self.root / "_live_render.png"
        res = self.live_client.send([{
            "action": "render_scene",
            "params": {
                "filepath": str(render_path),
                "engine": str(data.get("engine", "AUTO")),
                "resolution": int(data.get("resolution", 768)),
                "samples": int(data.get("samples", 16)),
            },
        }])
        return {"url": "/live-render.png?t=" + str(int(os.stat(render_path).st_mtime_ns)), "render": res["result"]}

    def live_import_asset(self, data):
        if not self.live_client.is_connected():
            raise RuntimeError("Launch Live Blender 5.1 first, wait for it to open, then click Import.")
        job_id = str(data.get("job_id") or "").strip()
        if job_id:
            asset_path = (self.job(job_id) / "asset.glb").resolve()
            if not asset_path.is_file():
                raise ValueError("Selected Studio job has no asset.glb to import.")
        else:
            item = data.get("file")
            if not item or not isinstance(item, dict):
                raise ValueError("Choose a .glb, .obj, or .fbx file first.")
            raw_name = Path(str(item.get("name", ""))).name
            if not re.fullmatch(r"[\w .()-]{1,140}\.(glb|gltf|obj|fbx)", raw_name, re.I) or raw_name.startswith("."):
                raise ValueError("Use a simple .glb, .gltf, .obj, or .fbx filename")
            imports_dir = (self.root / "_live_imports").resolve()
            imports_dir.mkdir(exist_ok=True)
            asset_path = (imports_dir / f"{int(time.time()*1000)}_{raw_name}").resolve()
            if asset_path.parent != imports_dir:
                raise ValueError("Invalid import filename")
            payload = base64.b64decode(item["data"], validate=True)
            if not payload:
                raise ValueError("Uploaded file is empty")
            with asset_path.open("xb") as stream:
                stream.write(payload)
            if asset_path.suffix.lower() == ".glb":
                try:
                    check_glb(asset_path)
                except Exception:
                    asset_path.unlink(missing_ok=True)
                    raise

        clear_first = bool(data.get("clear_first", False))
        confirm = bool(data.get("confirm_destructive", False))
        ops = []
        if clear_first:
            ops.append({"action": "clear_scene", "params": {}})
        ops.append({"action": "import_asset", "params": {"filepath": str(asset_path)}})
        res = self.live_client.send(ops, confirm_destructive=confirm)
        return {"mode": "live", "import": res["result"], "live": self.live_status()}

    def live_capture(self, data):
        if not self.live_client.is_connected():
            raise RuntimeError("Launch Live Blender 5.1 first to capture its viewport.")
        self.vision_dir.mkdir(exist_ok=True)
        fname = f"snap_{int(time.time() * 1000)}.png"
        out_path = (self.vision_dir / fname).resolve()
        view = str(data.get("view", "HERO")).upper()
        resolution = max(256, min(1024, int(data.get("resolution", 512))))
        res = self.live_client.send([{
            "action": "capture_viewport",
            "params": {"filepath": str(out_path), "resolution": resolution, "view": view},
        }])
        return {"url": f"/live-vision/{fname}?t={int(time.time() * 1000)}", "capture": res["result"]}

    def _serialize_vision_state(self, state):
        out = {
            "id": state["id"],
            "status": state["status"],
            "step": state["step"],
            "max_iterations": state["max_iterations"],
            "planner": state["planner"],
            "fallback_reason": state.get("fallback_reason"),
            "error": state.get("error"),
            "latest_viewport_url": None,
            "iterations": [],
        }
        if state.get("latest_viewport"):
            out["latest_viewport_url"] = "/live-vision/" + Path(state["latest_viewport"]).name
        for it in state.get("iterations", []):
            vp_name = Path(it["viewport"]).name if it.get("viewport") else None
            out["iterations"].append({
                "step": it["step"],
                "critique": it.get("critique", ""),
                "done": bool(it.get("done", False)),
                "operations": it.get("operations", []),
                "viewport_url": f"/live-vision/{vp_name}" if vp_name else None,
            })
        return out

    def live_vision_start(self, data):
        prompt = str(data.get("prompt", "")).strip()
        ref_path = self._save_live_reference(data)
        if not prompt and not ref_path:
            raise ValueError("Enter an instruction or upload a reference image first.")
        if not self.live_client.is_connected() and not (data.get("fallback_headless") and self.blender):
            raise RuntimeError("Launch Live Blender 5.1 first before starting the Vision Loop.")

        loop_id = uuid.uuid4().hex[:16]
        max_steps = max(1, min(8, int(data.get("max_iterations", 3))))
        view = str(data.get("view", "HERO")).upper()
        resolution = max(256, min(1024, int(data.get("resolution", 512))))
        model = str(data.get("ollama_model", "")).strip() or None
        url = str(data.get("llm_url", "")).strip() or None
        api_key = str(data.get("llm_api_key", "")).strip() or None
        confirm = bool(data.get("confirm_destructive", False))
        place_plane = bool(data.get("place_reference_plane", True))
        stop_event = Event()

        with self.vision_lock:
            if self.active_vision_id and self.vision_jobs.get(self.active_vision_id, {}).get("state", {}).get("status") == "running":
                raise ValueError("A Vision Loop is already running. Click Stop first.")
            state = {
                "id": loop_id,
                "status": "running",
                "step": 0,
                "max_iterations": max_steps,
                "planner": f"vision:{model}" if model else "deterministic_single_pass",
                "latest_viewport": None,
                "iterations": [],
                "fallback_reason": None,
                "error": None,
            }
            self.vision_jobs[loop_id] = {"state": state, "stop_event": stop_event}
            self.active_vision_id = loop_id
            if len(self.vision_jobs) > 20:
                oldest = next(iter(self.vision_jobs))
                if oldest != loop_id:
                    self.vision_jobs.pop(oldest, None)

        def capture_fn(tag):
            self.vision_dir.mkdir(exist_ok=True)
            out_path = (self.vision_dir / f"{loop_id}_{tag}.png").resolve()
            op = [{"action": "capture_viewport", "params": {"filepath": str(out_path), "resolution": resolution, "view": view}}]
            if self.live_client.is_connected():
                self.live_client.send(op)
            else:
                execute_headless_batch(Path(self.blender), op, allowed_roots=[self.root])
            return out_path

        def execute_fn(ops, conf):
            if self.live_client.is_connected():
                return self.live_client.send(ops, confirm_destructive=conf)
            return execute_headless_batch(Path(self.blender), ops, confirm_destructive=conf, allowed_roots=[self.root])

        def on_progress(progress):
            with self.vision_lock:
                cur = self.vision_jobs[loop_id]["state"]
                cur.update(
                    status=progress["status"],
                    step=progress["step"],
                    planner=progress["planner"],
                    latest_viewport=progress["latest_viewport"],
                    iterations=progress["iterations"],
                    fallback_reason=progress.get("fallback_reason"),
                )

        def worker():
            try:
                res = run_vision_loop(
                    prompt,
                    capture_fn,
                    execute_fn,
                    context_fn=self.live_context,
                    image_path=ref_path,
                    place_reference_plane=place_plane,
                    ollama_model=model,
                    ollama_url=url,
                    llm_api_key=api_key,
                    max_iterations=max_steps,
                    allowed_roots=[self.root],
                    confirm_destructive=confirm,
                    stop_event=stop_event,
                    on_progress=on_progress,
                )
                with self.vision_lock:
                    cur = self.vision_jobs[loop_id]["state"]
                    cur.update(
                        status=res["status"],
                        planner=res["planner"],
                        latest_viewport=res["latest_viewport"],
                        iterations=res["iterations"],
                        fallback_reason=res.get("fallback_reason"),
                    )
            except Exception as exc:
                with self.vision_lock:
                    cur = self.vision_jobs[loop_id]["state"]
                    cur["status"] = "failed"
                    cur["error"] = str(exc)

        Thread(target=worker, daemon=True).start()
        return self._serialize_vision_state(state)

    def live_vision_status(self, loop_id):
        if not re.fullmatch(r"[a-f0-9]{16}", loop_id):
            raise ValueError("Invalid vision loop id")
        with self.vision_lock:
            entry = self.vision_jobs.get(loop_id)
            if not entry:
                raise ValueError("Unknown vision loop")
            return self._serialize_vision_state(entry["state"])

    def live_vision_stop(self, data):
        target_id = str(data.get("id") or self.active_vision_id or "").strip()
        with self.vision_lock:
            entry = self.vision_jobs.get(target_id)
            if not entry:
                return {"stopped": False}
            entry["stop_event"].set()
            if entry["state"]["status"] == "running":
                entry["state"]["status"] = "stopping"
            return {"stopped": True, "id": target_id}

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
        route = urlsplit(self.path).path
        allowed_posts = {
            "/api/jobs", "/api/live/launch", "/api/live/plan", "/api/live/execute",
            "/api/live/preview", "/api/live/render", "/api/live/import",
            "/api/live/capture", "/api/live/vision/start", "/api/live/vision/stop",
        }
        if not self.trusted() or not self.headers.get("Origin") or route not in allowed_posts or self.headers.get("Content-Type")!="application/json":
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length",0))
            if not 0 < length <= LIMIT:
                raise ValueError("Upload exceeds 52 MB. Use the CLI for larger assets.")
            data = json.loads(self.rfile.read(length))
            if route == "/api/jobs":
                return self.respond({"id":self.studio.start(data)},202)
            if route == "/api/live/launch":
                return self.respond(self.studio.live_launch(), 200)
            if route == "/api/live/plan":
                return self.respond(self.studio.live_plan(data), 200)
            if route == "/api/live/execute":
                return self.respond(self.studio.live_execute(data), 200)
            if route == "/api/live/preview":
                return self.respond(self.studio.live_preview_glb(), 200)
            if route == "/api/live/render":
                return self.respond(self.studio.live_render_png(data), 200)
            if route == "/api/live/import":
                return self.respond(self.studio.live_import_asset(data), 200)
            if route == "/api/live/capture":
                return self.respond(self.studio.live_capture(data), 200)
            if route == "/api/live/vision/start":
                return self.respond(self.studio.live_vision_start(data), 202)
            if route == "/api/live/vision/stop":
                return self.respond(self.studio.live_vision_stop(data), 200)
        except (ValueError,TypeError,KeyError,AttributeError,OSError,RuntimeError) as exc:
            self.respond({"error":str(exc)},400)

    def do_GET(self):
        if not self.trusted():
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route == "/api/status":
            return self.respond({**self.studio.info,"history":self.studio.history(),"busy":self.studio.busy.locked()})
        if route == "/api/live/status":
            return self.respond(self.studio.live_status())
        if route.startswith("/api/live/vision/"):
            try:
                return self.respond(self.studio.live_vision_status(route.split("/")[-1]))
            except ValueError as exc:
                return self.respond({"error": str(exc)}, 404)
        try:
            if route == "/live-preview.glb":
                path = self.studio.root / "_live_preview.glb"
            elif route == "/live-render.png":
                path = self.studio.root / "_live_render.png"
            elif route.startswith("/live-vision/"):
                fname = route.split("/")[-1]
                if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(png|jpg|jpeg)", fname):
                    raise ValueError()
                path = (self.studio.vision_dir / fname).resolve()
                if not path.is_relative_to(self.studio.vision_dir):
                    raise ValueError()
            elif route.startswith("/api/job/"):
                return self.respond(self.studio.status(route.split("/")[-1]))
            elif route.startswith("/files/"):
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
