"""Tests for Live Blender 5.1 Bridge, Action Schema, Hybrid Planner, and Hard Ops/Boxcutter support."""
import io
import json
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace as Obj
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch
from urllib.error import URLError
import urllib.request

from redai.__main__ import main
from redai.blender_live import LiveBlenderClient, execute_headless_batch
from redai.blender_planner import PlannerContext, plan_deterministic, plan_instructions, run_vision_loop
from redai.blender_schema import (
    BlenderSecurityError,
    BlenderValidationError,
    validate_batch,
    validate_operation,
)
from redai.shape import check_glb
from redai.studio import Handler, Studio


class SchemaTests(unittest.TestCase):
    def test_allowlist_and_workflow_ops(self):
        ops = validate_batch([
            {"action": "create_primitive", "params": {"primitive": "cube", "name": "Chassis", "size": 2.0}},
            {"action": "edit_select", "params": {"target": "Chassis", "select_mode": "FACE", "selection": "top_faces"}},
            {"action": "edit_inset", "params": {"target": "Chassis", "thickness": 0.1}},
            {"action": "edit_extrude", "params": {"target": "Chassis", "distance": 0.4, "axis": "NORMAL"}},
            {"action": "hardops_workflow", "params": {"target": "Chassis", "operation": "sharpen", "width": 0.02, "segments": 3}},
            {"action": "boxcutter_workflow", "params": {"target": "Chassis", "operation": "box_cut", "center": [0, 0, 0.5]}},
        ])
        self.assertEqual(len(ops), 6)
        self.assertEqual(ops[4]["params"]["operation"], "sharpen")
        self.assertEqual(ops[5]["params"]["operation"], "box_cut")

    def test_rejects_code_injection_paths_and_destructive_unconfirmed(self):
        with self.assertRaises(BlenderSecurityError):
            validate_operation({"action": "run_python_exec", "params": {}})
        with self.assertRaises(BlenderSecurityError):
            validate_operation({"action": "create_primitive", "params": {"code": "__import__('os').system('calc')"}})
        with self.assertRaises(BlenderSecurityError):
            validate_operation({"action": "transform_object", "params": {"target": "__import__('subprocess')"}})
        with self.assertRaises(BlenderSecurityError):
            validate_operation({"action": "delete_object", "params": {"target": "Chassis"}}, confirm_destructive=False)
        confirmed = validate_operation({"action": "delete_object", "params": {"target": "Chassis"}}, confirm_destructive=True)
        self.assertTrue(confirmed["destructive"])

        root = Path(__file__).resolve().parent
        with self.assertRaises(BlenderSecurityError):
            validate_operation(
                {"action": "export_asset", "params": {"filepath": "C:/Windows/System32/evil.glb", "format": "glb"}},
                allowed_roots=[root],
            )
        with self.assertRaises(BlenderValidationError):
            validate_operation({"action": "create_primitive", "params": {"primitive": "spaceship"}})

    def test_addon_operator_with_fallback(self):
        ok = validate_operation({
            "action": "invoke_addon_operator",
            "params": {
                "namespace": "hops",
                "operator": "soft_sharpen",
                "target": "Chassis",
                "fallback_action": {"action": "hardops_workflow", "params": {"target": "Chassis", "operation": "sharpen"}},
            },
        })
        self.assertEqual(ok["params"]["operator"], "soft_sharpen")
        self.assertEqual(ok["params"]["fallback_action"]["action"], "hardops_workflow")

    def test_new_assembly_shading_lighting_camera_rig_and_anim_schemas(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_png = root / "ref.png"
            ref_png.write_bytes(b"png")
            out_png = root / "render.png"
            ops = validate_batch([
                {"action": "reference_image", "params": {"filepath": str(ref_png), "view": "FRONT", "opacity": 0.5}},
                {"action": "build_assembly", "params": {"preset": "military_vehicle", "name": "Tank", "proportions": [1.8, 1.0, 0.6]}},
                {"action": "boxcutter_workflow", "params": {"operation": "box_cut", "side": "front", "count": 3, "target": "Tank_Hull"}},
                {"action": "assign_procedural_material", "params": {"preset": "weathered_metal", "target": "Tank_Hull", "wear": 0.4}},
                {"action": "setup_lighting", "params": {"style": "cyberpunk_red_blue"}},
                {"action": "setup_camera", "params": {"view": "hero_3quarter", "lens_mm": 50.0}},
                {"action": "create_armature", "params": {"preset": "turret_rig", "target": "Tank_Turret", "bind_weights": "AUTOMATIC"}},
                {"action": "animate_turntable", "params": {"target": "Tank_Root", "frame_start": 1, "frame_end": 120, "fps": 24}},
                {"action": "render_scene", "params": {"filepath": str(out_png), "engine": "AUTO", "resolution": 768}},
            ], allowed_roots=[root])
            self.assertEqual(len(ops), 9)
            self.assertEqual(ops[2]["params"]["side"], "front")
            self.assertEqual(ops[2]["params"]["count"], 3)
            self.assertNotIn("center", ops[2]["params"])


class PlannerTests(unittest.TestCase):
    def test_compound_hard_surface_and_boxcutter_plan(self):
        plan = plan_deterministic(
            "Create a steel metallic cube named Chassis, hard ops sharpen width 0.02, cut a box with boxcutter on z"
        )
        actions = [op["action"] for op in plan["operations"]]
        self.assertEqual(actions, ["create_primitive", "assign_quick_material", "hardops_workflow", "boxcutter_workflow"])
        self.assertEqual(plan["operations"][0]["params"]["name"], "Chassis")
        self.assertEqual(plan["operations"][2]["params"]["target"], "Chassis")
        self.assertEqual(plan["operations"][3]["params"]["target"], "Chassis")
        self.assertEqual(plan["operations"][3]["params"]["axis"], "Z")

    def test_edit_mode_sequence_and_gold_material(self):
        plan = plan_deterministic("select top faces, inset 0.1, extrude 0.4, bevel 0.02, add gold material")
        self.assertEqual(
            [op["action"] for op in plan["operations"]],
            ["edit_select", "edit_inset", "edit_extrude", "edit_bevel", "assign_quick_material"],
        )
        self.assertGreater(plan["operations"][4]["params"]["base_color"][1], 0.5)

    def test_live_context_and_destructive_guard(self):
        ctx = PlannerContext.from_live_ping(
            {"active_object": "ArmorPlate", "hops_available": True, "boxcutter_available": True, "mode": "OBJECT"},
            {"objects": [{"name": "ArmorPlate"}]},
        )
        plan = plan_deterministic("hard ops mirror on X", context=ctx)
        self.assertEqual(plan["operations"][0]["params"]["target"], "ArmorPlate")
        self.assertEqual(plan["operations"][0]["params"]["operation"], "mirror")

        with self.assertRaises(BlenderSecurityError):
            plan_deterministic("delete ArmorPlate", context=ctx, confirm_destructive=False)
        confirmed = plan_deterministic("delete ArmorPlate", context=ctx, confirm_destructive=True)
        self.assertEqual(confirmed["destructive_actions"], ["delete_object"])

    def test_ollama_success_and_offline_fallback(self):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                payload = [{"action": "hardops_workflow", "params": {"operation": "weighted_normals", "target": "Hull"}}]
                return json.dumps({"message": {"content": json.dumps(payload)}}).encode("utf-8")

        with patch("redai.blender_planner.urllib.request.urlopen", return_value=FakeResp()):
            res = plan_instructions("fix shading on Hull", ollama_model="qwen2.5-coder:7b")
        self.assertEqual(res["planner"], "ollama:qwen2.5-coder:7b")
        self.assertEqual(res["operations"][0]["params"]["operation"], "weighted_normals")

        with patch("redai.blender_planner.urllib.request.urlopen", side_effect=URLError("offline")):
            fb = plan_instructions("Create a cube, hard ops array 4", ollama_model="qwen2.5-coder:7b")
        self.assertEqual(fb["planner"], "deterministic_fallback")
        self.assertEqual(len(fb["operations"]), 2)

    def test_assemblies_boxcutter_vents_lighting_camera_rig_turntable_and_openai_vlm(self):
        import base64
        from tempfile import TemporaryDirectory

        plan = plan_deterministic(
            "Build a military tank, cut 3 vents on front with boxcutter, "
            "apply weathered metal material, setup cyberpunk red blue lighting, "
            "add hero camera, add turret armature rig, animate turntable 120 frames"
        )
        self.assertEqual(
            [o["action"] for o in plan["operations"]],
            [
                "build_assembly",
                "boxcutter_workflow",
                "assign_procedural_material",
                "setup_lighting",
                "setup_camera",
                "create_armature",
                "animate_turntable",
            ],
        )
        self.assertEqual(plan["operations"][1]["params"]["side"], "front")
        self.assertEqual(plan["operations"][1]["params"]["count"], 3)
        self.assertEqual(plan["operations"][3]["params"]["style"], "cyberpunk_red_blue")

        # Reference image analysis + OpenAI-compatible VLM endpoint with base64 image
        import struct, zlib
        def png_bytes(w=160, h=80, rgb=(220, 40, 45)):
            def chunk(t, c):
                return struct.pack(">I", len(c)) + t + c + struct.pack(">I", zlib.crc32(t + c))
            row = b"\x00" + bytes(rgb) * w
            return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")

        with TemporaryDirectory() as tmp:
            ref = Path(tmp) / "concept.png"
            ref.write_bytes(png_bytes())
            ref_plan = plan_instructions("", image_path=ref, allowed_roots=[Path(tmp)])
            self.assertEqual(ref_plan["operations"][0]["action"], "reference_image")
            self.assertEqual(ref_plan["operations"][1]["action"], "build_assembly")
            self.assertGreater(ref_plan["reference_image"]["aspect_ratio"], 1.5)

            seen_req = {}
            class FakeOpenAIResp:
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    return False
                def read(self):
                    payload = [{"action": "build_assembly", "params": {"preset": "sci_fi_crate"}}]
                    return json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]}).encode("utf-8")

            def fake_urlopen(req, timeout=45.0):
                seen_req["url"] = req.full_url
                seen_req["auth"] = req.headers.get("Authorization")
                seen_req["body"] = json.loads(req.data.decode("utf-8"))
                return FakeOpenAIResp()

            with patch("redai.blender_planner.urllib.request.urlopen", side_effect=fake_urlopen):
                vlm_res = plan_instructions(
                    "build from this concept",
                    image_path=ref,
                    ollama_model="gpt-4o-mini",
                    ollama_url="https://api.example.invalid/v1",
                    llm_api_key="test-key-never-logged",
                    allowed_roots=[Path(tmp)],
                )
            self.assertTrue(vlm_res["planner"].startswith("llm:"))
            self.assertEqual(seen_req["auth"], "Bearer test-key-never-logged")
            user_content = seen_req["body"]["messages"][1]["content"]
            self.assertTrue(any(part.get("type") == "image_url" for part in user_content))

    def test_vision_loop_multistep_stop_and_no_vlm(self):
        import struct
        import tempfile
        import zlib

        def _write_test_png(path: Path, rgb=(160, 70, 50), size=12):
            def _chunk(tag: bytes, payload: bytes) -> bytes:
                return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

            row = b"\x00" + (bytes(rgb) * size)
            raw = zlib.compress(row * size)
            ihdr = struct.pack("!IIBBBBB", size, size, 8, 2, 0, 0, 0)
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", raw) + _chunk(b"IEND", b""))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vp_op = validate_operation(
                {"action": "capture_viewport", "params": {"filepath": str(root / "snap.png"), "resolution": 512, "view": "HERO"}},
                allowed_roots=[root],
            )
            self.assertEqual(vp_op["params"]["view"], "HERO")
            with self.assertRaises(BlenderValidationError):
                validate_operation({"action": "capture_viewport", "params": {"filepath": str(root / "snap.png"), "view": "INVALID"}})

            ref_img = root / "ref.png"
            _write_test_png(ref_img, rgb=(220, 40, 40))

            captured_paths = []
            executed_batches = []

            def _capture(tag: str) -> str:
                p = root / f"{tag}.png"
                _write_test_png(p, rgb=(80, 120, 190))
                captured_paths.append(p)
                return str(p)

            def _execute(ops, confirm_destructive=False):
                executed_batches.append((ops, confirm_destructive))
                return {"ok": True, "count": len(ops)}

            clean_env = {k: v for k, v in os.environ.items() if k not in {"RED_AI_LLM_MODEL", "RED_AI_OLLAMA_MODEL"}}
            with patch.dict(os.environ, clean_env, clear=True):
                no_vlm = run_vision_loop(
                    "metallic crate",
                    _capture,
                    _execute,
                    context_fn=lambda: PlannerContext(),
                    image_path=ref_img,
                    max_iterations=3,
                    allowed_roots=[root],
                )
            self.assertEqual(no_vlm["status"], "completed_no_vlm")
            self.assertEqual(no_vlm["planner"], "deterministic_single_pass")
            self.assertEqual(len(no_vlm["iterations"]), 1)
            self.assertGreaterEqual(len(captured_paths), 2)
            self.assertEqual(len(executed_batches), 1)

            vlm_requests = []
            vlm_replies = [
                json.dumps({
                    "done": False,
                    "critique": "Initial hull silhouette needs BoxCutter vents.",
                    "operations": [{"action": "build_assembly", "params": {"kind": "spaceship", "name": "Ship", "detail_level": "high"}}],
                }),
                json.dumps({
                    "done": False,
                    "critique": "Cut panel vents on Ship upper fuselage.",
                    "operations": [{"action": "boxcutter_workflow", "params": {"target": "Ship", "operation": "box_cut", "center": [0, 0, 0.5]}}],
                }),
                json.dumps({
                    "done": True,
                    "critique": "Matches target silhouette and cut lines.",
                    "operations": [],
                }),
            ]

            class _FakeHTTPResp:
                def __init__(self, payload: bytes):
                    self._payload = payload

                def read(self):
                    return self._payload

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            def _fake_urlopen(req, timeout=60):
                body = json.loads(req.data.decode("utf8"))
                vlm_requests.append({"auth": req.headers.get("Authorization"), "body": body})
                reply = vlm_replies[len(vlm_requests) - 1]
                return _FakeHTTPResp(json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf8"))

            executed_batches.clear()
            progress_events = []
            with patch("redai.blender_planner.urllib.request.urlopen", side_effect=_fake_urlopen):
                res = run_vision_loop(
                    "Build sleek scout ship",
                    _capture,
                    _execute,
                    context_fn=lambda: PlannerContext(hops_available=True, boxcutter_available=True),
                    image_path=ref_img,
                    ollama_model="gpt-4o",
                    ollama_url="https://api.example.com/v1",
                    llm_api_key="vision-secret-key",
                    max_iterations=4,
                    allowed_roots=[root],
                    on_progress=progress_events.append,
                )

            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["planner"], "vision:gpt-4o")
            self.assertEqual(len(res["iterations"]), 3)
            self.assertEqual(res["iterations"][0]["operations"][0]["action"], "build_assembly")
            self.assertEqual(res["iterations"][1]["operations"][0]["action"], "boxcutter_workflow")
            self.assertTrue(res["iterations"][2]["done"])
            self.assertEqual(len(executed_batches), 2)
            self.assertGreaterEqual(len(progress_events), 3)
            self.assertEqual(vlm_requests[0]["auth"], "Bearer vision-secret-key")
            img_parts = [p for p in vlm_requests[0]["body"]["messages"][1]["content"] if p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 2)

            stop_ev = threading.Event()
            stop_calls = []

            def _stop_after_first(ops, confirm_destructive=False):
                stop_calls.append(len(ops))
                stop_ev.set()
                return {"ok": True}

            vlm_requests.clear()
            with patch("redai.blender_planner.urllib.request.urlopen", side_effect=_fake_urlopen):
                stopped_res = run_vision_loop(
                    "Build sleek scout ship",
                    _capture,
                    _stop_after_first,
                    context_fn=lambda: PlannerContext(),
                    ollama_model="gpt-4o",
                    ollama_url="https://api.example.com/v1",
                    max_iterations=4,
                    allowed_roots=[root],
                    stop_event=stop_ev,
                )
            self.assertEqual(stopped_res["status"], "stopped")
            self.assertEqual(len(stopped_res["iterations"]), 1)
            self.assertEqual(len(stop_calls), 1)


class LiveBridgeAndStudioTests(unittest.TestCase):
    def test_loopback_bridge_client_and_token_auth(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        expected_token = "secret-test-token"
        stop = threading.Event()

        def serve():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    req = json.loads(conn.recv(65536).decode("utf-8"))
                    if req.get("token") != expected_token:
                        conn.sendall(b'{"ok":false,"error":"Unauthorized bridge token"}\n')
                        continue
                    results = []
                    for op in req["operations"]:
                        if op["action"] == "ping":
                            results.append({"action": "ping", "blender_version": "5.1.1", "hops_available": True, "boxcutter_available": True})
                        else:
                            results.append({"action": op["action"], "status": "ok"})
                    conn.sendall((json.dumps({"ok": True, "results": results, "result": results[-1]}) + "\n").encode("utf-8"))

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            bad = LiveBlenderClient(port=port, auth_token="wrong")
            with self.assertRaisesRegex(RuntimeError, "Unauthorized"):
                bad.ping()

            good = LiveBlenderClient(port=port, auth_token=expected_token)
            ping = good.ping()
            self.assertEqual(ping["blender_version"], "5.1.1")
            self.assertTrue(ping["hops_available"] and ping["boxcutter_available"])
            exec_res = good.send([{"action": "hardops_workflow", "params": {"operation": "sharpen", "target": "Cube"}}])
            self.assertTrue(exec_res["ok"])
        finally:
            stop.set()
            srv.close()

    def test_cli_do_plan_without_execute(self):
        with redirect_stdout(io.StringIO()) as out:
            code = main(["do", "Create a cube named Frame, hard ops bevel finish"])
        self.assertEqual(code, 0)
        parsed = json.loads(out.getvalue())
        self.assertEqual([o["action"] for o in parsed["plan"]["operations"]], ["create_primitive", "hardops_workflow"])

    def test_blender_live_handlers_with_mock_bpy(self):
        from redai.blender_live import _exec_operation_in_blender

        class ModList(list):
            def new(self, name, type):
                m = Obj(name=name, type=type, width=0.02, segments=3, limit_method="ANGLE", angle_limit=0.5, harden_normals=False, bl_rna=Obj(properties={}))
                self.append(m)
                return m

            def get(self, name):
                return next((m for m in self if m.name == name), None)

        poly = Obj(use_smooth=False, material_index=0)
        mesh_data = Obj(name="CubeMesh", vertices=[0, 1, 2], edges=[0, 1], loops=[0, 1, 2], polygons=[poly], uv_layers=[], material_slots=[])
        cube = Obj(
            name="Chassis", type="MESH", mode="OBJECT", scale=(1, 1, 1), location=(0, 0, 0),
            rotation_euler=(0, 0, 0), data=mesh_data, modifiers=ModList(), material_slots=[],
            select_set=lambda v: None, users_collection=[],
        )
        scene = Obj(name="Scene", camera=None, objects=[cube])

        class FakeVector(tuple):
            def __new__(cls, seq):
                return super().__new__(cls, seq)

        fake_ops = Obj(
            ed=Obj(undo_push=lambda **kw: {"FINISHED"}),
            object=Obj(mode_set=lambda **kw: {"FINISHED"}),
            hops=Obj(soft_sharpen=lambda *a, **kw: {"FINISHED"}),
        )
        fake_ops.hops.soft_sharpen.get_rna_type = lambda: Obj(properties=[])
        fake_bpy = Obj(
            app=Obj(version_string="5.1.1", version=(5, 1, 1), background=True),
            data=Obj(objects={"Chassis": cube, "get": cube}),
            context=Obj(
                mode="OBJECT", active_object=cube, selected_objects=[cube], scene=scene,
                view_layer=Obj(objects=Obj(active=cube), update=lambda: None),
                window_manager=None,
            ),
            ops=fake_ops,
        )
        fake_bpy.data.objects = type("ObjDict", (dict,), {"get": lambda self, k, d=None: cube if k == "Chassis" else None})({"Chassis": cube})
        fake_addon_utils = Obj(modules=lambda: [
            Obj(__name__="bl_ext.user_default.hardops", bl_info={"name": "Hard Ops 26'", "blender": (4, 2, 0)}),
            Obj(__name__="bl_ext.user_default.BoxCutter", bl_info={"name": "BoxCutter 26'", "blender": (4, 2, 0)}),
        ])
        with patch.dict("sys.modules", {"bmesh": Obj(), "mathutils": Obj(Vector=FakeVector), "addon_utils": fake_addon_utils}):
            fake_bpy.context.preferences = Obj(addons={"bl_ext.user_default.hardops": object(), "bl_ext.user_default.BoxCutter": object()})
            ping_res = _exec_operation_in_blender(fake_bpy, {"action": "ping", "params": {}})
            self.assertEqual(ping_res["blender_version"], "5.1.1")
            self.assertTrue(ping_res["hops_available"])
            self.assertTrue(ping_res["boxcutter_available"])
            scene_res = _exec_operation_in_blender(fake_bpy, {"action": "inspect_live_scene", "params": {"audit": False}})
            self.assertEqual(scene_res["scene"]["mesh_totals"]["faces"], 1)
            hops_res = _exec_operation_in_blender(
                fake_bpy,
                {"action": "hardops_workflow", "params": {"operation": "sharpen", "target": "Chassis", "width": 0.02, "segments": 3, "thickness": 0.04, "count": 3, "offset": [2.0, 0.0, 0.0], "axis": "X", "prefer_addon": True}},
            )
            self.assertEqual(hops_res["addon_used"], "hops.soft_sharpen")

    def test_studio_live_http_endpoints(self):
        from functools import partial
        from http.server import ThreadingHTTPServer
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            app = Studio(None, Path(tmp), None, [])
            with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, studio=app)) as httpd:
                port = httpd.server_port
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/live/status") as r:
                        st = json.loads(r.read().decode("utf-8"))
                    self.assertFalse(st["connected"])
                    self.assertIn("blender_configured", st)

                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/live/plan",
                        data=json.dumps({"prompt": "Create a cube, boxcutter box cut"}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req) as r:
                        planned = json.loads(r.read().decode("utf-8"))
                    self.assertEqual([o["action"] for o in planned["operations"]], ["create_primitive", "boxcutter_workflow"])

                    # Test reference image upload in /api/live/plan
                    import base64, struct, zlib
                    def _tiny_png():
                        def chunk(t, c):
                            return struct.pack(">I", len(c)) + t + c + struct.pack(">I", zlib.crc32(t + c))
                        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 2, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\x00\xc8\x28\x28\xc8\x28\x28\xc8\x28\x28\xc8\x28\x28" * 2)) + chunk(b"IEND", b"")

                    ref_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/live/plan",
                        data=json.dumps({
                            "prompt": "build a futuristic reactor core",
                            "ref_image": {"name": "ref.png", "data": base64.b64encode(_tiny_png()).decode("ascii")},
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(ref_req) as r:
                        ref_planned = json.loads(r.read().decode("utf-8"))
                    self.assertEqual([o["action"] for o in ref_planned["operations"]], ["reference_image", "build_assembly"])

                    # Verify ensure_modifier_order & compute_cutter_transform in blender_builders
                    from redai.blender_builders import compute_cutter_transform, ensure_modifier_order
                    class ModOrderList(list):
                        def move(self, src, dst):
                            item = self.pop(src)
                            self.insert(dst, item)
                    fake_obj = Obj(
                        modifiers=ModOrderList([
                            Obj(name="Bevel", type="BEVEL"),
                            Obj(name="WeightedNormal", type="WEIGHTED_NORMAL"),
                            Obj(name="Cut1", type="BOOLEAN"),
                            Obj(name="Mirror", type="MIRROR"),
                        ])
                    )
                    ordered = ensure_modifier_order(None, fake_obj)
                    self.assertEqual(ordered, ["Mirror", "Cut1", "Bevel", "WeightedNormal"])

                    class FakeVec(tuple):
                        def __add__(self, o): return FakeVec(a + b for a, b in zip(self, o))
                        def __sub__(self, o): return FakeVec(a - b for a, b in zip(self, o))
                        def __mul__(self, s): return FakeVec(a * s for a in self)
                        @property
                        def x(self): return self[0]
                        @property
                        def y(self): return self[1]
                        @property
                        def z(self): return self[2]
                    class FakeMat:
                        def __matmul__(self, v): return v
                    fake_target = Obj(
                        matrix_world=FakeMat(),
                        bound_box=[(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 2), (1, -1, 2), (1, 1, 2), (-1, 1, 2)],
                    )
                    with patch.dict("sys.modules", {"mathutils": Obj(Vector=FakeVec)}):
                        fake_bpy_ctx = Obj(context=Obj(view_layer=Obj(update=lambda: None)))
                        geom = compute_cutter_transform(fake_bpy_ctx, fake_target, {"side": "front"})
                    self.assertEqual(geom["axis"], "Y")
                    self.assertEqual(geom["center"], [0.0, -1.0, 1.0])

                    # Test POST /api/live/import validates GLB and sends import_asset to Live Bridge
                    import struct as _st
                    glb_doc = json.dumps({"asset": {"version": "2.0"}, "meshes": [{"primitives": []}]}).encode("utf-8")
                    glb_doc += b" " * ((4 - len(glb_doc) % 4) % 4)
                    valid_glb = b"glTF" + _st.pack("<III", 2, 20 + len(glb_doc), len(glb_doc)) + b"JSON" + glb_doc

                    import zlib as _zl

                    def _write_snap_png(p: Path, rgb=(90, 140, 210), size=8):
                        def _chk(tag, pay):
                            return _st.pack("!I", len(pay)) + tag + pay + _st.pack("!I", _zl.crc32(tag + pay) & 0xFFFFFFFF)
                        row = b"\x00" + (bytes(rgb) * size)
                        raw = _zl.compress(row * size)
                        ihdr = _st.pack("!IIBBBBB", size, size, 8, 2, 0, 0, 0)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(b"\x89PNG\r\n\x1a\n" + _chk(b"IHDR", ihdr) + _chk(b"IDAT", raw) + _chk(b"IEND", b""))

                    def _fake_send(ops, confirm_destructive=False):
                        for o in ops:
                            if o.get("action") == "capture_viewport" and o.get("params", {}).get("filepath"):
                                _write_snap_png(Path(o["params"]["filepath"]))
                        return {
                            "ok": True,
                            "result": {"action": ops[-1]["action"], "active_object": "KaggleMesh", "ops_count": len(ops)},
                        }

                    fake_client = Obj(
                        is_connected=lambda: True,
                        ping=lambda: {"blender_version": "5.1.1", "hops_available": True, "boxcutter_available": True},
                        inspect_scene=lambda audit=False: {"objects": [{"name": "KaggleMesh"}]},
                        send=_fake_send,
                    )
                    app.live_client = fake_client
                    imp_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/live/import",
                        data=json.dumps({
                            "file": {"name": "kaggle_hero.glb", "data": base64.b64encode(valid_glb).decode("ascii")},
                            "clear_first": True,
                            "confirm_destructive": True,
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(imp_req) as r:
                        imp_res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(imp_res["mode"], "live")
                    self.assertEqual(imp_res["import"]["active_object"], "KaggleMesh")
                    self.assertEqual(imp_res["import"]["ops_count"], 2)

                    # Reject corrupted GLB payload before sending to Blender
                    bad_glb_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/live/import",
                        data=json.dumps({"file": {"name": "bad.glb", "data": base64.b64encode(b"not-a-glb").decode("ascii")}}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as imp_err:
                        urllib.request.urlopen(bad_glb_req)
                    self.assertEqual(imp_err.exception.code, 400)

                    # Vision Loop snapshot & async Observe->Critique->Act HTTP endpoints
                    cap_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/live/capture",
                        data=json.dumps({"view": "HERO", "resolution": 384}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(cap_req) as cap_resp:
                        self.assertEqual(cap_resp.status, 200)
                        cap_data = json.loads(cap_resp.read().decode("utf-8"))
                    self.assertTrue(cap_data["url"].startswith("/live-vision/"))
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{cap_data['url']}") as png_resp:
                        self.assertEqual(png_resp.status, 200)
                        self.assertEqual(png_resp.read(8), b"\x89PNG\r\n\x1a\n")

                    clean_env = {k: v for k, v in os.environ.items() if k not in {"RED_AI_LLM_MODEL", "RED_AI_OLLAMA_MODEL"}}
                    with patch.dict(os.environ, clean_env, clear=True):
                        vstart_req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/live/vision/start",
                            data=json.dumps({"prompt": "sci-fi crate", "max_iterations": 2, "view": "HERO"}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                            method="POST",
                        )
                        with urllib.request.urlopen(vstart_req) as vstart_resp:
                            self.assertEqual(vstart_resp.status, 202)
                            vstate = json.loads(vstart_resp.read().decode("utf-8"))
                        vid = vstate["id"]
                        deadline = time.time() + 5.0
                        while vstate.get("status") in {"starting", "running"} and time.time() < deadline:
                            time.sleep(0.05)
                            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/live/vision/{vid}") as poll_resp:
                                self.assertEqual(poll_resp.status, 200)
                                vstate = json.loads(poll_resp.read().decode("utf-8"))
                        self.assertEqual(vstate["status"], "completed_no_vlm")
                        self.assertTrue(vstate.get("latest_viewport_url", "").startswith("/live-vision/"))
                        vstop_req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/live/vision/stop",
                            data=json.dumps({"id": vid}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                            method="POST",
                        )
                        with urllib.request.urlopen(vstop_req) as vstop_resp:
                            self.assertEqual(vstop_resp.status, 200)
                            self.assertIn("stopped", json.loads(vstop_resp.read().decode("utf-8")))

                    # Cross-origin POST without Origin header must stay forbidden (403)
                    bad_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/live/plan",
                        data=b'{"prompt":"cube"}',
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req)
                    self.assertEqual(ctx.exception.code, 403)
                finally:
                    httpd.shutdown()

    @unittest.skipUnless(os.environ.get("RED_AI_BLENDER"), "Requires Blender")
    def test_real_blender_modeling_hops_boxcutter_export(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            glb_out = root / "crate.glb"
            res = execute_headless_batch(
                Path(os.environ["RED_AI_BLENDER"]),
                [
                    {"action": "clear_scene", "params": {}},
                    {"action": "create_primitive", "params": {"primitive": "cube", "name": "Panel", "size": 2.0}},
                    {"action": "edit_select", "params": {"target": "Panel", "select_mode": "FACE", "selection": "top_faces"}},
                    {"action": "edit_inset", "params": {"target": "Panel", "thickness": 0.15}},
                    {"action": "edit_extrude", "params": {"target": "Panel", "distance": 0.25}},
                    {"action": "hardops_workflow", "params": {"target": "Panel", "operation": "sharpen", "width": 0.02, "segments": 2}},
                    {"action": "boxcutter_workflow", "params": {"target": "Panel", "operation": "box_cut", "center": [0, 0, 0.9], "size": [0.6, 0.6, 0.8]}},
                    {"action": "unwrap_uvs", "params": {"target": "Panel", "method": "smart_project"}},
                    {"action": "export_asset", "params": {"filepath": str(glb_out), "format": "glb"}},
                ],
                confirm_destructive=True,
                allowed_roots=[root],
                use_user_addons=False,
            )
            self.assertTrue(res["ok"])
            self.assertGreater(check_glb(glb_out), 0)
