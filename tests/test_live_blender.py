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
from redai.blender_planner import PlannerContext, plan_deterministic, plan_instructions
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
