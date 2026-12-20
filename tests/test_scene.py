import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from redai.__main__ import main
from redai import scene_probe
from redai.scene_probe import scene_report


def make_object(name, kind="MESH", **kwargs):
    return Obj(name=name, type=kind, scale=(1, 1, 1), modifiers=[], **kwargs)


def make_scene(*objects):
    return Obj(name="Test", camera=None, objects=objects)


class SceneTests(unittest.TestCase):
    def test_probe_rejects_startup_scene_then_accepts_loaded_project(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "scene.blend"
            source.touch()
            output = Path(temp) / "report.json"
            bpy = Obj(data=Obj(filepath=""), context=Obj(scene=make_scene()),
                      app=Obj(version_string="5.1"))
            argv = ["blender", "--", str(source), str(output)]
            with patch.dict(sys.modules, bpy=bpy), patch.object(sys, "argv", argv):
                with self.assertRaises(RuntimeError):
                    runpy.run_path(scene_probe.__file__, run_name="__main__")
                self.assertFalse(output.exists())
                bpy.data.filepath = str(source)
                runpy.run_path(scene_probe.__file__, run_name="__main__")
                self.assertEqual(json.loads(output.read_text())["name"], "Test")

    def test_linked_mesh_with_per_object_materials(self):
        data = Obj(name="Quad", vertices=range(4), edges=range(4), loops=range(4),
                   polygons=[Obj(material_index=0)], uv_layers=[Obj(name="UVMap")])
        chair = make_object("Chair", data=data, material_slots=[Obj(material=Obj(name="Oak"))])
        chair.modifiers.append(Obj(name="Smooth", type="SUBSURF"))
        desk = make_object("Desk", data=data, material_slots=[Obj(material=None)])
        desk.scale = (-1, 1, 1)
        camera = make_object("View", "CAMERA")
        scene = make_scene(desk, chair, camera, make_object("Sun", "LIGHT"))
        scene.camera = camera
        report = scene_report(scene)
        self.assertEqual(report["camera"], "View")
        self.assertEqual(report["object_counts"], {"MESH": 2, "LIGHT": 1, "CAMERA": 1})
        self.assertEqual(report["mesh_totals"]["triangles"], 4)
        self.assertEqual(report["issue_counts"], {"unassigned_material": 1, "non_unit_scale": 1})
        first = report["objects"][0]
        self.assertEqual(first["mesh"]["material_slots"], ["Oak"])
        self.assertEqual(first["modifiers"][0]["type"], "SUBSURF")
        json.dumps(report)

    def test_missing_uv_and_material(self):
        data = Obj(name="Face", vertices=range(5), edges=range(5), loops=range(5),
                   polygons=[Obj(material_index=0)], uv_layers=[])
        obj = make_object("Panel", data=data, material_slots=[])
        mesh = scene_report(make_scene(obj))["objects"][0]["mesh"]
        self.assertEqual(mesh["issues"], ["missing_uv", "unassigned_material"])
        self.assertEqual(mesh["unassigned_faces"], 1)
        self.assertEqual(mesh["triangles"], 3)

    def test_empty_mesh_and_scene(self):
        data = Obj(name="Empty", vertices=[], edges=[], loops=[], polygons=[], uv_layers=[])
        obj = make_object("Empty", data=data, material_slots=[])
        self.assertEqual(scene_report(make_scene(obj))["issue_counts"], {"no_faces": 1})
        self.assertEqual(scene_report(make_scene())["mesh_totals"]["faces"], 0)

    @patch("redai.__main__.inspect_blender")
    def test_wrong_extension(self, inspect):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["scene", __file__, "--blender", __file__]), 1)
        inspect.assert_not_called()

    def test_cli_passes_project_and_reads_json(self):
        with TemporaryDirectory() as temp:
            source = Path(temp).resolve() / "Test project.blend"
            source.write_bytes(b"fixture")

            def simulate(command, **kwargs):
                self.assertIn("--factory-startup", command)
                self.assertLess(command.index("--disable-autoexec"), command.index(str(source)))
                self.assertLess(command.index(str(source)), command.index("--python"))
                self.assertEqual(command[-3:-1], ["--", str(source)])
                self.assertTrue(command[command.index("--python") + 1].endswith("scene_probe.py"))
                Path(command[-1]).write_text('{"name":"Desk"}')
                return Obj(returncode=0)

            with patch("redai.__main__.subprocess.run", side_effect=simulate), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["scene", str(source), "--blender", __file__]), 0)
            self.assertEqual(json.loads(out.getvalue())["scene"]["name"], "Desk")
            self.assertEqual(source.read_bytes(), b"fixture")
