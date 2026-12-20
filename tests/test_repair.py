import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from redai.__main__ import main
from redai.scene_probe import repair_scene


class RepairTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "source.blend"
        self.source.write_bytes(b"original")
        self.output = self.source.with_name("copy.blend")

    def run_copy(self, output):
        with redirect_stdout(io.StringIO()) as out:
            code = main(["repair", str(self.source), "--output", str(output), "--blender", __file__])
        return code, json.loads(out.getvalue())

    @patch("redai.__main__.inspect_blender")
    def test_refuse_overwrites_and_other_folders(self, inspect):
        self.output.write_bytes(b"existing")
        for target in (self.source, self.output, self.output.parent.parent / "another.blend",
                       self.source.with_suffix(".txt")):
            self.assertEqual(self.run_copy(target)[0], 1)
        self.assertEqual(self.output.read_bytes(), b"existing")
        inspect.assert_not_called()

    def test_failed_save_leaves_no_output(self):
        with patch("redai.__main__.inspect_blender", return_value={"changed": 1}):
            self.assertEqual(self.run_copy(self.output)[0], 1)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), b"original")

    def test_concurrent_file_is_preserved(self):
        def simulate(*args, repair_flags):
            Path(repair_flags[-1]).write_bytes(b"staged")
            self.output.write_bytes(b"other writer")
            return {"changed": 1}

        with patch("redai.__main__.inspect_blender", side_effect=simulate):
            self.assertEqual(self.run_copy(self.output)[0], 1)
        self.assertEqual(self.output.read_bytes(), b"other writer")

    def test_no_change_no_copy(self):
        with patch("redai.__main__.inspect_blender", return_value={"changed": 0}):
            self.assertEqual(self.run_copy(self.output)[0], 0)
        self.assertFalse(self.output.exists())

    def test_refuse_downgrade(self):
        bpy = Obj(data=Obj(version=(5, 1, 0)), app=Obj(version=(4, 5, 3)))
        with self.assertRaisesRegex(RuntimeError, "version"):
            repair_scene(bpy, ["--save-copy", str(self.output)])


FIXTURE = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh = bpy.data.meshes.new("Panel")
mesh.from_pydata([(0,0,0),(1,0,0),(0,1,0),(2,0,0),(3,0,0),(4,0,0),
                  (5,0,0),(6,0,0),(7,0,0)], [(3,4)], [(0,1,2),(6,7,8)])
mesh.update()
mesh.uv_layers.new(name="Surface")
mesh.materials.append(bpy.data.materials.new("Oak"))
scene = bpy.context.scene
scene.collection.objects.link(bpy.data.objects.new("Panel", mesh))
shared = mesh.copy()
for name in ["Linked A", "Linked B"]:
    scene.collection.objects.link(bpy.data.objects.new(name, shared))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


@unittest.skipUnless(os.environ.get("RED_AI_BLENDER"), "Set RED_AI_BLENDER to run with Blender")
class BlenderIntegrationTests(unittest.TestCase):
    def test_preview_repair_and_reopen(self):
        def run(*args):
            with redirect_stdout(io.StringIO()) as out:
                status = main(list(map(str, args)))
            self.assertEqual(status, 0, out.getvalue())
            return json.loads(out.getvalue())

        with TemporaryDirectory() as temp, patch.dict(os.environ, BLENDER_USER_RESOURCES=temp):
            source = Path(temp) / "original scene.blend"
            output = source.with_name("repaired scene.blend")
            subprocess.run([os.environ["RED_AI_BLENDER"], "--background", "--factory-startup",
                            "--disable-autoexec", "--python-exit-code", "1", "--python-expr",
                            FIXTURE, "--", str(source)], check=True, timeout=90)
            original = source.read_bytes()
            preview = run("repair", source)["repair"]
            self.assertEqual(preview["changed"], 0)
            planned = {o["name"]: o for o in preview["objects"]}
            self.assertEqual(planned["Panel"]["removed"], {"vertices": 1, "edges": 0, "faces": 0})
            self.assertEqual(planned["Linked A"]["skipped"], "shared")
            options = ("--remove-wires", "--remove-zero-area")
            result = run("repair", source, *options, "--output", output)["repair"]
            self.assertEqual(result["changed"], 1)
            self.assertEqual(source.read_bytes(), original)
            scene = run("scene", output, "--audit")["scene"]
            meshes = {o["name"]: o["mesh"] for o in scene["objects"]}
            panel = meshes["Panel"]
            self.assertEqual((panel["vertices"], panel["edges"], panel["faces"]), (3, 3, 1))
            self.assertEqual(panel["material_slots"], ["Oak"])
            self.assertEqual(panel["uv_layers"], ["Surface"])
            self.assertEqual(meshes["Linked A"]["vertices"], 9)
            self.assertEqual(meshes["Linked B"]["audit"]["counts"]["isolated_vertices"], 1)
            self.assertEqual(run("repair", output, *options)["repair"]["candidates"], 0)
