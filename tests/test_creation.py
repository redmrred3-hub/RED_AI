import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zipfile
import zlib

from redai.engine import build, new_folder, plan
from redai.resources import discover, maps_in
from redai.shape import check_glb
from redai.studio import Studio, upload


def texture(rgb):
    def chunk(kind, content):
        return (struct.pack(">I",len(content)) + kind + content +
                struct.pack(">I",zlib.crc32(kind+content)))
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",2,2,8,2,0,0,0))+
            chunk(b"IDAT",zlib.compress((b"\0"+bytes(rgb)*2)*2))+chunk(b"IEND",b""))


class CreationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_routing(self):
        spec = plan({"prompt":"Blue robot waving, scale 1.2 rotate -15 smooth bevel 0.01"})
        self.assertEqual((spec["kind"],spec["turn"],spec["scale"],spec["bevel"]),("robot",-15,1.2,.01))
        self.assertTrue(spec["animate"] and spec["smooth"])
        for prompt in ("dragon", "chair scale 11", "desk bevel 20"):
            with self.assertRaises(ValueError):
                plan({"prompt":prompt})

    def test_mount_discovery_reports_missing_data(self):
        parent = self.root/"unknown"/"renamed"/"v9"
        folder = parent/"hunyuan3d-dit-v2-1"
        folder.mkdir(parents=True)
        (folder/"config.yaml").write_text("test")
        (folder/"model.fp16.ckpt").write_bytes(b"incomplete")
        pack = self.root/"library"/"materials"/"rock"
        pack.mkdir(parents=True)
        (pack/"rock_Color.png").write_bytes(texture((35,55,75)))
        (pack/"rock_NormalDX.png").write_bytes(texture((128,128,255)))
        (self.root/"library"/"dataset_index.json").write_text("{}")
        inventory = discover(self.root)
        self.assertFalse(inventory["models"][0]["ready"])
        self.assertEqual(inventory["models"][0]["root"],str(parent.resolve()))
        library = inventory["libraries"][0]
        self.assertTrue(library["errors"])
        self.assertEqual(set(library["packs"]["rock"]),{"color","normal_dx"})

    def test_reject_browser_path_and_malformed_glb(self):
        with self.assertRaises(ValueError):
            upload(self.root,{"name":"../scene.blend","data":""})
        file = self.root/"broken.glb"
        file.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            check_glb(file)
        with self.assertRaises(ValueError):
            Studio(None,self.root,None,[]).job("../outside")

    def test_notebook_compiles_without_running(self):
        notebook = json.loads((Path(__file__).parents[1]/"notebooks/RED_AI.ipynb").read_text(encoding="utf8"))
        for cell in notebook["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"<cell>","exec")

    @unittest.skipUnless(os.environ.get("RED_AI_BLENDER"),"Requires Blender")
    def test_robot_and_exports(self):
        job = new_folder(self.root)
        build(os.environ["RED_AI_BLENDER"],job,{"prompt":"Red robot wave"})
        self.assertEqual(zipfile.ZipFile(job/"bundle.zip").testzip(),None)
        raw = (job/"asset.glb").read_bytes()
        doc = json.loads(raw[20:20+struct.unpack("<I",raw[12:16])[0]])
        self.assertTrue(doc["skins"] and doc["animations"])
        report = json.loads((job/"report.json").read_text())
        self.assertEqual(report["animation"]["unweighted_vertices"],0)
        self.assertFalse(report["issue_counts"])
        self.assertIn(b"Kaydara FBX",(job/"Unreal.fbx").read_bytes()[:32])
        self.assertIn("vt ",(job/"Mixer.obj").read_text())
        verify = """
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-1])
assert len(bpy.data.armatures) == 1 and bpy.data.actions
rig = next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
def pose(frame):
    bpy.context.scene.frame_set(frame)
    return rig.pose.bones['Hand.L'].matrix.translation.copy()
assert (pose(17)-pose(1)).length > .1, 'FBX lost motion'
"""
        subprocess.run([os.environ["RED_AI_BLENDER"],"--background","--factory-startup",
                        "--disable-autoexec","--python-exit-code","1","--python-expr",
                        verify,"--",str(job/"Unreal.fbx")],check=True,timeout=90,
                       env={**os.environ,"BLENDER_USER_RESOURCES":str(self.root)})

    @unittest.skipUnless(os.environ.get("RED_AI_BLENDER"),"Requires Blender")
    def test_mixer_round_trip(self):
        blender = os.environ["RED_AI_BLENDER"]
        job = new_folder(self.root)
        build(blender,job,{"prompt":"Cube","bake":True})
        self.assertTrue((job/"AmbientOcclusion.png").stat().st_size)
        for name in ["Color","Roughness","NormalDX","Metallic","Displacement","AmbientOcclusion"]:
            (self.root/(name+".png")).write_bytes(texture((128,128,255)))
        out = new_folder(self.root)
        build(blender,out,{},job/"asset.glb",maps_in(self.root))
        report = json.loads((out/"report.json").read_text())
        self.assertEqual(len(report["maps"]),6)
        self.assertEqual(len([t for t in report["textures"] if t["packed"]]),6)
        mesh = next(o["mesh"] for o in report["objects"] if o["type"]=="MESH")
        self.assertEqual(mesh["material_slots"],["Mixer • PBR"])
        self.assertEqual(len([m for m in zipfile.ZipFile(out/"bundle.zip").namelist() if m.startswith("maps/")]),6)
