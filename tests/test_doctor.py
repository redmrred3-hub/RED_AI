import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from redai.__main__ import find_blender, inspect_blender, main
from redai.blender_probe import inventory


class DoctorTests(unittest.TestCase):
    def test_explicit_path_wins(self):
        self.assertEqual(find_blender(__file__), Path(__file__).resolve())

    def test_missing_blender(self):
        with redirect_stdout(io.StringIO()) as output:
            status = main(["doctor", "--blender", "missing/blender.exe", "--inspect"])
        self.assertEqual(status, 1)
        self.assertIn("--blender", json.loads(output.getvalue())["error"])

    @patch("redai.__main__.inspect_blender")
    def test_default_never_launches(self, inspect):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["doctor", "--blender", __file__]), 0)
        inspect.assert_not_called()

    def test_report_transfer(self):
        def simulate(args, **kwargs):
            self.assertIn("--background", args)
            self.assertIn("--disable-autoexec", args)
            self.assertEqual(args[-2], "--")
            Path(args[-1]).write_text('{"version":"5.1"}', encoding="utf-8")
            return Obj(returncode=0)

        with patch("redai.__main__.subprocess.run", side_effect=simulate):
            self.assertEqual(inspect_blender("blender"), {"version": "5.1"})

    def test_addon_states_and_operator_names(self):
        bpy = Obj(app=Obj(version_string="5.1"),
                  context=Obj(preferences=Obj(addons={"HOps": object()})),
                  ops=Obj(hops=Obj(bevel=object())))
        modules = [Obj(__name__="HOps", bl_info={"name": "Hard Ops"}),
                   Obj(__name__="BoxCutter")]
        result = inventory(bpy, modules)
        self.assertEqual([a["enabled"] for a in result["addons"]], [True, False])
        self.assertEqual(result["operators"], {"hops": ["bevel"]})

    @patch("redai.__main__.subprocess.run", return_value=Obj(returncode=1))
    def test_probe_failure(self, run):
        with self.assertRaises(RuntimeError):
            inspect_blender("blender")
