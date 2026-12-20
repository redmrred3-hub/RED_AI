# RED AI

RED AI is a Blender assistant in development. The first local tool checks for Blender
and can inventory add-ons. Asset generation, editing and the browser preview are planned.

## Check your setup

From the repository root, use Python 3.10 or newer. No package installation is needed.

```powershell
python -m redai doctor
```

This prints JSON with the Python version, operating system and Blender path.
It checks `--blender`, then `RED_AI_BLENDER`, then PATH and standard Windows
Blender 5.1 locations. An explicit override takes priority even if the path is invalid.
Exit code 1 means discovery or inspection failed.

## Inspect Blender

Use your trusted local Blender installation. Adjust the path if needed.

```powershell
python -m redai doctor --inspect --blender "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
```

This starts Blender in the background with your preferences so enabled add-ons can load.
The probe reports Blender's version, discovered add-ons, enabled states and registered
operators under `hops`, `boxcutter` and `bc`. It does not enable add-ons, invoke their
operators, load a project or render. A listed operator may still need a specific UI context.

## Development

```powershell
python -m unittest discover -s tests -v
```

- `redai/` contains the local command and Blender probe. Tests simulate Blender.
- `RED_AI` is the original notebook export. Keep it intact.
- Keep local models, datasets and generated assets in the ignored `models/`,
  `datasets/` and `outputs/` directories. Keep credentials out of Git.
- Work on feature branches and review changes before merging into `main`.

The next milestone is a read-only scene report for meshes, UVs and material slots.
The planned workflow uses Blender for UV preparation, Quixel Mixer for texturing
and Blender for export to Unreal Engine. A future preview will use the same engine.
