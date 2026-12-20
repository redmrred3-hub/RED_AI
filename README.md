# RED AI

RED AI is a Blender assistant in development. Its local tools inspect saved scenes,
check for Blender and inventory add-ons. Asset generation, editing and a preview are planned.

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

## Inspect a saved scene

```powershell
python -m redai scene "D:\Assets\Chair.blend"
```

Use a trusted project and replace the example path with your own. The same
`--blender` override works here. Blender runs in the background with factory
preferences and automatic script execution disabled. The command prints JSON
without saving the project or rendering. Unsaved changes in an open editor are excluded.

The report covers the active scene, its camera, counts by object type, and each
object's scale and modifiers. Meshes include base geometry counts, UV layer names,
material slots and the number of faces without assigned materials. Totals count
shared meshes once per object and exclude modifier results and generated instances.

Use `scene.issue_counts` to see how many objects need review. Check each object's
`mesh.issues` for details.

| Flag | What to check |
| --- | --- |
| `no_faces` | Confirm the mesh is meant to contain only points or edges. |
| `missing_uv` | Unwrap the surface before sending it to Quixel Mixer. |
| `unassigned_material` | Check the material slots used by the affected faces. |
| `non_unit_scale` | Review scale before baking or export, especially for mirrored objects. |

### Run a mesh audit

```powershell
python -m redai scene "D:\Assets\Chair.blend" --audit
```

The optional audit checks isolated vertices, wire edges, boundary edges, edges
shared by more than two faces, and zero-area faces. It also checks the active UV
map for non-finite coordinates and faces collapsed to a point or line.

Read `scene.recommendations` for suggested actions. Each object's `mesh.audit.counts`
shows nonzero findings by element count. For example, one open quad has four
boundary edges but contributes one object to `scene.issue_counts.boundary_edges`.
An opening can be intentional. The audit never edits geometry and does not check
UV overlap, texture quality or shader correctness. Linked meshes share one audit.

## Development

```powershell
python -m unittest discover -s tests -v
```

- `redai/` contains the local command and Blender probe. Tests simulate Blender.
- `RED_AI` is the original notebook export. Keep it intact.
- Keep local models, datasets and generated assets in the ignored `models/`,
  `datasets/` and `outputs/` directories. Keep credentials out of Git.
- Work on feature branches and review changes before merging into `main`.

The planned workflow uses Blender for UV preparation, Quixel Mixer for texturing
and Blender for export to Unreal Engine. A future preview will use the same engine.
