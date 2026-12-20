# RED AI

RED AI connects a local browser workspace and Python CLI to one Blender engine.
It builds editable assets, inspects and repairs mesh copies, prepares Quixel Mixer
geometry, connects exported PBR maps and writes GLB, Blender and FBX files.

## Open the studio

Use Python 3.10+, Blender and npm. From the repository root, install the pinned
local viewer once, then start the loopback server.

```powershell
npm ci --omit=dev --ignore-scripts
python -m redai studio
```

Open [RED AI Studio](http://127.0.0.1:8765). Click **Generate asset** to build
the example robot, then use **Play**, **Inspect scene** and **Download ZIP**.
Library lists up to 24 recent jobs. Keep the server local and use trusted inputs.
The interface accepts self-contained GLB, PNG and JPEG uploads up to 52 MB combined.
Use the CLI for larger inputs and trusted Blender projects. Stop with Ctrl+C.

| Mode | Supported work |
| --- | --- |
| Text · CPU | Rule-based presets for robot, drone, chair, desk, crate, cube and sphere. Use a color and optional edits. |
| Image · CPU | Turn brightness into a low-resolution 3D relief. A prompt can control color and edits. |
| Edit 3D | Import a GLB or reuse the current preview. Scale, rotate, recolor, smooth, bevel and prepare UVs. |
| Hunyuan3D 2.1 | Optional image-conditioned inference with local weights and CUDA. A local text-to-image pipeline can make a reference first. |

CPU presets cover the listed vocabulary. Arbitrary natural language modeling is outside
their scope. Image plus prompt uses the image for geometry and recognized commands
for subsequent Blender edits. Unsupported words are ignored. On CPU the studio runs
one build at a time with two Blender threads. The viewport uses local Three.js and
falls back to a rendered PNG when WebGL is unavailable.

## Create and edit with Python

```powershell
python -m redai create "Red robot waving" --render
python -m redai create "blue drone rotate 15" --scale 0.8
python -m redai create "gold relief" --input "D:\Assets\reference.png"
python -m redai create "smooth bevel 0.01" --input "D:\Assets\Chair.blend" --target Top
python -m redai create --input "D:\Assets\shape.glb" --unwrap --bake
```

Each job uses a new folder under `outputs/`. Keep the folder or its ZIP.
The ZIP includes the GLB preview, editable project, Mixer OBJ, Unreal FBX,
report, requested renders/bakes and any supplied Mixer maps. Local logs, machine
paths and source uploads stay outside the ZIP. Blender files can contain references
to external source resources. Keep those resources with the original.

- `--scale` ranges from 0.05 to 10. `--turn` rotates around Z in degrees.
  `--target` limits smoothing, bevel and color edits to an exact mesh name.
  Numeric prompt commands override the corresponding controls.
- The robot preset builds an eight-bone rig with rigid skin weights. Add `wave`
  or `--animate` to keyframe a 73-frame greeting. Checks cover unweighted vertices
  and finite sampled poses. This is a segmented robot rig, not general humanoid auto-rigging.
- `--render` adds a 512 px Cycles CPU still. `--bake` repacks UVs and creates
  a 512 px AO map. Review the UV layout and bake before final painting.
- A build operates on the active scene. It adds studio lights and a camera to the
  exported copy. Direct inspection and repair commands are described below.

## Quixel Mixer and Unreal handoff

1. Export the model after UV preparation. Import `Mixer.obj` as a custom mesh in
   Quixel Mixer. Blend the chosen materials there and export one texture set.
2. Use **Edit 3D** with the corresponding GLB, or pass the exported Blender file.
   Select the exported maps in **Quixel Mixer**. Keep UV repacking and baking off.
3. The return step replaces the surface materials with one PBR material. Maps
   support Color, Roughness, Metallic, NormalGL or NormalDX, AO and Displacement.
   OpenGL normals take priority. DirectX green is inverted, AO modulates color,
   and displacement feeds bump. Inspect the packed maps in Blender.
4. Import `Unreal.fbx` as static or skeletal geometry in Unreal Engine 5.8.
   For the waving robot include animation. Verify scale, skeleton and motion, then
   connect the maps in Unreal. Complex Blender nodes may need manual recreation.

```powershell
python -m redai create --input "D:\Assets\asset.blend" --maps "D:\Assets\MixerExport" --render
python -m redai inputs "D:\Assets\Datasets"
python -m redai studio --datasets "D:\Assets\Datasets"
```

The material library scanner looks for `dataset_index.json`, `README.md`,
`records/` and unpacked `materials/`. Keep one pack and resolution per folder.
Direct library selection previews the source maps. Mixer painting and Unreal
import are manual steps. Neither application is bundled.

## Optional GPU workflow

**[Kaggle setup and Studio connector](notebooks/kaggle/START_HERE.md)** ·
[Nine-cell notebook](notebooks/kaggle/RED_AI_Kaggle.ipynb) ·
[Copyable cells](notebooks/kaggle/Copy_cells.md) ·
[Local launcher](notebooks/kaggle/Studio_Kaggle.py)

Start with the CPU checks. The optional launcher runs Studio on port 8767.
Each confirmed image submission creates a private Kaggle notebook and requests
a separate T4 run. The launcher downloads the GLB for local Blender processing.
Keep your Kaggle credentials on your own computer.

[Open the notebook](notebooks/RED_AI.ipynb) for an offline-first input check
and an explicitly enabled shape job. The original `RED_AI` export is preserved.
The notebook can use a mounted RED AI checkout or clone public main. It prints
the revision and actual input locations. The exported dataset version IDs are
historical references. Verify the attached versions and licenses in your workspace.

Use a trusted [Tencent Hunyuan3D 2.1 runtime](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
with matching dependencies, including PyTorch, Pillow, trimesh and the upstream
`hy3dshape` package. Point `RED_AI_SHAPE_RUNTIME` in the notebook to the outer
`hy3dshape` source folder when using a checkout. The scanner checks DiT and VAE
folders, configurations and approximate file sizes. This does not verify integrity.
Inference expects the official combined pipeline checkpoint and uses its built-in
VAE. The separate VAE is inventoried. A shape job uses FP16, 20 steps and 256
octree resolution by default. The free VRAM check is a lower bound and cannot
guarantee a fit. There is no neural texture stage.

On a local CUDA host, install the trusted runtime separately and use
`python -m redai create --ai --datasets PATH --input reference.png`. For text
only, set `RED_AI_TEXT_MODEL` to an existing compatible Diffusers model folder
and supply a prompt. That path requires Diffusers and Accelerate. No model
weights or PyTorch updates are installed automatically. Download the cloud ZIP
or save version outputs before ending a session. Bring the GLB into **Edit 3D**.

## Check your setup

The inspection tools need only Python and the Blender executable.

```powershell
python -m redai doctor
```

This prints JSON with the Python version, operating system and Blender path.
It checks `--blender`, then `RED_AI_BLENDER`, PATH, an optional ignored
`.redai-local.json` with a `blender` absolute path, then standard Windows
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

## Live Blender 5.1 control (Hard Ops & Boxcutter)

Launch Blender with user preferences preserved (so **Hard Ops** and **Boxcutter** load)
and connect RED AI over loopback `127.0.0.1:9876`, or install [blender_live.py](redai/blender_live.py)
as a Blender add-on (**View3D → Sidebar → RED AI**):

```powershell
python -m redai live --blender "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
python -m redai do "Create a steel cube named Chassis, hard ops sharpen width 0.02, boxcutter cut on z" --execute
python -m redai vision "Build sleek scout ship" --image ref.png --ollama qwen2.5vl:7b --steps 4
```

- Uses an allowlisted action schema (`blender_schema.py`) and pushes Blender undo steps automatically.
- Builds multi-part hard-surface assemblies (`sci_fi_crate`, `tank`, `turret`, `drone`, `console`, `weapon`, `building`, etc.), enforces clean `Mirror -> Boolean -> Bevel -> WeightedNormal` modifier ordering, and computes target-bounds-aware **Hard Ops** / **Boxcutter** cuts (`side`, `count` arrays).
- Supports reference image proportions/palette analysis & Front viewport image planes, procedural shader nodes, 3-point/cyberpunk lighting, hero cameras, turntable/keyframe animation, armature rigging, and EEVEE/Cycles PNG rendering.
- **Blender Viewport Vision Loop** (`Observe -> Critique -> Act`): captures live viewport PNGs via `capture_viewport` (hero, front, side, top, or active view), compares the viewport against your prompt/reference image with a Vision LLM, applies allowlisted edits iteratively, and supports **Snapshot** and **Stop** controls in the **Live Blender** Studio panel or CLI (`python -m redai vision`).
- Optional local Ollama or OpenAI-compatible Vision LLM planning can be enabled with `--ollama` / `--llm-url` (or in the **Live Blender** Studio tab), falling back cleanly to the built-in multi-step planner.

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

## Preview and repair a mesh

Use a trusted file and a Blender version at least as recent as the project.
Preview isolated vertex removal first. The preview works in memory and writes no project.

```powershell
python -m redai repair "D:\Assets\Chair.blend"
```

Check `repair.objects` for planned removal counts and skip reasons. To apply the
same cleanup, specify a new filename alongside the source. Reopen it for review.

```powershell
python -m redai repair "D:\Assets\Chair.blend" --output "D:\Assets\Chair.cleaned.blend"
python -m redai scene "D:\Assets\Chair.cleaned.blend" --audit
```

- Add `--remove-zero-area` to remove faces with exactly zero area. Add
  `--remove-wires` to remove edges without faces. Use the same flags for preview
  and save. Cleanup runs in face, edge, then isolated vertex order.
- Cleanup skips linked, overridden, shared, surface-free and non-object-mode
  meshes. It also skips meshes with shape keys, vertex groups, modifiers,
  mesh animation data or custom normals. It leaves at least one face on each mesh.
- Only the active scene is processed. A successful save creates a separate
  project beside the original to keep relative asset paths valid. Existing files
  are never replaced. If nothing changes, no copy is written. To undo, reopen
  the original. Review the copy before using it for export.
- Holes, overlapping surfaces and UV mapping need artistic decisions. Cleanup
  leaves them alone. Mesh edits can change vertex indices.

## Development

```powershell
python -m unittest discover -s tests -v
```

- `redai/` contains the local command and Blender probes. Set `RED_AI_BLENDER`
  to a trusted Blender executable to include the disposable project integration test.
  The test previews cleanup, saves and reopens a copy, and checks the original bytes.
- `RED_AI` is the original notebook export. Keep it intact.
- Keep local models, datasets and generated assets in the ignored `models/`,
  `datasets/` and `outputs/` directories. Keep credentials out of Git.
- Work on feature branches and review changes before merging into `main`.

For browser tests, install development dependencies with `npm ci --ignore-scripts`,
start the studio, set `$env:RED_AI_UI_BUILD='1'`, and run `npm run test:ui` with
Edge installed. The browser test creates a local example and checks playback,
inspection, ZIP download and the mobile layout. The Blender integration tests also
exercise PBR import and reimport an animated FBX to check motion.
