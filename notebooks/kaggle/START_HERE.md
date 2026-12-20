# RED AI · Kaggle and Studio

If you already have the repository, open a terminal at its root and update your clean checkout.

```powershell
git switch main
git pull --ff-only origin main
```

For a first checkout, run these commands instead.

```powershell
git clone https://github.com/redmrred3-hub/RED_AI.git
Set-Location RED_AI
```

The [nine-cell notebook](RED_AI_Kaggle.ipynb), [copyable cells](Copy_cells.md) and [local launcher](Studio_Kaggle.py) are together in `notebooks/kaggle/`. Run the notebook on Kaggle and the launcher on the computer with Blender.

## A. Test the notebook first

1. Sign into Kaggle with an account that has access to the model dataset and GPU quota. Create a **private** notebook and import **RED_AI_Kaggle.ipynb**. Alternatively, copy the nine code blocks from **Copy_cells.md** into separate cells. (`redmrred3-hub/RED_AI` is public, so cloning `main` works with Kaggle Internet ON without a GitHub token; contributors open pull requests from feature branches.)
2. Turn on Internet. Keep the accelerator off for the first check. Use **Add Input** to attach the Hunyuan3D 2.1 weights dataset. It should contain `hunyuan3d-dit-v2-1` and `hunyuan3d-vae-v2-1` with checkpoints and YAML configs. The old dataset handle was `volo000/red-ai-hunyuan3d-2-1-models`. Confirm the actual handle on Kaggle. Private datasets require access. Do not put secrets into the code.
3. Attach a small image dataset containing one `reference.png` with a transparent background, or set `IMAGE_PATH` in cell 1. Quixel materials are optional for this shape test.
4. Run all nine cells with `RUN_GPU = False`. The notebook fetches pinned RED AI and Tencent source, checks the mount, installs missing Python packages and imports the runtime. Check the printed model paths and image preview. Fix errors before using GPU time.
5. Choose a T4 in Kaggle, keep Internet enabled, set `RUN_GPU = True` in cell 1 and run from the beginning. Cell 7 loads the model and cell 8 generates one GLB. If memory is tight, try 192 instead of 256 for octree resolution in cell 8. Lower steps mainly reduce time.
6. Download the GLB in cell 9 or save a version with outputs. End the GPU session. If your friend runs Kaggle and you run Studio, they can send **only the GLB**. In [your regular Studio](http://127.0.0.1:8765/) select **Edit 3D**, clear **Use current preview**, choose the file and click **Generate asset**.

## B. Optional automatic connection from the local Studio

Use this on the computer running Blender. Its own authenticated Kaggle account needs dataset access, Internet access on notebooks and T4 quota. This does not connect two accounts or reuse the manual session. Never exchange Kaggle tokens. If only your friend has access, use part A or have them run part B on their computer.

**Cost and privacy** — Every confirmed generation uploads a resized copy of the image inside a new **private notebook**, then starts a separate GPU run. Notebook code and outputs can remain on the account until removed. Use images you can upload. The CLI requests a 20-minute execution limit. Queue time is extra. Cancelling Studio or closing the browser does not stop Kaggle. Check the notebook page before retrying. No public tunnel is needed.

**Windows setup** — From the repository root, run these commands once. You need Python 3.10+, Git, Node/npm and Blender.

```powershell
npm.cmd ci --omit=dev --ignore-scripts
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install --upgrade kaggle Pillow
kaggle auth login
python -m redai doctor
```

Keep the launcher’s notebook template unchanged. Make manual edits in your private Kaggle copy. Set your **own** Kaggle username, the **actual** model handle and a valid Blender path if the doctor didn't find Blender.

```powershell
# Only needed if the doctor did not find Blender
# $env:RED_AI_BLENDER = "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
python .\notebooks\kaggle\Studio_Kaggle.py --owner YOUR_KAGGLE_USERNAME --dataset OWNER/DATASET-SLUG
```

On future launches, open PowerShell at the repository root, set the venv PATH again and run the launcher command.

1. Open [connected Studio](http://127.0.0.1:8767/). The regular port 8765 stays separate.
2. Choose **Image**, select a PNG/JPEG, choose **Hunyuan3D 2.1 · Kaggle**, start with 20 steps and click **Generate asset**. Confirm only when ready. For a neutral test clear the default prompt. The image drives the shape. Color, smooth, turn and scale instructions apply locally in Blender.
3. Keep the terminal running. The launcher polls the private notebook about every 15 seconds, checks the matching GLB, imports it through RED AI's existing Blender engine and displays the result. Blender handles UVs and exports. Download the bundle or find it under `outputs/<job-id>/`.
4. If anything fails, check the printed Kaggle job link or `kaggle-job.txt` in the local job folder. If the model dataset is private, ask the owner for access on your own account. This automatic path expects a single complete model set, with no manual path overrides.
5. The launcher does not modify your source files. Stop it with Ctrl+C. It uses the same RED AI Studio code and requires the original kit notebook beside the launcher.

## References and verification

- [RED AI source](https://github.com/redmrred3-hub/RED_AI/tree/04dd2f1e70a3e2b647646eceaac4ba8b0f0bfbdc)
- [Tencent Hunyuan3D 2.1 source and license](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/82920d643c0dc2f7bfd7255f45f62d386edfe60c)
- [Kaggle CLI authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) and [notebook commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

All nine cells were syntax-checked. The submission and download path was simulated locally with a real Blender import and export. The live dataset, Kaggle authentication, GPU runtime and model output have not been tested. No Kaggle account or credentials are included.
