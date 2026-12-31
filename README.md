# AI Wide Area Modeling

English | [日本語](README.ja.md)

A skill for [Claude Code](https://claude.com/claude-code) that lets an AI agent turn capture data (photos with camera poses, point clouds, 3D Gaussian Splatting) into lightweight geometric models of **large real-world scenes** in Blender: streets, infrastructure, shrines and temples, dams.

It does not paste photos on as textures. The agent reads dimensions from point-cloud sections, builds the shapes from numbers (JSON) and generator scripts, and corrects the differences by rendering from the same viewpoints as the capture photos.

This repository is a version of [AI Wide Area Modeling](https://github.com/Kotohibi/ai-wide-area-modeling) by Kotohibi, changed to work with [Spirula Studio](https://github.com/harry7557558/spirula-studio). The original refers to 3D Gaussian Splatting (3DGS) scenes through LichtFeld Studio; this version does not support LichtFeld Studio.

## What it does

- Sets up a metric, Z-up model frame and a scale from COLMAP-format camera poses, photos and points
- Reads a Spirula Studio training run: finds the COLMAP files, the photos, the splats and the shift between their coordinates by itself. Photos kept in another place or in sub-folders are linked to their COLMAP image names
- Straightens distorted, fisheye and 360° photos automatically (every COLMAP lens model)
- Reads dimensions from plan and section plots of the point cloud (1 m grid); triangulates thin objects from two or more photos
- Keeps parameters (JSON) apart from generator scripts, so the scene can be rebuilt through Blender MCP as often as needed
- Compares photo | 3DGS | Blender from the same viewpoint (the 3DGS can also be drawn from views saved in Spirula Studio or from any other place), measures the 3D distance between cloud and model, and checks the scale
- Finishing loop: renders the final look with the photo's pose and lens, traces each difference to its cause and fixes it
- Ports the finished model to Unreal Engine (optional)
- Publishes it as a Three.js page for the browser (optional)
- Checks long captures for lean and bending of the SfM result and straightens them; reads the dense cloud made by Spirula Studio, measures in its sections and compares the model with it (optional)
- Makes comparison and making-of films: photo (3DGS) | render | solid model from the same moving camera, captions in Japanese and English, music made with numpy (optional)
- Puts people in period clothes into a restored place (optional; the faces are never those of real people)

## Requirements

| Item | Needed | Used for |
|---|---|---|
| Claude Code (or another agent that supports Agent Skills) | yes | running the skill |
| Blender and Blender MCP | yes | modelling and rendering |
| Python 3 with `numpy` and `Pillow` | yes | analysis scripts |
| SfM result in COLMAP format (`cameras` / `images` / `points3D`, plus the photos) | yes | poses, photos, points. Results from other SfM software work once exported to COLMAP format |
| Python packages `scipy`, `opencv-python` | for some tools | captures with distorted, fisheye or 360° photos (`opencv-python`), dense-cloud sections, tilt check, films, cleaning of splats. Most scripts name what they need at the top. The statue examples also need `scikit-image` |
| [Spirula Studio](https://github.com/harry7557558/spirula-studio) v2026.12.15 or later | optional | referring to a 3DGS scene, making a dense cloud; without it the skill works from COLMAP and the photos alone |
| Python package `OpenImageIO` | with EXR photos | reads OpenEXR photos directly, without converting them. `python -m pip install OpenImageIO` |
| RoMa v2 weights (`romav2.0.1.pt`) | optional | making a dense cloud in Spirula Studio. Spirula does not include the file: get it yourself and check its licence |
| Unreal Engine and its MCP | optional | porting to a game engine |

## Preparing the input

You need an SfM result in COLMAP format and its photos. 3DGS is optional.

### With Spirula Studio

1. Load photos or a video (360° cameras included) into Spirula Studio and solve the camera poses (the result is a COLMAP-format `sparse/0`), or open a COLMAP-format result you already have
2. Train the splats. By default the run is written to `outputs/<name>` in the dataset folder
3. In the 3D view, go to the place that matters most and press **Ctrl+1** (saves the view; it becomes the reference of the model frame)
4. Tell Claude Code where the run folder (`outputs/<name>`) is. Give the whole folder, not only the `.ply`

The first step (`setup_project.py`) then does the following by itself:

- **Finds the photos**: it reads the photo folder from `config.json` in the run and from `.spirula-dataset.json` in the dataset, and links the files, sub-folders included, to the COLMAP image names. When several files fit equally well it warns instead of guessing. If you moved the photos after training, pass their folder with `--images <folder>`.
- **Corrects the lens**: distorted photos are written as straight ones to `pinhole/` in the working folder. Up to a 120° field of view a photo stays one picture; wider fisheye and 360° photos become up to six faces. The originals are not changed and the splats need no new training. The copies need disk space.

#### Dense cloud (optional, recommended)

To read dimensions to a few centimetres, let Spirula Studio make a dense cloud as well. **PyTorch is not needed.** Use the dense settings in the Spirula window, or this command:

```bash
spirula dense "<dataset folder>" --preset balanced --checkpoint "<path of romav2.0.1.pt>"
```

The result goes to the `dense` folder of the dataset. The skill finds the newest one and moves it into the model frame (metres). If you solve the camera poses again, make the cloud again too.

#### EXR photos

OpenEXR photos are used as they are, without a conversion to JPEG. Install OpenImageIO for Python first:

```bash
python -m pip install OpenImageIO
```

- Colours are shown with the same calculation as in Spirula Studio, and follow the colour settings of the training run.
- `--exposure <stops>` shows photos brighter that were developed dark; the setup suggests a number when they are. The files are not changed.
- Distorted, fisheye and 360° photos are written as straight ones to `pinhole/`. From EXR photos these are EXR files too.

### With a COLMAP-format result only

The skill also works without trained splats. Tell Claude Code where the folder with `sparse/0` (`cameras` / `images` / `points3D`) and the photos is. Photos are linked and lenses corrected in the same way as above.

## Install

Put this folder in your skills folder under the name `ai-wide-area-modeling`.

```bash
git clone https://github.com/KatsuhiroN/ai-wide-area-modeling.git ~/.claude/skills/ai-wide-area-modeling
```

To use 3DGS, put the location of the Spirula Studio program into the environment variable `SPIRULA_EXE`. On Windows, for example (use your own path, and restart Claude Code afterwards):

```powershell
setx SPIRULA_EXE "C:\path\to\spirula.exe"
```

Then ask Claude Code, for example:

- "Build a Blender model from this Spirula training run."
- "Build a Blender model from this COLMAP result and point cloud."
- "Model what I see in the view I saved in Spirula."
- "Render from the same viewpoint as the photos and fix the differences."
- "Compare the scale of the point cloud and the model from the top and the side."

## Layout

| Path | Contents |
|---|---|
| `SKILL.md` | the procedure itself (what the agent reads first) |
| `references/` | how far to trust each kind of data, typical failures, scale clues, verification methods, films, people, notes on Spirula Studio, Unreal and Three.js |
| `scripts/` | general tools (frame setup, links between photos and COLMAP, lens correction, drawing 3DGS with Spirula Studio, point export and plots, photo selection, triangulation, comparison sheets, Blender / Unreal scripts, dense clouds and their sections, rendering and checking of films, a shader check page and a night-sky module (stars, Moon, planets) for Three.js) |
| `tests/` | automatic tests with synthetic data |
| `recipes/` | recipes and example settings per scene type (elevated road and street, temple gate and grounds, dam and spillway, wooden school: ruin and restoration with a Three.js page, traditional Japanese house), with example code for building parts, plants, statues and films |

## Tests

`tests/` makes a small synthetic capture and checks the frames, the links between COLMAP and the photos, the lenses and the import of dense clouds and EXR photos (needs `opencv-python`, and `OpenImageIO` for the EXR part, less than a minute).

```bash
python tests/test_skill.py
```

With the environment variable `SPIRULA_EXE` set to the program, the splats are also drawn with the real Spirula Studio and compared with the photos.

## Environment variables

Per-project locations and the location of the program are taken from environment variables.

| Variable | Meaning |
|---|---|
| `BLENDER_SHARED` | a folder that both Blender and the agent can see |
| `SFM_DIR` | the SfM folder in COLMAP format (photos in `images/`); for a project with corrected lenses, the `pinhole` folder in the working folder |
| `PROJECT_DIR` | the project's working folder |
| `SPIRULA_EXE` | the Spirula Studio program (`spirula.exe`; only when 3DGS is used) |
| `SPIRULA_GPU` | number of the GPU Spirula Studio draws with (only with several GPUs) |
| `AWAM_SCRIPTS` | where this skill's `scripts/` folder is (only needed when a script is run through `exec`) |

## Article and example

| Article | Example video |
|---|---|
| [![Wide-Area AI Modeling with Claude, Blender, and a 360° Camera (English Edition)](docs/images/article_en.jpg)](https://x.com/kotohibi_3d/status/2119311262370988444) | [![Making-of video for AI wide-area modeling](docs/images/video_en.jpg)](https://x.com/kotohibi_3d/status/2121047725181727075) |
| **[Wide-Area AI Modeling with Claude, Blender, and a 360° Camera (English Edition)](https://x.com/kotohibi_3d/status/2119311262370988444)**<br>How to build a reality-aligned wide-area model from a 360° camera point cloud (article on X). | **[Making-of video (English edition)](https://x.com/kotohibi_3d/status/2121047725181727075)**<br>From the point cloud to a Blender model and an animation (post on X). |

The Japanese editions are in [README.ja.md](README.ja.md#記事と作例).

## Notes

- **The scale is an estimate.** SfM and 3DGS have no absolute scale, so it is set from known dimensions (stair riser, camera height, lane width and so on). Always report the basis and the error with the result.
- `recipes/` records real examples; it does not limit what you can model. Scene types without a recipe are built with the procedure in `SKILL.md` alone.
- The scripts under `recipes/` come from real projects and contain project-specific constants. Change the values before reusing them.
- The table of scale clues in `references/knowledge.md` gives values for Japan. Check against local standards elsewhere.
- This repository contains no capture data, 3D models or assets.
- 3DGS scenes are read by calling Spirula Studio from the command line (`spirula render`, `spirula export`); its window need not be open. The view currently on screen cannot be read, so save the views you want to use with Ctrl+1 to Ctrl+5.
- Lens correction changes the photos only, not mask images.
- The automatic tests pass on Linux. Windows and real captures (including clouds made by `spirula dense`) have not been tested yet.
- `pano_mvs.py`, which makes a dense cloud from 360° photos, is kept as a fallback for when Spirula Studio cannot make one. Only this script needs PyTorch and an NVIDIA GPU.
- The documents are mostly in Japanese, the comments in the scripts mostly in English.

## Third-party tools and assets

The skill describes how to use the following, but none of them is included. Get them separately and follow their terms.

- [Blender](https://www.blender.org/), [Spirula Studio](https://github.com/harry7557558/spirula-studio), [COLMAP](https://colmap.github.io/), Unreal Engine
- [Poly Haven](https://polyhaven.com/) textures, plant assets for Unreal Engine
- [MPFB](https://static.makehumancommunity.org/mpfb.html), a Blender add-on whose base body and targets (CC0) the examples with people read
- [GSI elevation tiles](https://maps.gsi.go.jp/development/ichiran.html) (Geospatial Information Authority of Japan; attribution is required when you use them)

## License

[MIT License](LICENSE)
