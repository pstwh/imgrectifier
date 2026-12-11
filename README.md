# imgrectifier

imgrectifier is a Python library for flattening photos of documents. It finds the page, unwarps curls, folds and perspective,
straightens the text lines and turns the page upright, so the output looks like a scan. Inference runs on
[onnxruntime](https://onnxruntime.ai) with a small native extension for the image work, on CPU or GPU.

Try it in the browser: https://pstwh.github.io/imgrectifier-web/

This is version 0.1.0. The plan is to keep improving the models and the pipeline release after release, chasing a flawless
result on every photo, while it keeps running well on a plain CPU.

0.1.0 has the same pipeline and models as 0.0.1. Only the place the models are downloaded from changed: they moved out of the git
repository into the GitHub release, so the repository stays small.

## Installation

For cpu

```bash
pip install "imgrectifier[cpu]"
```

For cuda (CUDA and cuDNN come as pip wheels, only the NVIDIA driver is needed)

```bash
pip install "imgrectifier[gpu]"
```

The models (about 145 MB) are downloaded on first use from the GitHub release of this version, checked against the sha256 in
[`manifest.json`](src/imgrectifier/models/manifest.json) and cached in `~/.cache/imgrectifier`. A clone works the same way:

```bash
git clone https://github.com/pstwh/imgrectifier
cd imgrectifier
pip install -e ".[cpu]"
```

A C compiler is optional: when the native extension cannot be built, imgrectifier falls back to OpenCV and NumPy and gives the same
output, only slower.

## Usage

### Command Line Interface

You can use imgrectifier from the command line by providing an image file:

```bash
imgrectifier examples/1.jpg
```

This writes `examples/1_rectified.jpg`. Folders and several files work too:

```bash
imgrectifier photos/ -o flat/ --device cuda
imgrectifier scan.jpg -o scan_flat.png --size 2000 --color
```

| option | what it does |
|---|---|
| `-o, --output` | output file, or folder when there are several inputs |
| `--device auto\|cpu\|cuda` | where to run the models (default `auto`) |
| `--size` | long side of the output in pixels (default 1280) |
| `--color` | flatten the illumination and whiten the paper |
| `--no-text` | skip text straightening |
| `--no-orientation` | keep the page as found, do not turn it upright |
| `--no-refine` | skip the iterative mesh refinement |
| `--low-memory` | keep a single model in memory at a time |
| `--models-dir` | use the models in this folder |
| `--info` | print per-image details as JSON lines |

### Using in Code

You can also incorporate imgrectifier into your Python code as follows:

```python
from imgrectifier import Rectifier

rectifier = Rectifier()
result = rectifier.rectify("examples/1.jpg")
result.save("examples/1_rectified.jpg")
```

`rectify` accepts a path, raw bytes, a NumPy RGB array or a PIL image, and returns a `Result` with:

- `image`: the rectified page, RGB `uint8`
- `flow`: the backward map from the output to the photo, `2 x H x W` in normalized `0..1` coordinates
- `inside`: which output pixels came from inside the photo
- `orientation`: quarter turns applied to make the page upright
- `info`: the decisions taken (model used, aspect, deskew angle, text corrections, ...)

If you want to use CUDA:

```python
from imgrectifier import Rectifier

rectifier = Rectifier(device="cuda")
image = rectifier.rectify("examples/1.jpg").to_pil()
```

For many photos, `rectify_many` runs the models of the next photo while the current one is being finished:

```python
from pathlib import Path

from imgrectifier import Rectifier

rectifier = Rectifier(device="cuda")
photos = sorted(Path("photos").glob("*.jpg"))
for path, result in zip(photos, rectifier.rectify_many(photos)):
    result.save(f"flat/{path.stem}.jpg")
```

### Demo

The Gradio demo is a separate package, so the library itself does not depend on Gradio:

```bash
pip install "./demo[cpu]"   # or "./demo[gpu]"
imgrectifier-demo
```

Then open http://127.0.0.1:7860 and drop a photo: the photo, the detected page with its mesh and the rectified page are shown side
by side.

### Example

The detected page and its mesh, drawn the same way as the demo, next to the rectified page. These come from
`imgrectifier examples/1.jpg examples/2.jpg` with the default settings.

<table>
    <thead>
        <tr>
            <td>detected page and mesh</td>
            <td>rectified</td>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><img src="https://raw.githubusercontent.com/pstwh/imgrectifier/main/examples/1_mesh.jpg" width="400" /></td>
            <td><img src="https://raw.githubusercontent.com/pstwh/imgrectifier/main/examples/1_rectified.jpg" width="400" /></td>
        </tr>
        <tr>
            <td><img src="https://raw.githubusercontent.com/pstwh/imgrectifier/main/examples/2_mesh.jpg" width="400" /></td>
            <td><img src="https://raw.githubusercontent.com/pstwh/imgrectifier/main/examples/2_rectified.jpg" width="400" /></td>
        </tr>
    </tbody>
</table>

## How it works

| stage | model |
|---|---|
| page localization | `localizer.onnx`, 4 rotations |
| mesh rectification | `rectifier.onnx` (EfficientNet B0) + `rectifier_member0.onnx` (B2), 4 rotations each |
| hard crops | `fallback.onnx` and `fallback_middle.onnx` when the coverage gate rejects the main mesh, `elongated.onnx` for long thin pages |
| refinement | `refiner0.onnx` + `refiner1.onnx`, 3 iterations on the rectified page |
| page aspect | geometric estimate from the mesh, `global.onnx` when that fails |
| text straightening | glyph, line and texture analysis on the rectified page (no model) |
| orientation | `orientation.onnx` on the page and four corner crops |

All models are stored in half precision. Every model runs on single images with fixed shapes, so CPU and GPU results are
reproducible run to run.

## Speed

Average over 24 real phone photos at the default output size (1280 px), models already loaded:

| device | `rectify` | `rectify_many` | `rectify(..., text_straightening=False)` |
|---|---|---|---|
| RTX 3090 | 373 ms | 240 ms | 203 ms |
| Ryzen 9 5950X (16 cores) | 1.83 s | 1.72 s | 1.66 s |

The first call also loads the models: about 3 s on CPU and 5 s on CUDA.

## Models

The model files are attached to the [GitHub release](https://github.com/pstwh/imgrectifier/releases) of each version, so the
repository stays small. [`src/imgrectifier/models`](src/imgrectifier/models) holds `pipeline.json` (the pipeline settings) and
`manifest.json` (model set version, release, sha256 and size of each file).

```bash
python -m imgrectifier.manage show      # manifest
python -m imgrectifier.manage path      # folder in use (downloads if needed)
python -m imgrectifier.manage verify    # check every file against the manifest
python -m imgrectifier.manage download  # fill the cache ahead of time
```

`IMGRECTIFIER_MODELS_DIR` points the library at a folder of models, `IMGRECTIFIER_HOME` moves the cache and
`IMGRECTIFIER_MODELS_URL` downloads from a mirror.

To ship a new model set, copy it in and rewrite the manifest, then commit, tag and attach the files to the release named in the
manifest (by default `v<package version>`):

```bash
python scripts/update_models.py --source path/to/new/models --version 0.2.0
gh release create v0.2.0 src/imgrectifier/models/*.onnx
```

## Tests

```bash
pip install -e ".[cpu]" pytest pillow
pytest
```
