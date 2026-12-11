# imgrectifier

imgrectifier is a Python library for flattening photos of documents. It finds the page, unwarps curls, folds and perspective,
straightens the text lines and turns the page upright, so the output looks like a scan. Inference runs on
[onnxruntime](https://onnxruntime.ai) with a small native extension for the image work, on CPU or GPU.

Try it in the browser: https://pstwh.github.io/imgrectifier-web/ (the browser demo runs version 0.2.0 too)

This is version 0.2.0. The plan is to keep improving the models and the pipeline release after release, chasing a flawless
result on every photo, while it keeps running well on a plain CPU.

Compared to 0.1.0, this release runs about 3x faster on CPU, needs 4 models (65 MB) instead of 10 (145 MB), flattens the DocUNet
benchmark with less distortion, leaves flat scans and already cropped pages untouched, and no longer depends on OpenCV.

## Installation

For cpu

```bash
pip install "imgrectifier[cpu]"
```

For cuda (CUDA and cuDNN come as pip wheels, only the NVIDIA driver is needed)

```bash
pip install "imgrectifier[gpu]"
```

The models (about 65 MB) are downloaded on first use from the GitHub release of this version, checked against the sha256 in
[`manifest.json`](src/imgrectifier/models/manifest.json) and cached in `~/.cache/imgrectifier`. A clone works the same way:

```bash
git clone https://github.com/pstwh/imgrectifier
cd imgrectifier
pip install -e ".[cpu]"
```

A C compiler is optional: when the native extension cannot be built, imgrectifier runs the same algorithms in NumPy and gives
exactly the same output, about 6x slower. OpenCV and SciPy are not needed.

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
`imgrectifier examples/1.jpg examples/2.jpg` with the default settings on CPU.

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
| flat page check | border and glyph analysis that leaves flat scans and already cropped pages untouched |
| page localization and coarse mesh | `stage1.onnx` (EfficientNet B2, 17x17 mesh, zooms in on small documents) |
| iterative mesh refinement | `refiner.onnx` (EfficientNet B2, up to 3 iterations on the rectified page) |
| surface fields | `physnet.onnx` (EfficientNet B0: text direction, stretch, creases, paper and occlusion masks on the rectified page) |
| surface solver | least-squares fit of a 29x29 mesh to those fields, with the page border snapped to the paper edge |
| text straightening | glyph, line and texture analysis on the rectified page (no model) |
| orientation | `orientation.onnx` on the page and four corner crops |

All models store their weights in half precision, about 65 MB in total.

## Speed

Average over 24 real phone photos at the default output size (1280 px), models already loaded:

| device | `rectify` | `rectify_many` | `rectify(..., text_straightening=False)` | clean flat document |
|---|---|---|---|---|
| RTX 3090 | 163 ms | 144 ms | 135 ms | 33 ms |
| Ryzen 9 5950X (16 cores) | 561 ms | 537 ms | 537 ms | 123 ms |

The first call also loads the models: about 1.0 s on CPU and 3.4 s on CUDA.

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
python scripts/update_models.py --source path/to/new/models --version 0.3.0
gh release create v0.3.0 src/imgrectifier/models/*.onnx
```

## Tests

```bash
pip install -e ".[cpu]" pytest
pytest
```

`tests/test_fallback.py` checks that the NumPy fallback gives bit-identical results to the native extension.
