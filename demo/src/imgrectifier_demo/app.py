import argparse
import json
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

import imgrectifier

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
OUTLINE_SAMPLES = 64
MESH_LINES = 17
IMAGE_HEIGHT = 620

_rectifiers = {}
_lock = threading.Lock()


def rectifier_for(device, refine):
    key = (device, refine)
    with _lock:
        if key not in _rectifiers:
            _rectifiers[key] = imgrectifier.Rectifier(device=device, refine=refine)
        return _rectifiers[key]


def page_outline(flow, width, height):
    field = np.asarray(flow, np.float32).transpose(1, 2, 0)
    rows, cols = field.shape[:2]
    top = field[0, np.linspace(0, cols - 1, OUTLINE_SAMPLES).astype(int)]
    right = field[np.linspace(0, rows - 1, OUTLINE_SAMPLES).astype(int), -1]
    bottom = field[-1, np.linspace(cols - 1, 0, OUTLINE_SAMPLES).astype(int)]
    left = field[np.linspace(rows - 1, 0, OUTLINE_SAMPLES).astype(int), 0]
    points = np.concatenate([top, right, bottom, left]) * np.array([width - 1, height - 1], np.float32)
    return [tuple(p) for p in np.round(points).astype(int).tolist()]


def mesh_lines(flow, width, height, rows, cols):
    field = np.asarray(flow, np.float32).transpose(1, 2, 0)
    field_h, field_w = field.shape[:2]
    scale = np.array([width - 1, height - 1], np.float32)
    along_x = np.linspace(0, field_w - 1, OUTLINE_SAMPLES).astype(int)
    along_y = np.linspace(0, field_h - 1, OUTLINE_SAMPLES).astype(int)
    lines = [field[row, along_x] for row in np.linspace(0, field_h - 1, rows).astype(int)[1:-1]]
    lines += [field[along_y, col] for col in np.linspace(0, field_w - 1, cols).astype(int)[1:-1]]
    return [[tuple(p) for p in np.round(line * scale).astype(int).tolist()] for line in lines]


def mesh_shape(flow):
    height, width = np.asarray(flow).shape[1:]
    if height >= width:
        return MESH_LINES, max(3, round(MESH_LINES * width / height))
    return max(3, round(MESH_LINES * height / width)), MESH_LINES


def draw_outline(photo, flow, mesh=True):
    height, width = photo.shape[:2]
    canvas = Image.fromarray(photo.copy())
    draw = ImageDraw.Draw(canvas)
    thickness = max(2, round(max(height, width) / 400))
    if mesh:
        rows, cols = mesh_shape(flow)
        line_w = max(1, thickness // 2)
        for pts in mesh_lines(flow, width, height, rows, cols):
            draw.line(pts, fill=(0, 200, 255), width=line_w, joint="curve")
    outline = page_outline(flow, width, height)
    draw.line(outline + [outline[0]], fill=(40, 220, 90), width=thickness, joint="curve")
    return np.asarray(canvas, dtype=np.uint8)


def rectify(image, text_straightening, orientation_fix, color_correction, refine, size, device, show_mesh=True):
    if image is None:
        raise gr.Error("Upload a photo of a document first")
    photo = imgrectifier.load_image(image)
    rectifier = rectifier_for(device, refine)
    started = time.perf_counter()
    result = rectifier.rectify(photo, output_size=int(size), text_straightening=text_straightening,
                               color_correction=color_correction, orientation_fix=orientation_fix)
    seconds = time.perf_counter() - started
    info = dict(result.info, seconds=round(seconds, 3), device=rectifier.device, output=list(result.image.shape[:2]))
    return draw_outline(photo, result.flow, show_mesh), result.image, json.dumps(info, indent=1)


def available_devices():
    devices = ["cpu"]
    try:
        import onnxruntime
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            devices.insert(0, "cuda")
    except ImportError:
        pass
    return devices


def build():
    devices = available_devices()
    with gr.Blocks(title="imgrectifier", fill_width=True) as demo:
        gr.Markdown("# imgrectifier\nFlatten a photo of a document: page detection, dewarping, text straightening and orientation.")
        with gr.Row(equal_height=True):
            photo = gr.Image(type="numpy", label="Photo", image_mode="RGB", height=IMAGE_HEIGHT)
            outline = gr.Image(label="Detected page and mesh", interactive=False, height=IMAGE_HEIGHT)
            flat = gr.Image(label="Rectified", interactive=False, format="png", height=IMAGE_HEIGHT)
        with gr.Row():
            with gr.Column(scale=1):
                run = gr.Button("Rectify", variant="primary")
                with gr.Accordion("Options", open=False):
                    text_straightening = gr.Checkbox(True, label="Straighten text lines")
                    orientation_fix = gr.Checkbox(True, label="Turn the page upright")
                    color_correction = gr.Checkbox(False, label="Flatten illumination (scan look)")
                    refine = gr.Checkbox(True, label="Iterative mesh refinement")
                    show_mesh = gr.Checkbox(True, label="Draw the mesh on the photo")
                    size = gr.Slider(512, 3000, value=1280, step=32, label="Output long side (px)")
                    device = gr.Radio(devices, value=devices[0], label="Device")
                examples = sorted(str(path) for path in EXAMPLES.glob("*.jpg") if "_" not in path.stem) if EXAMPLES.exists() else []
                if examples:
                    gr.Examples(examples, inputs=photo)
            with gr.Column(scale=2):
                details = gr.Code(label="Details", language="json")
        inputs = [photo, text_straightening, orientation_fix, color_correction, refine, size, device, show_mesh]
        outputs = [outline, flat, details]
        run.click(rectify, inputs, outputs)
        photo.upload(rectify, inputs, outputs)
    return demo


def main():
    parser = argparse.ArgumentParser(prog="imgrectifier-demo", description="Gradio demo for imgrectifier")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public gradio link")
    args = parser.parse_args()
    warm = imgrectifier.load_image(str(EXAMPLES / "1.jpg")) if (EXAMPLES / "1.jpg").exists() else None
    if warm is not None:
        rectifier_for(available_devices()[0], True).rectify(warm)
    build().queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
