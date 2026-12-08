import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from . import __version__
from .models import model_version
from .pipeline import Rectifier

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect(inputs):
    paths = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            paths += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.exists():
            paths.append(path)
        else:
            raise FileNotFoundError(f"{path} does not exist")
    return paths


def target_for(path, output, many):
    if output is None:
        return path.with_name(f"{path.stem}_rectified.jpg")
    output = Path(output)
    if many or output.is_dir() or output.suffix == "":
        output.mkdir(parents=True, exist_ok=True)
        return output / f"{path.stem}_rectified.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def build_parser():
    parser = argparse.ArgumentParser(prog="imgrectifier", description="Flatten photos of documents")
    parser.add_argument("inputs", nargs="+", help="image files or folders")
    parser.add_argument("-o", "--output", help="output file (single input) or folder; default: <name>_rectified.jpg next to the input")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--size", type=int, default=None, help="long side of the output in pixels (default 1280)")
    parser.add_argument("--no-text", action="store_true", help="skip text straightening")
    parser.add_argument("--no-orientation", action="store_true", help="do not turn the page upright")
    parser.add_argument("--no-refine", action="store_true", help="skip the iterative mesh refinement")
    parser.add_argument("--color", action="store_true", help="flatten illumination and whiten the paper")
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality")
    parser.add_argument("--threads", type=int, default=None, help="onnxruntime intra-op threads")
    parser.add_argument("--low-memory", action="store_true", help="keep one model in memory at a time")
    parser.add_argument("--models-dir", default=None, help="folder with pipeline.json and the onnx models (default: bundled or downloaded)")
    parser.add_argument("--info", action="store_true", help="print per-image details as JSON lines")
    parser.add_argument("--version", action="version", version=f"imgrectifier {__version__} (models {model_version()})")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        paths = collect(args.inputs)
    except FileNotFoundError as error:
        parser.error(str(error))
    if not paths:
        parser.error("no images found")
    started = time.perf_counter()
    rectifier = Rectifier(device=args.device, low_memory=args.low_memory, threads=args.threads, models_dir=args.models_dir,
                           refine=not args.no_refine)
    many = len(paths) > 1
    results = rectifier.rectify_many(paths, output_size=args.size, text_straightening=not args.no_text,
                                     color_correction=args.color, orientation_fix=not args.no_orientation)
    for path, result in zip(paths, results):
        target = target_for(path, args.output, many)
        parameters = [cv2.IMWRITE_JPEG_QUALITY, args.quality] if target.suffix.lower() in (".jpg", ".jpeg") else []
        cv2.imwrite(str(target), cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR), parameters)
        if args.info:
            print(json.dumps({"input": str(path), "output": str(target), **result.info}))
        else:
            print(f"{path} -> {target}")
    print(f"{len(paths)} image(s) in {time.perf_counter() - started:.1f}s on {rectifier.device}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
