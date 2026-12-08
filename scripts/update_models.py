import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "src" / "imgrectifier" / "models"
PYPROJECT = ROOT / "pyproject.toml"
REPOSITORY = "pstwh/imgrectifier"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version():
    for line in PYPROJECT.read_text().splitlines():
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("version not found in pyproject.toml")


def referenced_models(pipeline):
    models = pipeline["models"]
    names = [name for key, name in models["geometry"].items() if key != "members"]
    names += models["geometry"].get("members", [])
    names += list(models["classifiers"].values())
    names += models.get("refiners", [])
    return sorted(set(names))


def main():
    parser = argparse.ArgumentParser(description="Copy a new model set into the package and rewrite models/manifest.json")
    parser.add_argument("--source", type=Path, default=None, help="folder with pipeline.json and the onnx files (default: keep the current files)")
    parser.add_argument("--version", required=True, help="model set version, e.g. 0.0.2")
    parser.add_argument("--ref", default=None, help="git ref the files are downloaded from (default: v<package version>)")
    parser.add_argument("--sources", type=Path, default=None, help="optional JSON mapping file names to their training checkpoints")
    args = parser.parse_args()
    previous = json.loads((MODELS / "manifest.json").read_text()) if (MODELS / "manifest.json").exists() else {"files": {}}
    if args.source is not None:
        pipeline = json.loads((args.source / "pipeline.json").read_text())
        for stale in MODELS.glob("*.onnx"):
            stale.unlink()
        shutil.copyfile(args.source / "pipeline.json", MODELS / "pipeline.json")
        for name in referenced_models(pipeline):
            shutil.copyfile(args.source / name, MODELS / name)
    pipeline = json.loads((MODELS / "pipeline.json").read_text())
    sources = json.loads(args.sources.read_text()) if args.sources else {}
    files = {}
    for name in referenced_models(pipeline):
        path = MODELS / name
        entry = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
        source = sources.get(name) or previous["files"].get(name, {}).get("source")
        if source:
            entry["source"] = source
        files[name] = entry
    manifest = {
        "version": args.version,
        "repository": REPOSITORY,
        "ref": args.ref or f"v{package_version()}",
        "path": "src/imgrectifier/models",
        "files": files,
    }
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total = sum(entry["bytes"] for entry in files.values())
    print(f"{len(files)} models, {total / 1e6:.1f} MB, version {manifest['version']}, ref {manifest['ref']}")


if __name__ == "__main__":
    main()
