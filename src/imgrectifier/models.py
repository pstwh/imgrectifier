import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

PACKAGE_MODELS = Path(__file__).resolve().parent / "models"
MANIFEST_NAME = "manifest.json"
PIPELINE_NAME = "pipeline.json"
CHUNK = 1 << 20


def load_manifest(folder=None):
    return json.loads((Path(folder or PACKAGE_MODELS) / MANIFEST_NAME).read_text())


def cache_root():
    configured = os.environ.get("IMGRECTIFIER_HOME")
    if configured:
        return Path(configured).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "imgrectifier"


def models_url(manifest):
    configured = os.environ.get("IMGRECTIFIER_MODELS_URL")
    if configured:
        return configured.rstrip("/")
    return f"https://raw.githubusercontent.com/{manifest['repository']}/{manifest['ref']}/{manifest['path']}"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def problems(folder, manifest=None, check_hashes=True):
    folder = Path(folder)
    manifest = manifest or load_manifest()
    found = []
    for name, entry in manifest["files"].items():
        path = folder / name
        if not path.exists():
            found.append(f"{name}: missing")
        elif path.stat().st_size != entry["bytes"]:
            found.append(f"{name}: {path.stat().st_size} bytes, expected {entry['bytes']}")
        elif check_hashes and file_sha256(path) != entry["sha256"]:
            found.append(f"{name}: sha256 mismatch")
    if not (folder / PIPELINE_NAME).exists():
        found.append(f"{PIPELINE_NAME}: missing")
    return found


def is_complete(folder, manifest=None):
    return not problems(folder, manifest, check_hashes=False)


def fetch(url, target, expected_sha256, expected_bytes, quiet=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "imgrectifier"})
    digest = hashlib.sha256()
    received = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as partial:
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                for block in iter(lambda: response.read(CHUNK), b""):
                    partial.write(block)
                    digest.update(block)
                    received += len(block)
                    if not quiet:
                        print(f"\rimgrectifier: {target.name} {received / 1e6:6.1f}/{expected_bytes / 1e6:.1f} MB", end="", file=sys.stderr)
            if not quiet:
                print(file=sys.stderr)
            if digest.hexdigest() != expected_sha256:
                raise RuntimeError(f"{target.name}: downloaded file does not match its sha256")
        except BaseException:
            Path(partial.name).unlink(missing_ok=True)
            raise
    os.replace(partial.name, target)


def download(folder=None, manifest=None, quiet=False):
    manifest = manifest or load_manifest()
    folder = Path(folder) if folder else cache_root() / manifest["version"]
    folder.mkdir(parents=True, exist_ok=True)
    base = models_url(manifest)
    for name, entry in manifest["files"].items():
        path = folder / name
        if path.exists() and path.stat().st_size == entry["bytes"]:
            continue
        fetch(f"{base}/{name}", path, entry["sha256"], entry["bytes"], quiet)
    for name in (PIPELINE_NAME, MANIFEST_NAME):
        if (PACKAGE_MODELS / name).resolve() != (folder / name).resolve():
            shutil.copyfile(PACKAGE_MODELS / name, folder / name)
    return folder


def resolve(models_dir=None, quiet=False):
    if models_dir:
        return Path(models_dir)
    configured = os.environ.get("IMGRECTIFIER_MODELS_DIR")
    if configured:
        return Path(configured).expanduser()
    manifest = load_manifest()
    if is_complete(PACKAGE_MODELS, manifest):
        return PACKAGE_MODELS
    cached = cache_root() / manifest["version"]
    if is_complete(cached, manifest):
        return cached
    return download(cached, manifest, quiet)


def model_version(folder=None):
    return load_manifest(folder)["version"]
