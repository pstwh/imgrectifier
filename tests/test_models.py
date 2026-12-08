import json
import shutil

import pytest

from imgrectifier import models


def test_bundled_models_match_manifest():
    assert models.problems(models.PACKAGE_MODELS) == []


def test_manifest_lists_every_model_the_pipeline_uses():
    pipeline = json.loads((models.PACKAGE_MODELS / "pipeline.json").read_text())
    geometry = pipeline["models"]["geometry"]
    used = {name for key, name in geometry.items() if key != "members"} | set(geometry.get("members", []))
    used |= set(pipeline["models"]["classifiers"].values()) | set(pipeline["models"].get("refiners", []))
    assert used == set(models.load_manifest()["files"])


def test_download_verifies_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("IMGRECTIFIER_MODELS_URL", models.PACKAGE_MODELS.as_uri())
    folder = models.download(tmp_path / "cache", quiet=True)
    assert models.problems(folder) == []
    assert models.download(folder, quiet=True) == folder


def test_download_rejects_a_corrupted_file(tmp_path, monkeypatch):
    mirror = tmp_path / "mirror"
    shutil.copytree(models.PACKAGE_MODELS, mirror)
    name = next(iter(models.load_manifest()["files"]))
    data = bytearray((mirror / name).read_bytes())
    data[len(data) // 2] ^= 0xFF
    (mirror / name).write_bytes(bytes(data))
    monkeypatch.setenv("IMGRECTIFIER_MODELS_URL", mirror.as_uri())
    with pytest.raises(RuntimeError, match="sha256"):
        models.download(tmp_path / "cache", quiet=True)
    assert not (tmp_path / "cache" / name).exists()


def test_resolve_prefers_explicit_folder(tmp_path):
    assert models.resolve(tmp_path) == tmp_path
