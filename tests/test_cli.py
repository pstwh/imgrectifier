import json

from PIL import Image

from imgrectifier.cli import main


def test_cli_writes_output(example_path, tmp_path, capsys):
    target = tmp_path / "flat.jpg"
    assert main([str(example_path), "-o", str(target), "--device", "cpu", "--size", "800", "--info"]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["output"] == str(target)
    assert max(Image.open(target).size) == 800


def test_cli_folder_output(example_path, tmp_path):
    folder = tmp_path / "out"
    assert main([str(example_path), str(example_path), "-o", str(folder), "--device", "cpu", "--no-text"]) == 0
    assert (folder / "1_rectified.jpg").exists()
