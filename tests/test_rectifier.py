import numpy as np
import pytest
from PIL import Image

import imgrectifier


def test_result_shapes(result):
    height, width = result.image.shape[:2]
    assert result.image.dtype == np.uint8 and result.image.shape[2] == 3
    assert max(height, width) == 1280
    assert result.flow.shape[0] == 2
    assert result.inside.dtype == bool
    assert result.orientation in (0, 1, 2, 3)


def test_page_is_found(result):
    corners = np.array(result.info["corners"])
    assert corners.min() > -0.05 and corners.max() < 1.05
    assert result.inside.mean() > 0.95


def test_flow_stays_inside_the_photo(result):
    assert np.isfinite(result.flow).all()
    assert ((result.flow >= -0.05) & (result.flow <= 1.05)).mean() > 0.99


@pytest.mark.parametrize("kind", ["array", "bytes", "pil"])
def test_input_types_agree(rectifier, example_path, result, kind):
    if kind == "array":
        source = imgrectifier.load_image(example_path)
    elif kind == "bytes":
        source = example_path.read_bytes()
    else:
        source = Image.open(example_path)
    other = rectifier.rectify(source)
    assert other.image.shape == result.image.shape
    assert np.abs(other.flow - result.flow).max() < 1e-4


def test_output_size_and_switches(rectifier, example_path):
    small = rectifier.rectify(example_path, output_size=640, text_straightening=False, orientation_fix=False)
    assert max(small.image.shape[:2]) == 640
    assert small.orientation == 0
    assert "text" not in small.info


def test_save_and_pil(result, tmp_path):
    path = result.save(tmp_path / "page.png")
    assert Image.open(path).size == (result.image.shape[1], result.image.shape[0])
    assert result.to_pil().size == (result.image.shape[1], result.image.shape[0])


def test_rectify_many_matches_rectify(rectifier, example_path, result):
    outputs = list(rectifier.rectify_many([example_path, example_path]))
    assert len(outputs) == 2
    for output in outputs:
        assert np.abs(output.flow - result.flow).max() < 1e-4
