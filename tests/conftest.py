from pathlib import Path

import pytest

import imgrectifier

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="session")
def example_path():
    return EXAMPLES / "1.jpg"


@pytest.fixture(scope="session")
def rectifier():
    return imgrectifier.Rectifier(device="cpu")


@pytest.fixture(scope="session")
def result(rectifier, example_path):
    return rectifier.rectify(example_path)
