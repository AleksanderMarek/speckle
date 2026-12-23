"""The code still gives the stored patterns (scripts/make_references.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_references import REFERENCE_DIR, make_references  # noqa: E402


@pytest.fixture(scope="module")
def references():
    return make_references()


@pytest.mark.parametrize(
    "name", ["binary", "gradient", "normal_map", "grey", "binary_noise"])
def test_reference(references, name):
    stored = np.asarray(Image.open(REFERENCE_DIR / f"{name}.png"))
    new = references[name]
    assert new.shape == stored.shape
    # Rounding in another FFT version may move single pixels at the threshold.
    assert np.mean(new != stored) < 1e-3
