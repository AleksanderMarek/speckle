"""Write the reference patterns in tests/reference from the present code.

Run it only when the output is meant to change, and say why in the commit.
Name the references to rewrite, or give none for all:

    python scripts/make_references.py [name ...]
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from speckle import SpeckleImage

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "tests" / "reference"


def make_references():
    """Return the reference arrays by name. The seed is that of numpy."""
    out = {}

    np.random.seed(0)
    im = SpeckleImage((200, 150), 4)
    out["binary"] = im.gen_pattern()
    im.pattern_gradient()
    out["gradient"] = im.gradient * 255
    im.generate_norm_map(binary_map=im.gradient)
    out["normal_map"] = im.norm_map

    np.random.seed(0)
    im = SpeckleImage((200, 150), 4, binary_low=0.1, binary_high=0.7,
                      bin_threshold=0.55)
    out["grey"] = im.gen_pattern()

    np.random.seed(0)
    im = SpeckleImage((200, 150), 4, noise_mag=3)
    out["binary_noise"] = im.gen_pattern()
    return out


if __name__ == "__main__":
    references = make_references()
    for name in sys.argv[1:] or references:
        Image.fromarray(references[name]).save(REFERENCE_DIR / f"{name}.png")
        print(name, references[name].shape)
