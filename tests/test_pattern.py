"""Properties of the patterns with known answers."""

import numpy as np
import pytest

from speckle import SpeckleImage


def spectrum_peak(pattern):
    """Radial frequency (cycles per pixel) with the largest mean power."""
    n = pattern.shape[0]
    power = np.abs(np.fft.fft2(pattern - pattern.mean())) ** 2
    f = np.fft.fftfreq(n)
    bins = np.rint(np.hypot(*np.meshgrid(f, f)) * n).astype(int)
    radial = np.bincount(bins.ravel(), power.ravel()) / np.bincount(bins.ravel())
    return np.argmax(radial[: n // 2]) / n


@pytest.mark.parametrize("size", [3, 4, 6, 8])
def test_speckle_size(size):
    """One black and one white speckle make a period of twice the size."""
    np.random.seed(1)
    pattern = SpeckleImage((512, 512), size).gen_pattern().astype(float)
    # The ring is 17 of the 768 frequencies of the canvas wide.
    assert spectrum_peak(pattern) == pytest.approx(1 / (2 * size), abs=9 / 768)


def test_image_size_is_width_height():
    assert SpeckleImage((60, 40), 4).gen_pattern().shape == (40, 60)


def test_grey_levels():
    im = SpeckleImage((60, 40), 4, binary_low=0.2, binary_high=0.8)
    assert set(np.unique(im.gen_pattern())) == {51, 204}


def test_physical_size():
    """25.4 mm at 100 dots per inch are 100 pixels."""
    im = SpeckleImage((1, 1), 1)
    im.set_physical_dim((25.4, 50.8), 1.27, 100)
    assert im.image_size == (100, 200)
    assert im.speckle_size == pytest.approx(5)


def test_noise_is_small():
    """Noise moves grey levels by its own size and does not wrap at 0 or 255."""
    def pattern(noise_mag):
        np.random.seed(2)
        return SpeckleImage((200, 200), 4, binary_low=0.2, binary_high=0.8,
                            noise_mag=noise_mag).gen_pattern().astype(float)
    noise = pattern(3) - pattern(None)
    assert noise.mean() == pytest.approx(0, abs=0.1)
    assert noise.std() == pytest.approx(3, rel=0.05)

    np.random.seed(2)
    clean = SpeckleImage((200, 200), 4).gen_pattern()
    np.random.seed(2)
    noisy = SpeckleImage((200, 200), 4, noise_mag=3).gen_pattern()
    assert np.array_equal(noisy > 127, clean > 127)
