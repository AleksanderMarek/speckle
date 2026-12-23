"""Properties of the patterns with known answers."""

import numpy as np
import pytest
from PIL import Image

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


def test_no_peak_at_the_origin(monkeypatch):
    """The random phase covers the full circle, so no point adds up in phase.

    With phases of only 0 to 81 degrees the field peaks at the corners of the
    canvas, 60 standard deviations high. Normal noise stays below about 6.
    """
    fields = []
    ifft2 = np.fft.ifft2
    monkeypatch.setattr(
        np.fft, "ifft2", lambda a: fields.append(ifft2(a)) or fields[-1])
    np.random.seed(3)
    SpeckleImage((512, 512), 4).gen_pattern()
    field = np.real(fields[0])
    assert np.abs(field).max() < 8 * field.std()


def test_seed():
    def pattern(seed):
        im = SpeckleImage((60, 40), 4, noise_mag=3, seed=seed)
        return im.gen_pattern()
    assert np.array_equal(pattern(5), pattern(5))
    assert not np.array_equal(pattern(5), pattern(6))
    assert not np.array_equal(pattern(None), pattern(None))
    # The numpy seed still works, and gives the same pattern
    np.random.seed(5)
    assert np.array_equal(pattern(None), pattern(5))


def test_save(tmp_path):
    im = SpeckleImage((60, 40), 4, seed=0)
    im.set_physical_dim((10, 10), 0.5, 254)
    pattern = im.gen_pattern()
    im.im_save(tmp_path / "pattern.tiff")
    with Image.open(tmp_path / "pattern.tiff") as saved:
        assert np.array_equal(np.asarray(saved), pattern)
        # Blender scales the pattern on the specimen by this resolution
        assert saved.info["dpi"] == pytest.approx((254, 254))
    im.generate_norm_map()
    im.grad_save(tmp_path / "normals.tiff")
    with Image.open(tmp_path / "normals.tiff") as saved:
        assert np.array_equal(np.asarray(saved), im.norm_map)
