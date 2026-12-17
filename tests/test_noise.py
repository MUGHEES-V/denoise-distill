import numpy as np

import _noise
from scene import picture


def test_noise_is_repeatable_and_keeps_size_and_type():
    img = picture(40, 50)
    a, b = _noise.add_noise(img, seed=3), _noise.add_noise(img, seed=3)
    assert a.shape == img.shape and a.dtype == np.uint8 and (a == b).all()
    assert not (a == _noise.add_noise(img, seed=4)).all()


def test_fewer_photons_means_more_noise_and_the_mean_is_kept():
    flat = np.full((128, 128, 3), 120, np.uint8)
    loud, quiet = _noise.add_noise(flat, peak=30, jpeg=0), _noise.add_noise(flat, peak=3000, jpeg=0)
    assert loud.std() > 2 * quiet.std()
    assert abs(quiet.mean() - 120) < 1.5 and 120 - 10 < loud.mean() < 120


def test_srgb_round_trip():
    x = np.linspace(0, 1, 101)
    assert np.abs(_noise.to_srgb(_noise.to_linear(x)) - x).max() < 1e-9
