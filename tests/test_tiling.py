import numpy as np
import pytest

from denoisedistill.tiling import check, denoise_float, denoise_image, pad_to_multiple, ramp, starts, tile_boxes, to_uint8
from scene import identity, invert, picture

SIZES = [(1, 1), (1, 9), (3, 5), (7, 13), (8, 8), (17, 9), (63, 65), (64, 64), (100, 37), (255, 257), (130, 301)]


@pytest.mark.parametrize("h,w", SIZES)
def test_output_size_equals_input_size(h, w):
    img = picture(h, w)
    out = denoise_image(img, invert, tile=32, overlap=8)
    assert out.shape == img.shape and out.dtype == np.uint8


@pytest.mark.parametrize("h,w", SIZES)
def test_a_pixelwise_network_is_not_changed_by_tiling(h, w):
    img = picture(h, w).astype(np.float32) / 255
    whole = denoise_float(img, invert, tile=4096, overlap=0)
    tiled = denoise_float(img, invert, tile=24, overlap=8)
    assert np.abs(whole - tiled).max() < 1e-5
    assert np.abs(tiled - (1 - img)).max() < 1e-5


def test_boxes_cover_every_pixel_and_stay_inside():
    for h, w in [(8, 8), (64, 200), (200, 64), (203 // 8 * 8, 517 // 8 * 8), (1000, 1000)]:
        seen = np.zeros((h, w), int)
        for y0, y1, x0, x1 in tile_boxes(h, w, 256, 32):
            assert 0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w
            seen[y0:y1, x0:x1] += 1
        assert seen.min() >= 1


def test_last_tile_ends_at_the_edge_and_tiles_have_one_size():
    boxes = tile_boxes(1000, 1000, 256, 32)
    assert {(b[1] - b[0], b[3] - b[2]) for b in boxes} == {(256, 256)}
    assert max(b[1] for b in boxes) == 1000 and max(b[3] for b in boxes) == 1000
    assert starts(100, 256, 32) == [0]


def test_overlap_is_at_least_the_asked_overlap():
    s = starts(1000, 256, 64)
    assert all(b - a <= 256 - 64 for a, b in zip(s, s[1:]))


def test_feathering_is_a_smooth_ramp_with_no_jump():
    # two tiles that answer 0 and 1: the blend must rise from 0 to 1 over the overlap, in small steps
    def net(tile):
        return np.full_like(tile, 1.0 if net.calls else 0.0)
    net.calls = 0

    def counting(tile):
        out = net(tile)
        net.calls += 1
        return out
    out = denoise_float(np.zeros((8, 32, 3), np.float32), counting, tile=24, overlap=16)[0, :, 0]
    assert out[0] == 0 and out[-1] == 1
    steps = np.diff(out)
    assert (steps >= -1e-7).all() and steps.max() <= 1 / 17 + 1e-6
    assert (out[8:24] > 0).all() and (out[8:24] < 1).all()


def test_ramp_has_no_zero_weight():
    assert ramp(32, 64, 0, 8)[0] == 1.0 and ramp(32, 64, 0, 8).min() > 0
    assert ramp(32, 64, 32, 8)[0] > 0 and ramp(32, 64, 16, 8).min() > 0
    assert ramp(32, 32, 0, 8).min() == 1.0


def test_wrong_network_output_is_refused():
    with pytest.raises(ValueError, match="returned"):
        denoise_float(picture(16, 16).astype(np.float32) / 255, lambda t: t[:-1], tile=16, overlap=0)


@pytest.mark.parametrize("tile,overlap", [(30, 8), (32, 5), (32, 32), (32, -8), (0, 0)])
def test_bad_tile_settings_are_refused(tile, overlap):
    with pytest.raises(ValueError):
        check(tile, overlap)


def test_bad_pictures_are_refused():
    with pytest.raises(ValueError):
        denoise_image(np.zeros((8, 8), np.uint8), identity)
    for shape in [(8, 8, 1), (8, 8, 4)]:
        with pytest.raises(ValueError):
            denoise_image(np.zeros(shape, np.uint8), lambda tile: np.zeros(tile.shape[:2] + (3,), np.float32))
    with pytest.raises(ValueError):
        denoise_image(np.zeros((8, 8, 3), np.float32), identity)
    with pytest.raises(ValueError):
        denoise_image(np.zeros((0, 8, 3), np.uint8), identity)


def test_padding_mirrors_and_only_pads_when_needed():
    a = np.arange(5 * 5 * 3, dtype=np.float32).reshape(5, 5, 3)
    p = pad_to_multiple(a)
    assert p.shape == (8, 8, 3) and (p[:5, :5] == a).all() and (p[5, :5] == a[4]).all()
    assert pad_to_multiple(np.zeros((16, 8, 3))).shape == (16, 8, 3)


def test_identity_through_the_whole_pipeline_changes_nothing_without_dither():
    img = picture(100, 90)
    assert (denoise_image(img, identity, tile=32, overlap=8, dither=False) == img).all()


def test_dither_moves_each_value_by_at_most_one_level_and_is_repeatable():
    img = picture(64, 64)
    a = denoise_image(img, identity, tile=32, overlap=8, dither=True, seed=1)
    b = denoise_image(img, identity, tile=32, overlap=8, dither=True, seed=1)
    c = denoise_image(img, identity, tile=32, overlap=8, dither=True, seed=2)
    assert (a == b).all() and not (a == c).all()
    assert np.abs(a.astype(int) - img.astype(int)).max() <= 1


def test_dither_keeps_the_average_of_a_flat_area():
    flat = np.full((256, 256, 3), 100.5 / 255, np.float32)
    assert abs(to_uint8(flat, dither=True).mean() - 100.5) < 0.05
    assert set(np.unique(to_uint8(flat, dither=False))) <= {100, 101} and len(np.unique(to_uint8(flat, dither=False))) == 1


def test_dither_breaks_up_banding_on_a_smooth_ramp():
    ramp_ = np.tile(np.linspace(100, 110, 2000, dtype=np.float32)[None, :, None] / 255, (200, 1, 3))
    truth = ramp_[0, :, 0] * 255

    def error(q):
        return np.sqrt(np.mean((q.astype(np.float64).mean(axis=0)[:, 0] - truth) ** 2))
    assert error(to_uint8(ramp_, dither=True)) < 0.5 * error(to_uint8(ramp_, dither=False))


def test_quantising_clamps_and_survives_bad_numbers():
    x = np.array([[[-0.5, 1.5, np.nan], [np.inf, -np.inf, 0.5]]], np.float32)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # a cast of NaN to 8 bits warns, and its result is undefined
        out = to_uint8(x, dither=False)
        assert to_uint8(x, dither=True).dtype == np.uint8
    assert out.tolist() == [[[0, 255, 0], [255, 0, 128]]]
