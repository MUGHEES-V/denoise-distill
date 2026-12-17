import numpy as np
import pytest
import torch
from PIL import Image

from denoisedistill.cli import main
from denoisedistill.export import export_onnx
from denoisedistill.student import Student
from scene import picture


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("m") / "student.onnx"
    export_onnx(Student(width=4), path, size=32)
    return path


@pytest.mark.parametrize("h,w", [(1, 1), (5, 3), (17, 9), (100, 61), (130, 131)])
def test_output_size_equals_input_size_for_odd_sizes(tmp_path, model, h, w):
    Image.fromarray(picture(h, w)).save(tmp_path / "in.png")
    assert main([str(tmp_path / "in.png"), "--model", str(model), "--out", str(tmp_path / "out.png"), "--tile", "32", "--overlap", "8"]) == 0
    out = Image.open(tmp_path / "out.png")
    assert out.size == (w, h) and out.mode == "RGB"


def test_jpeg_in_and_out_and_icc_survives(tmp_path, model):
    im = Image.fromarray(picture(40, 56))
    im.save(tmp_path / "in.jpg", icc_profile=b"profile-bytes-for-test")
    assert main([str(tmp_path / "in.jpg"), "--model", str(model), "--out", str(tmp_path / "o.jpg"), "--tile", "32", "--overlap", "8", "--no-dither"]) == 0
    assert Image.open(tmp_path / "o.jpg").size == (56, 40)
    assert Image.open(tmp_path / "o.jpg").info.get("icc_profile") == b"profile-bytes-for-test"


def test_photo_stored_on_its_side_is_turned_upright(tmp_path, model):
    im = Image.fromarray(picture(24, 40))
    exif = im.getexif(); exif[0x0112] = 6                 # rotate 90 degrees to view
    im.save(tmp_path / "in.jpg", exif=exif)
    assert main([str(tmp_path / "in.jpg"), "--model", str(model), "--out", str(tmp_path / "o.png"), "--tile", "32", "--overlap", "8"]) == 0
    assert Image.open(tmp_path / "o.png").size == (24, 40)


def test_greyscale_and_transparent_inputs_come_out_as_three_channels(tmp_path, model):
    Image.fromarray(picture(16, 16)[..., 0]).save(tmp_path / "g.png")
    Image.fromarray(np.dstack([picture(16, 16), np.full((16, 16), 255, np.uint8)])).save(tmp_path / "a.png")
    for name in ("g", "a"):
        assert main([str(tmp_path / f"{name}.png"), "--model", str(model), "--out", str(tmp_path / f"{name}o.png"), "--tile", "32", "--overlap", "8"]) == 0
        assert Image.open(tmp_path / f"{name}o.png").mode == "RGB"


def test_refusals_exit_with_code_2(tmp_path, model, capsys):
    Image.fromarray(picture(16, 16)).save(tmp_path / "in.png")
    base = [str(tmp_path / "in.png"), "--model", str(model), "--out", str(tmp_path / "o.png")]
    assert main([str(tmp_path / "missing.png"), "--model", str(model), "--out", str(tmp_path / "o.png")]) == 2
    assert main([base[0], "--model", str(tmp_path / "none.onnx"), "--out", base[-1]]) == 2
    assert main(base + ["--tile", "30"]) == 2
    assert main(base + ["--overlap", "512"]) == 2
    assert main([]) == 2
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    assert main([str(tmp_path / "bad.png"), "--model", str(model), "--out", base[-1]]) == 2
    assert not (tmp_path / "o.png").exists()


def test_same_input_gives_same_output(tmp_path, model):
    Image.fromarray(picture(40, 40)).save(tmp_path / "in.png")
    for name in ("a", "b"):
        main([str(tmp_path / "in.png"), "--model", str(model), "--out", str(tmp_path / f"{name}.png"), "--tile", "32", "--overlap", "8"])
    assert (np.asarray(Image.open(tmp_path / "a.png")) == np.asarray(Image.open(tmp_path / "b.png"))).all()


def test_dither_is_on_by_default_and_can_be_turned_off(tmp_path, model):
    Image.fromarray(np.full((48, 48, 3), 100, np.uint8)).save(tmp_path / "in.png")
    base = [str(tmp_path / "in.png"), "--model", str(model), "--tile", "32", "--overlap", "8"]
    main(base + ["--out", str(tmp_path / "d.png")]); main(base + ["--out", str(tmp_path / "n.png"), "--no-dither"])
    d, n = (np.asarray(Image.open(tmp_path / f"{x}.png")).astype(int) for x in "dn")
    assert (d != n).any() and np.abs(d - n).max() <= 1
