import numpy as np

import _metrics
import fetch_data
from denoisedistill.teacher import patch_source


def test_teacher_source_patch_removes_the_profiler_and_fixes_the_timm_path():
    text = "import torch\nfrom thop import profile\nfrom timm.models.layers import trunc_normal_, DropPath\n"
    out = patch_source(text)
    assert "thop" not in out and "from timm.layers import trunc_normal_, DropPath" in out


def test_psnr_of_known_error():
    a = np.full((8, 8, 3), 100, np.uint8)
    assert abs(_metrics.psnr(a, a + 1) - 10 * np.log10(255 ** 2)) < 1e-6
    assert _metrics.psnr(a, a) > 100
    assert _metrics.ssim(a, a) == 1.0


def test_split_keeps_physical_scenes_apart():
    names = [f"{i:04d}_{(i % 10) + 1:03d}_S6_00100_00060_3200_L" for i in range(1, 161)]
    plan = fetch_data.plan(names)
    tune = {k.split("/")[1][:4] for k in plan if k.startswith("tune/")}
    train = {k.split("/")[1][:4] for k in plan if k.startswith("train/")}
    scene = lambda number: names[int(number) - 1].split("_")[1]
    assert tune and train and not tune & train
    assert {scene(n) for n in tune} <= {"009", "010"} and not ({scene(n) for n in train} & {"009", "010"})
    assert not any(k.startswith("train/") and k.endswith("clean.png") for k in plan)      # no clean training picture is ever fetched
