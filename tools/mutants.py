"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ('tiling.py', 'return out + [n - tile]', 'return out', 'the last tile is not moved back to the edge'),
    ('tiling.py', 'ph, pw = -h % multiple, -w % multiple', 'ph, pw = -h % multiple, -h % multiple', 'the width is padded by the height\'s amount'),
    ('tiling.py', 'mode="symmetric"', 'mode="constant"', 'padding is black instead of a mirror'),
    ('tiling.py', 'ramp_up = (np.arange(overlap, dtype=np.float32) + 1.0) / (overlap + 1.0)', 'ramp_up = np.arange(overlap, dtype=np.float32) / overlap', 'a tile has weight zero at its edge'),
    ('tiling.py', 'weight[:k] = ramp_up[:k]', 'pass', 'no feathering on the left and top'),
    ('tiling.py', 'weight[length - k:] = np.minimum(weight[length - k:], ramp_up[::-1][overlap - k:])', 'pass', 'no feathering on the right and bottom'),
    ('tiling.py', 'return (total / weights)[:h, :w]', 'return total[:h, :w]', 'the blend is not divided by the weights'),
    ('tiling.py', 'return (total / weights)[:h, :w]', 'return (total / weights)', 'the padding is not cut off'),
    ('tiling.py', 'total[y0:y1, x0:x1] += out * win', 'total[y0:y1, x0:x1] = out * win', 'a later tile overwrites an earlier one'),
    ('tiling.py', 'weights[y0:y1, x0:x1] += win', 'weights[y0:y1, x0:x1] = win', 'weights are not summed'),
    ('tiling.py', 'if out.shape != (y1 - y0, x1 - x0, 3):', 'if False:', 'a network that returns the wrong shape is let through'),
    ('tiling.py', 'return np.clip(np.rint(v), 0, 255).astype(np.uint8)', 'return np.clip(np.floor(v), 0, 255).astype(np.uint8)', 'rounding down instead of to nearest'),
    ('tiling.py', 'v = v + (rng.random(v.shape, dtype=np.float32) - rng.random(v.shape, dtype=np.float32))', 'v = v + rng.random(v.shape, dtype=np.float32)', 'dither noise is not centred'),
    ('tiling.py', 'rng = np.random.default_rng(seed)', 'rng = np.random.default_rng(0)', 'the dither seed is ignored'),
    ('tiling.py', 'v = np.clip(np.nan_to_num(x, nan=0.0), 0.0, 1.0) * 255.0', 'v = np.clip(x, 0.0, 1.0) * 255.0', 'not-a-number values reach the 8-bit picture'),
    ('tiling.py', 'if tile % DIVISOR or tile <= 0:', 'if tile <= 0:', 'a tile that is not a multiple of 8 is let through'),
    ('tiling.py', 'if overlap % DIVISOR or not 0 <= overlap < tile:', 'if not 0 <= overlap < tile:', 'an overlap that is not a multiple of 8 is let through'),
    ('tiling.py', 'not 0 <= overlap < tile', 'not 0 <= overlap <= tile', 'an overlap as big as the tile is let through'),
    ('tiling.py', 'if img.dtype != np.uint8:', 'if False:', 'a float picture is taken for an 8-bit one'),
    ('tiling.py', 'if img.ndim != 3 or img.shape[2] != 3', 'if img.ndim != 3', 'a picture with one channel is let through'),
    ('student.py', 'return x - self.out(h)', 'return self.out(h)', 'the global residual is gone'),
    ('student.py', 'return x - self.out(h)', 'return x + self.out(h)', 'the predicted noise is added instead of subtracted'),
    ('student.py', 'torch.cat([self.up[i](h), skips[i]], dim=1)', 'torch.cat([self.up[i](h), torch.zeros_like(skips[i])], dim=1)', 'the skip connections carry nothing'),
    ('losses.py', 'torch.sqrt((a - b) ** 2 + EPS ** 2)', 'torch.sqrt((a - b) ** 2)', 'Charbonnier without its small constant'),
    ('losses.py', 'GRADIENT_WEIGHT = 0.1', 'GRADIENT_WEIGHT = 0.2', 'the gradient term has twice the weight'),
    ('losses.py', 'if gradient_weight > 0:', 'if False:', 'the gradient term is ignored'),
    ('losses.py', 'x[..., :, 1:] - x[..., :, :-1]', 'x[..., :, 1:] + x[..., :, :-1]', 'a gradient is a sum'),
    ('losses.py', 'x[..., 1:, :] - x[..., :-1, :]', 'x[..., 1:, :] - x[..., 1:, :]', 'the vertical gradient is always zero'),
    ('losses.py', '(charbonnier(sx, tx) + charbonnier(sy, ty)) / 2', '(charbonnier(sx, tx) + charbonnier(sy, ty))', 'the two gradient terms are added, not averaged'),
    ('cli.py', 'return 2 if e.code not in (0, None) else 0', 'return 0', 'a bad command line looks like success'),
    ('cli.py', 'ImageOps.exif_transpose(im)', 'im', 'a photo stored on its side stays there'),
    ('cli.py', '.convert("RGB")', '', 'a grey or transparent picture is not turned into three channels'),
    ('cli.py', 'icc_profile=icc', 'icc_profile=None', 'the colour profile is dropped'),
    ('cli.py', 'if not Path(args.photo).is_file() or not Path(args.model).is_file():', 'if not Path(args.photo).is_file():', 'a missing model file is not reported'),
    ('cli.py', 'dither=not args.no_dither', 'dither=False', 'the dither setting is ignored'),
    ('cli.py', 'except (ValueError, OSError) as e:', 'except ValueError as e:', 'a file that is not a picture crashes'),
    ('infer.py', 'rgb.transpose(2, 0, 1)[None]', 'rgb.transpose(2, 1, 0)[None]', 'rows and columns are swapped'),
    ('infer.py', 'y[0].transpose(1, 2, 0)', 'y[0].transpose(2, 1, 0)', 'the answer is turned the wrong way'),
    ('export.py', 'dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}', 'dynamic_axes=None', 'the exported model takes one size only'),
    ('export.py', 'model.load_state_dict(state["student"])', 'pass', 'a checkpoint is loaded without its weights'),
    ('teacher.py', 'text = text.replace("from thop import profile", "")', 'pass', 'the profiler import is left in'),
    ('teacher.py', 'return text.replace("from timm.models.layers import", "from timm.layers import")', 'return text', 'the old timm path is left in'),
]


def run_tests(package_parent: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(ROOT / "tests"), str(ROOT / "tools")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"),
                           "--rootdir", str(package_parent), "-c", os.devnull],
                          cwd=package_parent, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "denoisedistill", clean / "denoisedistill", ignore=shutil.ignore_patterns("__pycache__"))
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean / "denoisedistill", work / "denoisedistill", ignore=shutil.ignore_patterns("__pycache__"))
            path = work / "denoisedistill" / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
