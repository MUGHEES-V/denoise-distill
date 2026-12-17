# denoise-distill

Teach a small convolution-only network to denoise photos like a large one, with no clean training pictures, so that it runs on a processor.

![Two real noisy SIDD blocks, then the teacher's answer, the student's answer and the clean block](media/sidd.jpg)

The large network (SCUNet, 17.9 million parameters) denoises noisy crops. A 2.0 million parameter network of plain
convolutions is trained to copy its answers, and the clean pictures are never read. On real smartphone noise it ends 0.16 dB
behind the teacher, 5.0 dB ahead of non-local means (a baseline tuned on easier noise, so that margin is probably too
large), and 29 times faster on a 1920 x 1080 photo. A command line runs it on a photo of any size in
overlapping, feathered tiles, and dithers before the 8-bit output. **It copies the teacher well on the kind of noise it
was taught with, and badly on other noise.** That is the main limit, and it is below.

## Results

All figures come from one held-out run on 17 December 2026, made after the settings were frozen. The marks were written
first, in [PROTOCOL.md](PROTOCOL.md). Two of them (4 and 5) were reworked after a rehearsal, before the run, and the protocol says
why. **As first written, five of the seven were met and two were missed; as reworked, all seven were met.** Both columns are below.
The reworked mark 4 was set on six other photos, not the eight in the run. The reworked mark 5 uses the same made-up ramps,
with the same seed, that the rehearsal had already shown, so its result was known before the run: read it as a description
of what dither does, not as a test passed.

**Against clean pictures.** The 1280 validation blocks of SIDD, 256 x 256 pixels, smartphone sRGB, noisy and clean. The
students and the teacher never saw a clean picture of the training frames. PSNR is the mean over blocks; every row is rounded to 8 bits without dither except where it says so.

| Method | PSNR against clean | SSIM against clean | PSNR against teacher | SSIM against teacher |
|---|---|---|---|---|
| Noisy input | 23.66 | 0.3281 | - | - |
| Non-local means, strength 15 | 29.90 | 0.6844 | 31.00 | 0.6820 |
| Teacher (SCUNet) | 35.10 | 0.8600 | - | - |
| Student | 34.94 | 0.8606 | 44.52 | 0.9855 |
| Student, with dither | 34.88 | 0.8593 | 44.08 | 0.9830 |
| Student, no gradient term | 34.94 | 0.8606 | 44.38 | 0.9850 |
| Student, no gradient term, with dither | 34.88 | 0.8593 | 43.95 | 0.9825 |

Teacher minus student, per block: 0.16 dB, standard error 0.02; the student is ahead on 396 of 1280 blocks. Student minus
non-local means: 5.04 dB, ahead on 1216 of 1280. The "against teacher" columns say how closely the student copies. They do not say how good the picture looks.

**The gradient term did nothing measurable here.** With it or without it the student scores 34.94 dB against clean (a
difference of 0.000 dB, standard error 0.003). Against the teacher the term gains 0.14 dB (44.52 against 44.38). I kept it
because the protocol fixed it first, not because this run shows it matters.

**Speed on a processor.** ONNX Runtime 1.32 on an AMD processor, a 1920 x 1080 photo, tiles of 512 with overlap 64, median of 3
runs after a warm-up (the single-thread teacher run is one timed run, no warm-up). The PC was in use by other jobs, so read these as rough.

| | Student | Teacher | Ratio |
|---|---|---|---|
| 8 threads | 2.03 s | 59.1 s | 29 times |
| 1 thread | 4.31 s | 74.1 s | 17 times |
| Parameters | 2,012,675 | 17,946,072 | 8.9 times |
| File | 8.1 MB (ONNX) | 72.0 MB (weights) | 8.9 times |

The teacher is timed through ONNX Runtime too, exported at a fixed 512 x 512 input. Nothing was timed on a graphics card,
and no photo larger than 1920 x 1080 was timed.

**No seams.** Eight credited photos, a 1280 x 1280 piece of each with added noise. The student's float output in one pass
against the tiled output, in levels of 8 bits (0 to 255):

| Photo | Mean difference | 99.9th percentile | Largest single value |
|---|---|---|---|
| `room-a` | 0.0184 | 0.60 | 2.86 |
| `room-b` | 0.0211 | 0.71 | 2.72 |
| `room-c` | 0.0159 | 0.77 | 4.16 |
| `room-d` | 0.0154 | 0.48 | 1.95 |
| `room-e` | 0.0216 | 0.72 | 2.17 |
| `room-f` | 0.0252 | 0.81 | 3.28 |
| `frame-a` | 0.0208 | 0.61 | 2.78 |
| `house-a` | 0.0254 | 0.80 | 2.41 |

The reworked mark is on the mean and the 99.9th percentile. The largest single values reach 4.16 levels, and 7 of the 8 photos
have one above 2.0, which is what the mark as first written (largest value at most 2.0) required, so that version is missed. I did not look at where those values sit in the picture.

**Dither against banding.** A dark ramp from level 40 to 52, with noise at several strengths, through the student and then
quantised. The score is the root mean square over columns of the row-average of (quantised minus float); a staircase shows
as about 0.3.

| Noise on the ramp (photons at white) | Noise left after the student (levels) | Score without dither | With dither |
|---|---|---|---|
| none | 0.14 | 0.257 | 0.022 |
| 6400 | 0.16 | 0.218 | 0.022 |
| 1600 | 0.22 | 0.169 | 0.022 |
| 400 | 0.51 | 0.054 | 0.022 |
| 100 | 1.37 | 0.013 | 0.022 |

Where the student leaves a smooth result, rounding makes a staircase and dither removes it. Where the student leaves
a little noise (400 photons and fewer) there is no staircase and dither only adds a small amount of noise. Dither costs 0.06 dB on the validation blocks (34.94 to 34.88).

| Mark, set before the run | As reworked | As first written |
|---|---|---|
| 0. The teacher beats the noisy input by 1.0 dB | met, 11.44 dB | same |
| 1. Student at most 1.0 dB below the teacher | met, 0.16 dB | same |
| 2. Student 0.5 dB above non-local means, and higher SSIM | met, 5.04 dB, SSIM +0.1762 | same |
| 3. At least 10 times faster, 8 threads | met, 29 times | same |
| 4. Seams | met: 99.9th percentile at most 2.0 levels and mean at most 0.05; 0.81 and 0.025 at worst | **missed**: largest value at most 2.0; 4.16, over on 7 of 8 photos |
| 5. Dither against banding | met: on every ramp with a staircase, at least 3 times lower; 3 ramps, 7.5 to 11.4 times | **missed**: on the single 100-photon ramp, 0.013 without dither and 0.022 with |
| 6. Output size equals input size, 12 of 12 sizes and 3 of 3 command line runs | met | same |

## Where it falls short

**The student does not generalise to other noise.** After the held-out run I checked it on the eight credited photos with
synthetic noise (independent Poisson and Gaussian noise in each colour channel in linear light, then JPEG), and on the photos with
no noise at all. PSNR against the photo itself, mean over the eight (SSIM in brackets). This was not in the protocol; the
script is `tools/shift.py` and the file `results/shift.json`.

| Noise added to the photo (photons at white) | Input | Non-local means | Teacher | Student | Photos where the student beats the input |
|---|---|---|---|---|---|
| none (the photo itself) | the photo | 27.99 (0.729) | 36.10 (0.928) | 30.78 (0.843) | 0 of 8 |
| 100 | 26.06 (0.605) | 26.20 (0.631) | 32.66 (0.873) | 29.16 (0.798) | 7 of 8 |
| 400 | 32.48 (0.829) | 27.86 (0.717) | 35.23 (0.916) | 30.43 (0.832) | 1 of 8 |
| 1600 | 37.25 (0.940) | 27.94 (0.728) | 35.96 (0.925) | 30.68 (0.843) | 0 of 8 |

On the photo with no noise, the student changes the picture (30.8 dB against the photo) where the teacher changes it much less
(36.1 dB). The student's score stays between 29 and 31 dB however little noise there is, so it is removing detail, not just noise.
It was taught on 76 noisy frames of eight SIDD scenes, from five phones, all with noise that has been through
a phone's own image processing, and it never saw a sharp low-noise photo. That is my guess at the cause; I did not test it. The teacher was trained on a broad made-up degradation and copes better. So "0.16 dB behind the teacher" is a statement about SIDD noise only.

![Interiors with synthetic noise: noisy, teacher, student. The student leaves more noise and blotches in the walls](media/denoise.jpg)

**Fine texture is smoothed, and colour can drift.** The failure picture: wood grain (top) and glazed tile speckle (bottom),
before noise, with noise, the teacher's answer and the student's. Both networks smooth the texture; the student also lowers the contrast of the dark tile pattern
and makes the picture duller.

![The grain of rough-sawn wood and the speckle of tiles, before noise, noisy, teacher, student; the student loses the speckle and the contrast of the dark pattern](media/texture.jpg)

**The student's worst real block.** In the lower row of the first picture, block 39 of the validation set, the student leaves faint
low-frequency colour blotches in a flat pink area that the teacher removes (33.4 dB against 35.7).

**The margin over non-local means is probably too large.** I chose its strength (15) on tuning crops at 29.3 dB noisy, and
tested it on blocks at 23.7 dB noisy, where a stronger setting would do better. The best value was also next to the top of
the grid (20 was almost as good), so a wider search might have found a stronger one on the tuning side too. The 5.0 dB lead
is against a baseline that was tuned for easier noise.

**What the numbers do not show.** The test blocks are 256 x 256 pieces. The tiling is tested for seams on photos with synthetic noise, not on full-size real
SIDD frames. The ten SIDD scenes are the same in training and test, so this is held out by instance at best, not by scene. That the validation blocks come from instances that no training frame comes from is my inference (the 40 instances missing from the Medium set, and the NTIRE 2019 report's 40 validation images); I could not confirm it, and one template-matching check I tried was inconclusive. The teacher's authors did not train on SIDD as far as I know, and I could
not check. The banding test is one synthetic ramp with one noise seed, and it is the same ramp in the rehearsal as in the run.
No quality figure for how a photo looks to a person was measured; PSNR and SSIM against a clean block, and a few pictures I looked at, are all there is.

## Use

The trained student (8.1 MB) is not in this repo or its releases. It was trained to copy the teacher's answers, and the
teacher's weights state no licence, so I have not published it. To make it, train it yourself (about 25 minutes on a
graphics card once the data and targets are made):

```
pip install -e ".[train]"
python tools/fetch_teacher.py --out weights
python tools/fetch_data.py --out data
python tools/make_targets.py --frames data --weights weights --out data/pairs
python tools/train.py --pairs data/pairs --out runs/main
python tools/export_student.py --run runs/main --out student.onnx

denoise-distill photo.jpg --model student.onnx --out clean.png
```

`--tile` (default 512) and `--overlap` (default 64) are multiples of 8, `--threads` sets the processor threads, `--no-dither`
rounds without dither. The output is always the same size as the input; a photo stored on its side is turned upright first, a grey or transparent picture comes out as three channels, and the colour profile is kept. The command line needs only NumPy, Pillow and ONNX Runtime. A bad file or setting exits with code 2.

```python
from denoisedistill.infer import OnnxDenoiser
from denoisedistill.tiling import denoise_image

clean = denoise_image(photo, OnnxDenoiser("student.onnx", threads=8))      # photo: uint8 (h, w, 3)
```

## How it works

1. **Teacher** (`teacher.py`). SCUNet, the real-image colour model, frozen. Its authors' network code is fetched, with two
   imports replaced at load time (an unused profiler and an old timm path).
2. **Targets** (`tools/make_targets.py`). The teacher runs once over 10,000 random 256 x 256 crops of 76 noisy SIDD frames. Running it at every step would have cost about two hours. Both students were taught from these pairs, with a flip and a quarter turn applied to a pair together.
3. **Student** (`student.py`). A UNet of plain convolutions, three halvings, widths 32 to 256, that predicts the noise and subtracts it (a global residual).
4. **Loss** (`losses.py`). Charbonnier on pixels plus 0.1 times Charbonnier on the image gradients. Adam, 30,000 steps of 16 crops, learning rate 2e-4 falling by cosine.
5. **Tiling** (`tiling.py`). The photo is mirrored out to a multiple of 8, cut into overlapping tiles of 512 whose last tile is moved back to the edge, and
   blended with weights that rise over the overlap only where another tile lies under the edge. The result is cut back to the input size.
6. **Dither** (`tiling.py`). Triangular noise of one level is added before rounding to 8 bits, from a fixed seed, so a result can be repeated.

## Tests

```
pip install -e ".[dev]"
python -m pytest
python tools/mutants.py      # breaks the code in 42 ways and checks that the tests notice each one
```

The tests use drawn pictures and a tiny stand-in student, so they need no download, no photo and no graphics card. They cover odd sizes down to 1 x 1, the tiling against a network that acts on each pixel alone, the feathering, the dither, the global residual, the loss, the ONNX file against PyTorch, and the command line's refusals.

To repeat the measurements: `tools/fetch_*.py`, `make_targets.py`, `train.py` (once with `--gradient-weight 0` for the ablation), `tune.py`, `export_teacher.py`, `evaluate.py`, `shift.py`, `demo.py` and `tables.py`. The scripts take their folders as arguments.

## What was run, December 2026

- 70 tests, and 42 of 42 deliberate mistakes caught, on Windows with Python 3.12, and the same on GitHub's Linux machines
  with Python 3.11 and 3.13 ([run 50091238360](https://github.com/MUGHEES-V/denoise-distill/actions/runs/50091238360),
  17 December 2026).
- Training: 10,000 teacher targets, then two students of 30,000 steps (about 25 minutes each).
- Tuning on 72 crops of 9 frames from two SIDD scenes that no training frame comes from (`results/tuning.json`).
- A rehearsal of the evaluation script on the tuning crops and six other photos. It led to two changed marks. The file
  `results/rehearsal.json` is a second rehearsal, run after the marks were changed (with the five ramps); the first one's
  file was overwritten.
- The held-out run, once (`results/heldout.json`). Then `tools/shift.py` and the pictures.

Not run: no timing on a graphics card, no photo larger than 1920 x 1080, no full SIDD frames, no other student size, no second seed, no person's rating of the pictures. The command line was run on photos in the tests and in the evaluation, and once by hand on `media/denoise.jpg`.

## Where this comes from

I worked on photo denoising for a property-media platform. This is a rebuild written from scratch on public data. It has no code, pictures or figures from that work.

## Credits

- Teacher: SCUNet, Zhang, Zhang, Gu, Zhang, Wei, Xu and Timofte, "Practical Blind Image Denoising via Swin-Conv-UNet and Data Synthesis" ([code](https://github.com/cszn/SCUNet), Apache 2.0). The weights are the authors' `scunet_color_real_psnr.pth` from the [KAIR release v1.0](https://github.com/cszn/KAIR/releases/tag/v1.0) (KAIR is MIT). No licence is stated for the weights themselves. I fetch them from a [copy on Hugging Face](https://huggingface.co/deepinv/scunet) whose size (71,982,841 bytes) matches the release asset and whose file is identical to a second copy.
- Data: SIDD, Abdelhamed, Lin and Brown, "A High-Quality Denoising Dataset for Smartphone Cameras", CVPR 2018 ([page](https://abdokamel.github.io/sidd/), which states the dataset is under the MIT licence). I fetch all of it, the 1280 validation blocks included, from a [public copy on Hugging Face](https://huggingface.co/datasets/cdtrejo/sidd-medium-lmdb) that has no dataset card, pinned to one revision and checked file by file against `tools/data_manifest.json`; I could not confirm where the copy comes from. The two blocks in `media/sidd.jpg` are SIDD pixels, shown under that licence.
- Photos, from Wikimedia Commons, full list with SHA-256 in [tools/photos.json](tools/photos.json):
  [Interior, Duncan House (room-a)](https://commons.wikimedia.org/wiki/File%3AInterior%2C_Duncan_House%2C_Polymath_Park%2C_Acme%2C_PA_-_53005322727.jpg),
  [room-c](https://commons.wikimedia.org/wiki/File%3AInterior%2C_Duncan_House%2C_Polymath_Park%2C_Acme%2C_PA_-_53005320247.jpg) and
  [room-f](https://commons.wikimedia.org/wiki/File%3AInterior%2C_Duncan_House%2C_Polymath_Park%2C_Acme%2C_PA_-_53006287455.jpg),
  [Kitchen, Paul Schweiker House (frame-a)](https://commons.wikimedia.org/wiki/File%3AKitchen%2C_Paul_Schweiker_House_and_Studio%2C_Meacham_Road%2C_Schaumburg%2C_IL.jpg),
  [room-b](https://commons.wikimedia.org/wiki/File%3AKitchen%2C_Paul_Schweiker_House_and_Studio%2C_Meacham_Road%2C_Schaumburg%2C_IL_-_54209425242.jpg) and
  [room-e](https://commons.wikimedia.org/wiki/File%3AKitchen%2C_Paul_Schweiker_House_and_Studio%2C_Meacham_Road%2C_Schaumburg%2C_IL_-_54210574604.jpg),
  and [Camp-Schweller House (house-a)](https://commons.wikimedia.org/wiki/File%3ACamp-Schweller_House%2C_Main_Street%2C_Wellington%2C_OH_-_54431365212.jpg), all by w_lemay, CC BY-SA 2.0;
  [Sustainable Kitchen (room-d)](https://commons.wikimedia.org/wiki/File%3ASustainable_Kitchen_-_Flickr_-_Jeremy_Levine_Design.jpg) by Jeremy Levine, CC BY 2.0.
  `media/denoise.jpg` and `media/texture.jpg` are changed from these photos (resized, with added noise, then cropped and passed through the networks) and are under CC BY-SA 2.0.
- Non-local means: OpenCV `fastNlMeansDenoisingColored`. Metrics: scikit-image.

The code is under the [MIT licence](LICENSE).
