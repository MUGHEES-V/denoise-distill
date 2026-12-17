"""Fetch the SIDD sRGB pictures this repo uses, from a public Hugging Face copy, and check them against tools/data_manifest.json.

    python tools/fetch_data.py --out data            # download, then verify when the manifest has hashes
    python tools/fetch_data.py --out data --record   # write the manifest (done once, by the author)

Three parts, all from SIDD (Abdelhamed, Lin and Brown, CVPR 2018):
  val    the 1280 official validation blocks of 256 x 256, noisy and clean (the test side)
  tune   9 full frames of the Medium set, noisy and clean, from physical scenes 009 and 010 (no training frame is from them)
  train  76 full noisy frames of the other eight physical scenes; their clean versions are never fetched

The second field of a SIDD name (0001_001_S6_...) is the physical scene, ten in all. The 40 scene instances missing from
the 160 of the Medium set are the validation and benchmark instances, so the validation blocks share no instance with
any training frame, but they do share physical scenes with the training frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/cdtrejo/sidd-medium-lmdb/resolve/7815324edfedc64b3ca8ee59942e389317d05733"
API = "https://huggingface.co/api/datasets/cdtrejo/sidd-medium-lmdb"
MANIFEST = Path(__file__).with_name("data_manifest.json")


def scenes() -> list[str]:
    with urllib.request.urlopen(API, timeout=60) as r:
        files = [s["rfilename"] for s in json.load(r)["siblings"]]
    return sorted({f.split("/")[2] for f in files if f.startswith("raw/train/")})


def plan(names: list[str] | None = None) -> dict[str, str]:
    """destination (relative to --out) -> path in the Hugging Face repo"""
    out = {}
    for kind in ("input_crops.lmdb", "gt_crops.lmdb"):
        for name in ("data.mdb", "meta_info.txt"):
            out[f"val/{kind}/{name}"] = f"val/{kind}/{name}"
    for i, scene in enumerate(names if names is not None else scenes()):
        number = scene.split("_")[0]
        noisy, gt = f"raw/train/{scene}/{number}_NOISY_SRGB_010.PNG", f"raw/train/{scene}/{number}_GT_SRGB_010.PNG"
        if scene.split("_")[1] in ("009", "010"):
            out[f"tune/{number}_noisy.png"], out[f"tune/{number}_clean.png"] = noisy, gt
        elif i % 2 == 0:
            out[f"train/{number}_noisy.png"] = noisy
    return out


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest.with_suffix(dest.suffix + ".part"), "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            dest.with_suffix(dest.suffix + ".part").replace(dest)
            return
        except OSError as e:
            print("retry", dest.name, e, file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"could not fetch {url}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", action="store_true", help="write tools/data_manifest.json from what was downloaded")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    todo = plan() if args.record else {k: v["from"] for k, v in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].items()}
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda kv: download(f"{BASE}/{kv[1]}", out / kv[0]), todo.items()))
    hashes = {k: sha256(out / k) for k in sorted(todo)}
    if args.record:
        files = {k: {"from": todo[k], "sha256": h} for k, h in hashes.items()}
        MANIFEST.write_text(json.dumps({"source": BASE, "files": files}, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("manifest written,", len(hashes), "files")
        return 0
    want = {k: v["sha256"] for k, v in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].items()}
    bad = [k for k in want if hashes.get(k) != want[k]]
    print("all", len(want), "files match the manifest" if not bad else f"MISMATCH: {bad[:5]}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
