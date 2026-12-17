"""Fetch the teacher: SCUNet's network code, its licence, and the real-image colour weights (PSNR-oriented), with SHA-256 checks.

    python tools/fetch_teacher.py --out weights

Code and licence: https://github.com/cszn/SCUNet (Apache 2.0). Weights: the authors' file from the KAIR release v1.0
(https://github.com/cszn/KAIR/releases/tag/v1.0; no separate licence is stated), fetched from a copy on Hugging Face
(deepinv/scunet) whose size matches the release asset and which is byte-identical to a second copy. The hash below is of that copy;
I could not tie it to a hash published by the authors, because GitHub shows none.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

FILES = {
    "network_scunet.py": ("https://raw.githubusercontent.com/cszn/SCUNet/52e440a80a655b01e0b41e9dd9bfe599bc11625e/models/network_scunet.py",
                          "77aeefd31e37080db7f0bf46bca5efcecc800fcfddb502081340a10b2b949c60"),
    "SCUNET_LICENSE": ("https://raw.githubusercontent.com/cszn/SCUNet/52e440a80a655b01e0b41e9dd9bfe599bc11625e/LICENSE",
                       "db7c4e3148d7ff287423d0d62716c6519c71cbcabeb0369cf24c4e14a33865cb"),
    "scunet_color_real_psnr.pth": ("https://huggingface.co/deepinv/scunet/resolve/cb7773c9a39df182a3cc22f20b974b314c28cbbd/scunet_color_real_psnr.pth",
                                   "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in FILES.items():
        path = out / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            print(f"{name}: SHA-256 is {got}, expected {want}", file=sys.stderr)
            return 1
        print(f"{name}: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
