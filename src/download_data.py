"""Acquire and verify the two raw files used by the project.

Default behaviour: verify that the raw files already in data/raw/ exist,
are non-empty and parse as CSV (the files supplied with this project).

With --download the script queries the Zenodo REST API for record
14983362, discovers the real download links for the two required files
(no guessed URLs), downloads only those two files, and then verifies them.
Existing files are never overwritten unless --force is given, so the
original downloads are preserved.

Usage
-----
    python src/download_data.py               # verify local copies
    python src/download_data.py --download    # fetch from Zenodo, then verify

Manual fallback
---------------
1. Open https://zenodo.org/records/14983362 (DOI 10.5281/zenodo.14983362).
2. In the "Files" panel download `corrected_daily_energy_met_MU.csv` and
   `West_Bengal.csv` (the state weather files may sit inside an archive;
   if so, extract only West_Bengal.csv).
3. Place both files in data/raw/ and run this script without flags.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RECORD_ID = "14983362"
API = f"https://zenodo.org/api/records/{RECORD_ID}"
REQUIRED = ["corrected_daily_energy_met_MU.csv", "West_Bengal.csv"]


def discover_links() -> dict[str, dict]:
    import requests

    r = requests.get(API, timeout=60)
    r.raise_for_status()
    files = r.json().get("files", [])
    found = {}
    for f in files:
        key = f.get("key", "")
        name = Path(key).name
        if name in REQUIRED:
            found[name] = {"url": f["links"]["self"], "size": f.get("size"), "checksum": f.get("checksum")}
    missing = set(REQUIRED) - set(found)
    if missing:
        listing = ", ".join(sorted(Path(f.get("key", "")).name for f in files))
        raise FileNotFoundError(
            f"Not listed as individual files in record {RECORD_ID}: {sorted(missing)}. "
            f"Files in record: {listing}. They may be inside an archive; see manual procedure."
        )
    return found


def download(force: bool = False):
    import requests

    RAW.mkdir(parents=True, exist_ok=True)
    for name, meta in discover_links().items():
        dest = RAW / name
        if dest.exists() and not force:
            print(f"[skip] {name} already present ({dest.stat().st_size:,} bytes)")
            continue
        print(f"[get ] {name} <- {meta['url']}")
        with requests.get(meta["url"], stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        if meta.get("size") and tmp.stat().st_size != meta["size"]:
            raise IOError(f"Size mismatch for {name}: {tmp.stat().st_size} vs {meta['size']}")
        if meta.get("checksum", "").startswith("md5:"):
            md5 = hashlib.md5(tmp.read_bytes()).hexdigest()
            if md5 != meta["checksum"][4:]:
                raise IOError(f"MD5 mismatch for {name}")
        tmp.rename(dest)


def verify() -> bool:
    ok = True
    for name in REQUIRED:
        path = RAW / name
        if not path.exists():
            print(f"[MISSING] {path}")
            ok = False
            continue
        size = path.stat().st_size
        try:
            df = pd.read_csv(path)
            print(f"[ok] {name}: {size:,} bytes, {df.shape[0]:,} rows x {df.shape[1]} cols, "
                  f"md5={hashlib.md5(path.read_bytes()).hexdigest()}")
        except Exception as exc:  # noqa: BLE001
            print(f"[UNREADABLE] {name}: {exc}")
            ok = False
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch from Zenodo before verifying")
    ap.add_argument("--force", action="store_true", help="overwrite existing raw files")
    args = ap.parse_args()
    if args.download:
        try:
            download(force=args.force)
        except Exception as exc:  # noqa: BLE001
            print(f"Download failed: {exc}\nSee the manual procedure in this file's docstring.")
    sys.exit(0 if verify() else 1)
