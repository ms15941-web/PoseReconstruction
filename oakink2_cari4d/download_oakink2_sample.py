#!/usr/bin/env python3
"""Download a small OakInk2 sample via Hugging Face HTTPS (curl-friendly)."""

from __future__ import annotations

import argparse
import subprocess
import tarfile
from pathlib import Path
from urllib.parse import quote

BASE = "https://huggingface.co/datasets/kelvin34501/OakInk-v2/resolve/main"
DEFAULT_SEQ = "scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22"


def curl_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Exists, skip: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"Downloading\n  {url}\n  -> {dest}")
    cmd = ["curl", "-L", "--fail", "--progress-bar", "-C", "-", "-o", str(dest), url]
    subprocess.check_call(cmd)


def extract_tar(tar_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".extracted_{tar_path.name}"
    if marker.exists():
        print(f"Already extracted: {tar_path.name}")
        return
    print(f"Extracting {tar_path.name} -> {out_dir}")
    with tarfile.open(tar_path, "r:*") as tar:
        tar.extractall(out_dir)
    marker.write_text(tar_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/oakink2"))
    parser.add_argument("--seq", default=DEFAULT_SEQ)
    parser.add_argument("--skip_data", action="store_true", help="Skip the large multi-view tar")
    args = parser.parse_args()

    root: Path = args.root
    dl = root / "_direct"
    seq = args.seq

    # small assets
    curl_download(f"{BASE}/program.tar", dl / "program.tar")
    curl_download(f"{BASE}/object_raw.tar", dl / "object_raw.tar")
    curl_download(f"{BASE}/object_repair.tar", dl / "object_repair.tar")
    # path segment with ++ must be URL-encoded carefully; curl accepts raw ++ usually
    anno_url = f"{BASE}/anno_preview/{quote(seq, safe='+_-')}.pkl"
    # HF paths keep ++ literally
    anno_url = f"{BASE}/anno_preview/{seq}.pkl"
    curl_download(anno_url, dl / f"{seq}.pkl")

    if not args.skip_data:
        curl_download(f"{BASE}/data/{seq}.tar", dl / f"{seq}.tar")

    # organize
    extract_tar(dl / "program.tar", root / "program")
    extract_tar(dl / "object_raw.tar", root / "object_raw")
    extract_tar(dl / "object_repair.tar", root / "object_repair")
    if (dl / f"{seq}.tar").exists():
        extract_tar(dl / f"{seq}.tar", root / "data")

    anno_dst = root / "anno_preview" / f"{seq}.pkl"
    anno_dst.parent.mkdir(parents=True, exist_ok=True)
    if not anno_dst.exists():
        anno_dst.write_bytes((dl / f"{seq}.pkl").read_bytes())

    print("\nDone.")
    print(f"  {root}/data/{seq}/")
    print(f"  {anno_dst}")
    print("Next: python oakink2_cari4d/prepare_oakink2_for_cari4d.py")


if __name__ == "__main__":
    main()
