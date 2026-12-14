#!/usr/bin/env python3
"""Probe whether this machine can run CARI4D inference."""

from __future__ import annotations

import platform
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Machine: {platform.machine()}")

    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"cuda.is_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda device: {torch.cuda.get_device_name(0)}")
            print("STATUS: CUDA OK — can attempt CARI4D.")
            return 0
        print("STATUS: torch found but no CUDA — CARI4D inference blocked.")
        return 2
    except Exception as e:
        print(f"torch import failed: {e}")
        print("STATUS: install CARI4D CUDA env on an NVIDIA host.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
