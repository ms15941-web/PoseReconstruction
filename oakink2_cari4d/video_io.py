"""H.264 video writer via imageio-ffmpeg (browser-friendly)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np


def write_mp4_bgr(
    path: Path,
    frames_bgr: Iterable[np.ndarray],
    fps: int = 12,
    size: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Write BGR uint8 frames to an H.264 mp4. Returns (width, height)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    wh = size
    for bgr in frames_bgr:
        if bgr is None:
            continue
        if writer is None:
            if wh is None:
                hh, ww = bgr.shape[:2]
                wh = (ww, hh)
            writer = imageio.get_writer(
                str(path),
                fps=fps,
                codec="libx264",
                format="FFMPEG",
                output_params=["-pix_fmt", "yuv420p"],
                macro_block_size=None,
            )
        if bgr.shape[1] != wh[0] or bgr.shape[0] != wh[1]:
            bgr = cv2.resize(bgr, wh)
        writer.append_data(bgr[:, :, ::-1])
    if writer is not None:
        writer.close()
    if wh is None or writer is None:
        raise RuntimeError(f"No frames written to {path}")
    return wh
