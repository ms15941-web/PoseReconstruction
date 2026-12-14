#!/usr/bin/env python3
"""Convert one OakInk2 sequence into CARI4D-style RGB + GT pose overlay videos."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch  # noqa: F401  # required to unpickle OakInk2 annotations
import trimesh
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oakink2_cari4d.video_io import write_mp4_bgr  # noqa: E402

DEFAULT_SEQ = "scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22"


def load_anno(pkl_path: Path) -> Dict[str, Any]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def pick_camera(anno: Dict[str, Any], preferred_name: Optional[str] = None) -> Tuple[str, str]:
    """Return (serial, cam_name). Intrinsics are keyed by cam_name."""
    name_to_serial = {v: k for k, v in anno["cam_def"].items()}
    if preferred_name and preferred_name in name_to_serial:
        return name_to_serial[preferred_name], preferred_name
    for name in anno.get("cam_selection", []):
        if name in name_to_serial:
            return name_to_serial[name], name
    name = next(iter(name_to_serial))
    return name_to_serial[name], name


def frame_path(frames_dir: Path, cam_serial: str, fid: int) -> Optional[Path]:
    cam_dir = frames_dir / cam_serial
    for name in (f"{fid:06d}.png", f"{fid:06d}.jpg", f"{fid}.png", f"{fid}.jpg"):
        p = cam_dir / name
        if p.exists():
            return p
    return None


def find_object_mesh(obj_roots: List[Path], obj_id: str) -> Optional[Path]:
    for root in obj_roots:
        candidates = [
            root / obj_id,
            root / "align_ds" / obj_id,
            root / "object_repair" / "align_ds" / obj_id,
            root / "object_raw" / "align_ds" / obj_id,
        ]
        for d in candidates:
            if not d.exists():
                continue
            for pat in ("model.obj", "model_align.obj", "*.obj", "*.ply"):
                hits = sorted(d.glob(pat))
                if hits:
                    return hits[0]
    return None


def project_points(pts_w: np.ndarray, extr: np.ndarray, intr: np.ndarray) -> np.ndarray:
    ones = np.ones((pts_w.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([pts_w, ones], axis=1)
    pts_c = (extr @ pts_h.T).T[:, :3]
    z = pts_c[:, 2]
    uv = (intr @ pts_c.T).T
    uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-8, None)
    uv[z <= 0] = np.nan
    return uv


def draw_mesh_overlay(
    img: np.ndarray,
    mesh: trimesh.Trimesh,
    T_wo: np.ndarray,
    extr: np.ndarray,
    intr: np.ndarray,
    color: Tuple[int, int, int],
    max_faces: int = 2500,
) -> np.ndarray:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if len(faces) == 0:
        return img
    if len(faces) > max_faces:
        idx = np.linspace(0, len(faces) - 1, max_faces).astype(int)
        faces = faces[idx]
    ones = np.ones((verts.shape[0], 1))
    verts_w = (T_wo @ np.concatenate([verts, ones], 1).T).T[:, :3]
    uv = project_points(verts_w, extr, intr)
    painted = img.copy()
    h, w = painted.shape[:2]
    for f in faces:
        pts = uv[f]
        if np.any(np.isnan(pts)):
            continue
        poly = pts.astype(np.int32)
        if np.any(poly[:, 0] < -80) or np.any(poly[:, 0] > w + 80):
            continue
        if np.any(poly[:, 1] < -80) or np.any(poly[:, 1] > h + 80):
            continue
        cv2.fillConvexPoly(painted, poly, color, lineType=cv2.LINE_AA)
        cv2.polylines(painted, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.addWeighted(painted, 0.45, img, 0.55, 0)


def to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def smplx_root_stick(raw_frame: Dict[str, Any]) -> Optional[np.ndarray]:
    if not raw_frame:
        return None
    tsl = raw_frame.get("world_tsl")
    if tsl is None:
        return None
    t = to_numpy(tsl).reshape(-1)[:3].astype(np.float64)
    return np.stack([t + np.array([0, 0.55, 0]), t, t + np.array([0, -0.65, 0])], 0)


def iter_rgb_frames(frames_dir: Path, frame_ids: List[int], cam_serial: str):
    for fid in tqdm(frame_ids, desc="RGB video"):
        p = frame_path(frames_dir, cam_serial, fid)
        if p is None:
            continue
        img = cv2.imread(str(p))
        if img is not None:
            yield img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oakink2_root", type=Path, default=Path("data/oakink2"))
    parser.add_argument("--seq", default=DEFAULT_SEQ)
    parser.add_argument("--cam_name", default="allocentric_top", help="OakInk2 camera name")
    parser.add_argument("--out_root", type=Path, default=Path("data/cari4d-demo/oakink2"))
    parser.add_argument("--max_frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()

    seq = args.seq
    anno_path = args.oakink2_root / "anno_preview" / f"{seq}.pkl"
    frames_dir = args.oakink2_root / "data" / seq
    if not anno_path.exists():
        # fallback if only in _direct
        alt = args.oakink2_root / "_direct" / f"{seq}.pkl"
        if alt.exists():
            anno_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(alt, anno_path)
        else:
            raise FileNotFoundError(anno_path)
    if not frames_dir.exists():
        raise FileNotFoundError(frames_dir)

    anno = load_anno(anno_path)
    cam_serial, cam_name = pick_camera(anno, args.cam_name)
    frame_ids = list(anno["frame_id_list"])[:: max(args.stride, 1)]
    if args.max_frames > 0:
        frame_ids = frame_ids[: args.max_frames]

    out_dir = args.out_root / seq
    video_path = out_dir / "videos" / f"{seq}.0.color.mp4"
    gt_path = out_dir / "gt_pose" / f"{seq}_gt_pose.mp4"
    mesh_out = out_dir / "meshes"
    mesh_out.mkdir(parents=True, exist_ok=True)
    (out_dir / "cari4d_pose").mkdir(parents=True, exist_ok=True)

    print(f"Sequence: {seq}")
    print(f"Camera: {cam_serial} ({cam_name}), frames: {len(frame_ids)}")

    w, h = write_mp4_bgr(video_path, iter_rgb_frames(frames_dir, frame_ids, cam_serial), fps=args.fps)
    # write_mp4 returns (width, height)

    obj_roots = [
        args.oakink2_root / "object_repair",
        args.oakink2_root / "object_raw",
        args.oakink2_root / "object_repair" / "object_repair",
        args.oakink2_root / "object_raw" / "object_raw",
        args.oakink2_root / "object_repair" / "object_repair" / "align_ds",
        args.oakink2_root / "object_raw" / "object_raw" / "align_ds",
    ]

    colors = [(40, 180, 255), (80, 220, 80), (255, 140, 40), (220, 80, 220)]
    meshes: Dict[str, trimesh.Trimesh] = {}
    for i, oid in enumerate(anno.get("obj_list", [])):
        mp = find_object_mesh(obj_roots, oid)
        if mp is None:
            print(f"  [warn] mesh missing: {oid}")
            continue
        dst = mesh_out / f"{oid.replace('@', '_')}{mp.suffix}"
        if not dst.exists():
            shutil.copy2(mp, dst)
        mesh = trimesh.load(str(mp), force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geoms = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(geoms) if geoms else None
        if mesh is None or len(mesh.vertices) == 0:
            print(f"  [warn] empty mesh: {oid}")
            continue
        meshes[oid] = mesh
        print(f"  object {oid}: {mp.name} V={len(mesh.vertices)} F={len(mesh.faces)}")

    raw_smplx = anno.get("raw_smplx", {})
    obj_transf = anno.get("obj_transf", {})

    def iter_gt():
        for fid in tqdm(frame_ids, desc="GT overlay"):
            p = frame_path(frames_dir, cam_serial, fid)
            if p is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h))

            intr = np.asarray(anno["cam_intr"][cam_name][fid], dtype=np.float64)
            extr = np.asarray(anno["cam_extr"][cam_name][fid], dtype=np.float64)
            overlay = img
            for i, (oid, mesh) in enumerate(meshes.items()):
                T = obj_transf.get(oid, {}).get(fid)
                if T is None:
                    continue
                overlay = draw_mesh_overlay(
                    overlay, mesh, np.asarray(T, dtype=np.float64), extr, intr, colors[i % len(colors)]
                )

            smplx_f = raw_smplx.get(fid)
            if smplx_f is not None:
                stick = smplx_root_stick(smplx_f)
                if stick is not None:
                    uv = project_points(stick, extr, intr)
                    pts = [tuple(p.astype(int)) for p in uv if not np.any(np.isnan(p))]
                    for a, b in zip(pts, pts[1:]):
                        cv2.line(overlay, a, b, (0, 255, 255), 2, cv2.LINE_AA)
                    for pt in pts:
                        cv2.circle(overlay, pt, 4, (0, 0, 255), -1)

            cv2.putText(
                overlay,
                f"OakInk2 GT | {cam_name} | f={fid}",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            yield overlay

    write_mp4_bgr(gt_path, iter_gt(), fps=args.fps, size=(w, h))

    # Placeholder CARI4D side: same RGB with banner so UI always has two videos
    placeholder = out_dir / "cari4d_pose" / f"{seq}_cari4d_PENDING.mp4"
    has_ready = any(
        p.exists() and "PENDING" not in p.name.upper()
        for p in (out_dir / "cari4d_pose").glob("*.mp4")
    )
    if not has_ready:

        def iter_placeholder():
            for fid in tqdm(frame_ids, desc="CARI4D placeholder"):
                p = frame_path(frames_dir, cam_serial, fid)
                if p is None:
                    continue
                img = cv2.imread(str(p))
                if img is None:
                    continue
                if img.shape[0] != h or img.shape[1] != w:
                    img = cv2.resize(img, (w, h))
                dim = (img.astype(np.float32) * 0.35).astype(np.uint8)
                cv2.putText(
                    dim,
                    "CARI4D pending (needs NVIDIA CUDA)",
                    (16, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
                yield dim

        write_mp4_bgr(placeholder, iter_placeholder(), fps=args.fps, size=(w, h))

    meta = {
        "seq": seq,
        "cam_serial": cam_serial,
        "cam_name": cam_name,
        "num_frames": len(frame_ids),
        "frame_ids": frame_ids,
        "rgb_video": str(video_path),
        "gt_pose_video": str(gt_path),
        "cari4d_pose_dir": str(out_dir / "cari4d_pose"),
        "objects": list(meshes.keys()),
        "note": (
            "GT overlay: OakInk2 object meshes + SMPL-X root marker "
            "(full body mesh needs licensed SMPL-X). "
            "CARI4D inference requires NVIDIA CUDA; placeholder shown until then."
        ),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote:\n  {video_path}\n  {gt_path}\n  {placeholder}\n  {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
