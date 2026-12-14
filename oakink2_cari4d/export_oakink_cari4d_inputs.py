#!/usr/bin/env python3
"""Export OakInk2 sample into CARI4D custom-video inputs (masks / mesh / keypoints / RGB).

This skips SAM3 / Hunyuan3D by using:
  - green-screen chroma key  -> person mask
  - projected object mesh(es) -> object mask
  - OakInk object scan, normalized to [-1,1] -> hy3d mesh layout
  - MediaPipe Pose (COCO-17) -> packed 2D keypoints

Run on HPC after stage2 OakInk download, inside cari4d env:
  python oakink2_cari4d/export_oakink_cari4d_inputs.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import h5py
import joblib
import numpy as np
import torch  # noqa: F401  # OakInk pkl needs torch
import trimesh
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oakink2_cari4d.prepare_oakink2_for_cari4d import (  # noqa: E402
    DEFAULT_SEQ,
    find_object_mesh,
    frame_path,
    load_anno,
    pick_camera,
    project_points,
)
from oakink2_cari4d.video_io import write_mp4_bgr  # noqa: E402


def sanitize_seq(oakink_seq: str) -> str:
    # CARI4D wild names look like Date03_Sub01_obj_wild
    short = oakink_seq.replace("++", "_").replace("@", "_")
    if len(short) > 80:
        short = short[:80]
    return f"OakInk_{short}_wild"


def chroma_person_mask(bgr: np.ndarray) -> np.ndarray:
    """Green-screen person mask (OakInk studio)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # green screen range
    lower = np.array([35, 40, 40], dtype=np.uint8)
    upper = np.array([95, 255, 255], dtype=np.uint8)
    green = cv2.inRange(hsv, lower, upper)
    mask = (green == 0).astype(np.uint8)
    # cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask.astype(bool)


def raster_object_mask(
    h: int,
    w: int,
    mesh: trimesh.Trimesh,
    T: np.ndarray,
    extr: np.ndarray,
    intr: np.ndarray,
    max_faces: int = 8000,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if len(faces) == 0:
        return mask.astype(bool)
    if len(faces) > max_faces:
        faces = faces[np.linspace(0, len(faces) - 1, max_faces).astype(int)]
    ones = np.ones((len(verts), 1))
    verts_w = (T @ np.concatenate([verts, ones], 1).T).T[:, :3]
    uv = project_points(verts_w, extr, intr)
    for f in faces:
        pts = uv[f]
        if np.any(np.isnan(pts)):
            continue
        poly = pts.astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 1)
    return mask.astype(bool)


def normalize_mesh_unit(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    v = np.asarray(m.vertices, dtype=np.float64)
    v = v - v.mean(axis=0)
    extent = np.abs(v).max()
    if extent < 1e-8:
        extent = 1.0
    v = v / extent  # longest half-axis -> 1, so roughly [-1,1]
    m.vertices = v
    return m


_MP_WARNED = False


def mediapipe_coco17(bgr: np.ndarray) -> np.ndarray:
    """Return (17,3) COCO keypoints; zeros if mediapipe unavailable/fail."""
    global _MP_WARNED
    out = np.zeros((17, 3), dtype=np.float64)
    try:
        import mediapipe as mp
    except ImportError:
        if not _MP_WARNED:
            print("WARN: mediapipe not installed; joints will be zeros. pip install 'mediapipe<0.10.21'")
            _MP_WARNED = True
        return out
    # Newer mediapipe dropped mp.solutions; pin an older build for this path.
    if not hasattr(mp, "solutions"):
        if not _MP_WARNED:
            print(
                "WARN: this mediapipe build has no mp.solutions. "
                "Fix: pip install 'mediapipe>=0.10.9,<0.10.21' then re-run export."
            )
            _MP_WARNED = True
        return out
    # MediaPipe Pose landmark -> COCO-ish subset mapping (approximate)
    # COCO: 0nose 1leye 2reye 3lear 4rear 5lsho 6rsho 7lelb 8relb 9lwri 10rwri
    #       11lhip 12rhip 13lkne 14rkne 15lank 16rank
    idx_map = {
        0: 0,  # nose
        2: 1,  # left eye
        5: 2,  # right eye
        7: 3,  # left ear
        8: 4,  # right ear
        11: 5,
        12: 6,
        13: 7,
        14: 8,
        15: 9,
        16: 10,
        23: 11,
        24: 12,
        25: 13,
        26: 14,
        27: 15,
        28: 16,
    }
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            return out
        h, w = bgr.shape[:2]
        lm = res.pose_landmarks.landmark
        for mp_i, coco_i in idx_map.items():
            if mp_i >= len(lm):
                continue
            p = lm[mp_i]
            out[coco_i] = (p.x * w, p.y * h, float(p.visibility))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oakink2_root", type=Path, default=Path("data/oakink2"))
    parser.add_argument("--seq", default=DEFAULT_SEQ)
    parser.add_argument("--cam_name", default="allocentric_top")
    parser.add_argument("--out_root", type=Path, default=Path("data/cari4d-demo/oakink2_full"))
    parser.add_argument("--max_frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    oak_seq = args.seq
    seq = sanitize_seq(oak_seq)
    anno = load_anno(args.oakink2_root / "anno_preview" / f"{oak_seq}.pkl")
    cam_serial, cam_name = pick_camera(anno, args.cam_name)
    frame_ids = list(anno["frame_id_list"])[:: max(args.stride, 1)]
    if args.max_frames > 0:
        frame_ids = frame_ids[: args.max_frames]

    frames_dir = args.oakink2_root / "data" / oak_seq
    out = args.out_root
    video_dir = out / "videos"
    masks_root = out / "masks"
    packed_root = out / "packed"
    hy3d_root = out / "meshes_hy3d"
    for d in (video_dir, masks_root, packed_root, hy3d_root):
        d.mkdir(parents=True, exist_ok=True)

    video_path = video_dir / f"{seq}.0.color.mp4"
    print(f"Export seq={seq} frames={len(frame_ids)} cam={cam_name}")

    # load meshes
    obj_roots = [
        args.oakink2_root / "object_repair" / "object_repair" / "align_ds",
        args.oakink2_root / "object_repair" / "align_ds",
        args.oakink2_root / "object_raw" / "object_raw" / "align_ds",
    ]
    meshes: Dict[str, trimesh.Trimesh] = {}
    for oid in anno.get("obj_list", []):
        mp = find_object_mesh(obj_roots, oid)
        if mp is None:
            print("missing mesh", oid)
            continue
        mesh = trimesh.load(str(mp), force="mesh")
        if isinstance(mesh, trimesh.Scene):
            geoms = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            mesh = trimesh.util.concatenate(geoms) if geoms else None
        if mesh is not None:
            meshes[oid] = mesh
            print(f"mesh {oid}: V={len(mesh.vertices)}")

    if not meshes:
        raise RuntimeError("No object meshes found")

    # primary object = first
    primary_oid = list(meshes.keys())[0]
    norm = normalize_mesh_unit(meshes[primary_oid])
    mesh_dir = hy3d_root / f"{seq}_000_rgba"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_obj = mesh_dir / f"{seq}_000_align.obj"
    norm.export(str(mesh_obj))
    print("wrote", mesh_obj)

    # write video + masks + keypoints
    h5_path = masks_root / f"{seq}_masks_k0.h5"
    joints = []
    vid_frames = []

    first = None
    for fid in frame_ids:
        p = frame_path(frames_dir, cam_serial, fid)
        if p is None:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        first = img
        break
    if first is None:
        raise FileNotFoundError("no frames")
    H, W = first.shape[:2]

    with h5py.File(h5_path, "w") as h5:
        grp = h5.create_group(seq)
        vidx = 0
        for fid in tqdm(frame_ids, desc="export frames"):
            p = frame_path(frames_dir, cam_serial, fid)
            if p is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            if img.shape[0] != H or img.shape[1] != W:
                img = cv2.resize(img, (W, H))

            intr = np.asarray(anno["cam_intr"][cam_name][fid], dtype=np.float64)
            extr = np.asarray(anno["cam_extr"][cam_name][fid], dtype=np.float64)

            person = chroma_person_mask(img)
            obj_mask = np.zeros((H, W), dtype=bool)
            for oid, mesh in meshes.items():
                T = anno["obj_transf"].get(oid, {}).get(fid)
                if T is None:
                    continue
                obj_mask |= raster_object_mask(H, W, mesh, np.asarray(T, float), extr, intr)

            frame_id = f"{vidx:06d}"
            grp.create_dataset(f"{frame_id}-k0.person_mask.png", data=person.astype(bool), compression="gzip")
            grp.create_dataset(f"{frame_id}-k0.obj_rend_mask.png", data=obj_mask.astype(bool), compression="gzip")

            joints.append(mediapipe_coco17(img)[None, ...])  # (1,17,3) for K=1 view later
            vid_frames.append(img)
            vidx += 1

    write_mp4_bgr(video_path, vid_frames, fps=args.fps, size=(W, H))

    # packed: joints2d (N, K, J, 3)
    j2d = np.stack([j[0] for j in joints], axis=0)  # (N, 17, 3)
    j2d = j2d[:, None, :, :]  # (N, 1, 17, 3)
    pack = {
        "frames": [f"{i:06d}" for i in range(len(vid_frames))],
        "joints2d": j2d,
    }
    pack_path = packed_root / f"{seq}_GT-packed.pkl"
    joblib.dump(pack, pack_path)

    meta = {
        "oakink_seq": oak_seq,
        "cari4d_seq": seq,
        "video": str(video_path),
        "masks_h5": str(h5_path),
        "packed": str(pack_path),
        "hy3d_mesh": str(mesh_obj),
        "num_frames": len(vid_frames),
        "cam_name": cam_name,
        "note": (
            "Masks: chroma person + projected OakInk object. "
            "Mesh: OakInk scan normalized (not Hunyuan3D). "
            "Keypoints: MediaPipe (install mediapipe if zeros)."
        ),
    }
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("\nNext: install CARI4D deps/weights, then:")
    print(f"  bash oakink2_cari4d/hpc/run_cari4d_full.sh {video_path}")


if __name__ == "__main__":
    main()
