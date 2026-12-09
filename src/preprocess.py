"""Generate the 1/8-resolution density maps (.h5) for every image listed in
the part_{A,B}_{train,val,test}.json manifests.

Same recipe as preprocess_dataset.ipynb (geometry-adaptive Gaussian,
sigma = 0.1 * (d1 + d2 + d3) for Part A; fixed sigma = 15 for Part B), but:
  - each head adds a small truncated Gaussian patch instead of filtering the
    whole image once per head, so Part A takes minutes instead of hours;
  - the patch is renormalized inside the image, and the 1/8 map is built by
    8x8 sum-pooling (equivalent to "resize 1/8 then x64"), so sum(density)
    equals the head count exactly (eval gate: |sum - N| <= 0.05).

Usage:
    python -m src.preprocess                 # both parts, skip existing .h5
    python -m src.preprocess --part A --overwrite
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio
import scipy.spatial
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GATE = 0.05


def _gaussian_patch(sigma: float, radius: int) -> np.ndarray:
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return np.outer(g, g)


def density_map(points: np.ndarray, h: int, w: int, adaptive: bool, fixed_sigma: float = 15.0) -> np.ndarray:
    density = np.zeros((h, w), dtype=np.float32)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return density

    if adaptive and len(pts) > 3:
        dists, _ = scipy.spatial.KDTree(pts).query(pts, k=4)
        sigmas = dists[:, 1:4].sum(axis=1) * 0.1
    elif adaptive:
        sigmas = np.full(len(pts), (h + w) / 2 / 4.0, dtype=np.float32)
    else:
        sigmas = np.full(len(pts), fixed_sigma, dtype=np.float32)

    for (px, py), sigma in zip(pts, sigmas):
        x = min(max(int(round(px)), 0), w - 1)
        y = min(max(int(round(py)), 0), h - 1)
        sigma = max(float(sigma), 1.0)
        r = int(min(np.ceil(3 * sigma), max(h, w)))
        k = _gaussian_patch(sigma, r)
        y0, y1, x0, x1 = y - r, y + r + 1, x - r, x + r + 1
        ky0, kx0 = max(0, -y0), max(0, -x0)
        ky1, kx1 = k.shape[0] - max(0, y1 - h), k.shape[1] - max(0, x1 - w)
        patch = k[ky0:ky1, kx0:kx1]
        density[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] += patch / patch.sum()
    return density


def sum_pool8(density: np.ndarray) -> np.ndarray:
    """8x8 sum-pool to (h//8, w//8), matching CSRNet's output size. Mass in the
    last (h % 8) rows / (w % 8) columns is folded into the border cells so
    the total count is preserved exactly."""
    h, w = density.shape
    h8, w8 = h // 8, w // 8
    d = density.copy()
    if h % 8:
        d[h8 * 8 - 1, :] += d[h8 * 8:, :].sum(axis=0)
    if w % 8:
        d[:, w8 * 8 - 1] += d[:, w8 * 8:].sum(axis=1)
    d = d[: h8 * 8, : w8 * 8]
    return d.reshape(h8, 8, w8, 8).sum(axis=(1, 3))


def mat_path_for(img_path: Path) -> Path:
    # Kaggle copies use "ground-truth", the official 2024 Dropbox zip "ground_truth".
    for folder in ("ground-truth", "ground_truth"):
        p = img_path.parent.parent / folder / f"GT_{img_path.stem}.mat"
        if p.exists():
            return p
    raise FileNotFoundError(f"no GT_{img_path.stem}.mat next to {img_path.parent}")


def process(img_path: Path, part: str, overwrite: bool) -> tuple[int, float] | None:
    h5_path = img_path.with_suffix(".h5")
    if h5_path.exists() and not overwrite:
        return None
    w, h = Image.open(img_path).size
    mat = sio.loadmat(mat_path_for(img_path))
    points = mat["image_info"][0, 0][0, 0][0]
    dens = sum_pool8(density_map(points, h, w, adaptive=(part == "A")))
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("density", data=dens.astype(np.float32))
    return len(points), float(dens.sum())


def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["A", "B", "all"], default="all")
    p.add_argument("--root-dir", default=str(PROJECT_ROOT))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(args)

    root = Path(args.root_dir)
    parts = ["A", "B"] if args.part == "all" else [args.part]
    for part in parts:
        paths = []
        for split in ("train", "val", "test"):
            manifest = PROJECT_ROOT / f"part_{part}_{split}.json"
            paths += json.loads(manifest.read_text(encoding="utf-8"))
        missing = [rp for rp in paths if not (root / rp).exists()]
        if missing:
            raise FileNotFoundError(
                f"part {part}: {len(missing)} images in the manifests are missing, e.g. {missing[0]}. "
                f"Put the dataset at {root / 'Crowd_Counting_ShanghaiTech' / 'ShanghaiTech'}"
            )

        worst, done = 0.0, 0
        for i, rp in enumerate(paths, 1):
            res = process(root / rp, part, args.overwrite)
            if res is not None:
                n, s = res
                worst = max(worst, abs(n - s))
                done += 1
            if i % 100 == 0 or i == len(paths):
                print(f"[preprocess] part {part}: {i}/{len(paths)} (new {done}, max |sum-N| {worst:.4f})", flush=True)
        status = "PASS" if worst <= GATE else "FAIL"
        print(f"[preprocess] part {part}: count-conservation gate {status} (max error {worst:.4f} <= {GATE})")


if __name__ == "__main__":
    main()
