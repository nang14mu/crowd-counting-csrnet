"""Dataset loader for the ShanghaiTech density-map manifests produced by
``preprocess_dataset.ipynb`` (part_A_{train,val,test}.json / part_B_*.json).

Each manifest is a JSON list of image paths, relative to the project root,
e.g. "Crowd_Counting_ShanghaiTech/ShanghaiTech/part_A/train_data/images/IMG_1.jpg".
The matching ground-truth density map sits next to the image with the same
stem and a ``.h5`` extension (dataset key ``"density"``), already downsampled
by 1/8 and scaled by 64 (count-conservation gate: |sum(density) - N| <= 0.05).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_IMAGE_TRANSFORM = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
)


def _random_crop_params(img_w: int, img_h: int, ratio: float = 0.5):
    """Pick a crop box whose edges are divisible by 8, so the crop region in
    the full-resolution image maps exactly onto an integer region of the
    1/8-resolution density map (density[y0:y1, x0:x1] with y0=dy//8 etc.)."""
    crop_w = max(8, int(img_w * ratio) // 8 * 8)
    crop_h = max(8, int(img_h * ratio) // 8 * 8)
    max_dx = max(0, (img_w - crop_w) // 8) * 8
    max_dy = max(0, (img_h - crop_h) // 8) * 8
    dx = random.randint(0, max_dx // 8) * 8 if max_dx > 0 else 0
    dy = random.randint(0, max_dy // 8) * 8 if max_dy > 0 else 0
    return dx, dy, crop_w, crop_h


def load_sample(img_path: Path, gt_path: Path, train: bool, crop_ratio: float = 0.5):
    """Load one (image, density) pair and apply CSRNet-style augmentation:
    a random 1/4-area crop (half width x half height) plus random horizontal
    flip when training; full image, uncropped, for val/test."""
    img = Image.open(img_path).convert("RGB")
    with h5py.File(gt_path, "r") as hf:
        target = np.asarray(hf["density"], dtype=np.float32)

    if train:
        img_w, img_h = img.size
        dx, dy, crop_w, crop_h = _random_crop_params(img_w, img_h, crop_ratio)
        img = img.crop((dx, dy, dx + crop_w, dy + crop_h))
        tx0, ty0, tw, th = dx // 8, dy // 8, crop_w // 8, crop_h // 8
        target = target[ty0 : ty0 + th, tx0 : tx0 + tw]

        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            target = np.ascontiguousarray(np.fliplr(target))

    return img, target


class ShanghaiTechDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: Optional[str | Path] = None,
        train: bool = True,
        crop_ratio: float = 0.5,
    ):
        self.manifest_path = Path(manifest_path)
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.image_paths = json.load(f)
        self.root_dir = Path(root_dir) if root_dir is not None else PROJECT_ROOT
        self.train = train
        self.crop_ratio = crop_ratio

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        rel_path = self.image_paths[idx]
        img_path = self.root_dir / rel_path
        gt_path = img_path.with_suffix(".h5")

        img, target = load_sample(img_path, gt_path, self.train, self.crop_ratio)

        img_tensor = _IMAGE_TRANSFORM(img)
        target_tensor = torch.from_numpy(target.copy()).unsqueeze(0)  # (1, H/8, W/8)
        return img_tensor, target_tensor, str(rel_path)


def make_dataloader(
    manifest_path: str | Path,
    root_dir: Optional[str | Path],
    train: bool,
    batch_size: int = 1,
    num_workers: int = 2,
    crop_ratio: float = 0.5,
):
    from torch.utils.data import DataLoader

    dataset = ShanghaiTechDataset(manifest_path, root_dir, train=train, crop_ratio=crop_ratio)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
