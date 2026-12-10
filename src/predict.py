"""Inference helpers for CSRNet: load a checkpoint, count people in one image,
and render the predicted density map as a heatmap overlay.

Usage (CLI):
    python -m src.predict --checkpoint checkpoints/part_A/real_run_partA_v3/model_best.pth.tar --image path/to/img.jpg
    python -m src.predict --part B --image path/to/img.jpg --save-overlay out.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import CSRNet
from src.utils import load_checkpoint

# Same normalization as src/dataset.py, done in numpy so the demo does not
# need torchvision/h5py at runtime.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
def test_mae(ckpt: Path) -> float | None:
    """Test MAE stored next to a checkpoint by `src.evaluate --dump-predictions`."""
    preds = ckpt.parent / "test_predictions.json"
    if not preds.exists():
        return None
    import json
    return float(json.loads(preds.read_text(encoding="utf-8"))["mae"])


def list_checkpoints(part: str) -> list[Path]:
    """All model_best.pth.tar for a part. Runs evaluated on the test set come
    first, lowest test MAE first; the rest follow, newest first."""
    ckpts = list((PROJECT_ROOT / "checkpoints" / f"part_{part}").glob("*/model_best.pth.tar"))
    evaluated = sorted((c for c in ckpts if test_mae(c) is not None), key=test_mae)
    others = sorted((c for c in ckpts if test_mae(c) is None), key=lambda p: p.stat().st_mtime, reverse=True)
    return evaluated + others


def default_checkpoint(part: str) -> Path:
    ckpts = list_checkpoints(part)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints/part_{part}/<run>/model_best.pth.tar found")
    return ckpts[0]


def load_model(checkpoint: str | Path, device: str = "cpu") -> CSRNet:
    model = CSRNet(load_vgg_weights=False).to(device)
    load_checkpoint(checkpoint, model, map_location=device)
    model.eval()
    return model


def resize_max_side(img: Image.Image, max_side: int | None) -> Image.Image:
    """Shrink very large images so CPU inference stays fast. Width/height are
    rounded to multiples of 8 so the 1/8 density map aligns with the image."""
    w, h = img.size
    scale = 1.0
    if max_side and max(w, h) > max_side:
        scale = max_side / max(w, h)
    new_w = max(8, int(round(w * scale)) // 8 * 8)
    new_h = max(8, int(round(h * scale)) // 8 * 8)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.BILINEAR)
    return img


@torch.no_grad()
def predict(model: CSRNet, img: Image.Image, device: str = "cpu", max_side: int | None = 1024):
    """Return (count, density_map HxW at 1/8 resolution, resized RGB image)."""
    img = resize_max_side(img.convert("RGB"), max_side)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    density = model(x)[0, 0].clamp_min(0).cpu().numpy()
    return float(density.sum()), density, img


def density_overlay(img: Image.Image, density: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend a JET heatmap of the density map onto the image (RGB uint8)."""
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    dens = cv2.resize(density, (w, h), interpolation=cv2.INTER_CUBIC)
    dens = np.clip(dens, 0, None)
    if dens.max() > 0:
        dens = dens / dens.max()
    heat = cv2.applyColorMap((dens * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, heat, alpha, 0)


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--part", choices=["A", "B"], default="A")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--save-overlay", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(args)

    ckpt = args.checkpoint or default_checkpoint(args.part)
    print(f"[predict] checkpoint: {ckpt}")
    model = load_model(ckpt, args.device)
    count, density, img = predict(model, Image.open(args.image), args.device, args.max_side)
    print(f"[predict] {args.image}: ~{count:.1f} people (model part {args.part})")

    if args.save_overlay:
        overlay = density_overlay(img, density)
        Image.fromarray(overlay).save(args.save_overlay)  # PIL handles non-ASCII paths on Windows
        print(f"[predict] overlay saved to {args.save_overlay}")


if __name__ == "__main__":
    main()
