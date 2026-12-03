"""Evaluate a trained CSRNet checkpoint on a test manifest and compare
against the acceptance targets in evals/benchmark_spec.json.

Usage:
    python -m src.evaluate --part A --checkpoint checkpoints/part_A/model_best.pth.tar
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import make_dataloader
from src.model import CSRNet
from src.utils import load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SPEC = PROJECT_ROOT / "evals" / "benchmark_spec.json"
PART_TO_BENCHMARK_KEY = {"A": "shanghaitech_part_a", "B": "shanghaitech_part_b"}


@torch.no_grad()
def run_eval(model, loader, device):
    abs_errors, sq_errors, per_image = [], [], []
    model.eval()
    for img, target, rel_paths in loader:
        img = img.to(device, non_blocking=True)
        output = model(img)
        pred_count = output.sum().item()
        gt_count = target.sum().item()
        abs_errors.append(abs(pred_count - gt_count))
        sq_errors.append((pred_count - gt_count) ** 2)
        per_image.append({"path": rel_paths[0], "gt": gt_count, "pred": pred_count})
    mae = sum(abs_errors) / max(len(abs_errors), 1)
    mse = math.sqrt(sum(sq_errors) / max(len(sq_errors), 1))
    return mae, mse, per_image


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["A", "B"], default="A")
    parser.add_argument("--test-json", type=str, default=None)
    parser.add_argument("--root-dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dump-predictions", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(args)

    test_json = args.test_json or str(PROJECT_ROOT / f"part_{args.part}_test.json")
    device = torch.device(args.device)

    loader = make_dataloader(test_json, args.root_dir, train=False, batch_size=1, num_workers=args.workers)
    model = CSRNet(load_vgg_weights=False).to(device)
    ckpt = load_checkpoint(args.checkpoint, model, map_location=str(device))

    mae, mse, per_image = run_eval(model, loader, device)

    with open(BENCHMARK_SPEC, "r", encoding="utf-8") as f:
        spec = json.load(f)
    target = spec["benchmarks"][PART_TO_BENCHMARK_KEY[args.part]]

    print(f"[eval] part={args.part} checkpoint={args.checkpoint} "
          f"(epoch={ckpt.get('epoch', '?')}, train best_prec1={ckpt.get('best_prec1', '?')})")
    print(f"[eval] MAE={mae:.2f} (target <= {target['target_mae']})  "
          f"MSE={mse:.2f} (target <= {target['target_mse']})")
    passed = mae <= target["target_mae"] and mse <= target["target_mse"]
    print(f"[eval] {'PASS' if passed else 'FAIL'} acceptance gate")

    if args.dump_predictions:
        with open(args.dump_predictions, "w", encoding="utf-8") as f:
            json.dump({"mae": mae, "mse": mse, "per_image": per_image}, f, indent=2)

    return mae, mse, passed


if __name__ == "__main__":
    main()
