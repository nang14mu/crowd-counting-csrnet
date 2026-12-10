"""Training script for CSRNet on ShanghaiTech Part A / Part B.

Usage:
    python -m src.train --part A --epochs 400 --batch-size 1 --lr 1e-7
    python -m src.train --config configs/part_b.yaml

Implements the gates from evals/eval_criteria.md:
  - Euclidean (sum-reduced MSE) loss, aborts on NaN/Inf instead of silently
    continuing with a corrupted run.
  - model_best.pth.tar checkpoint with {epoch, best_prec1, state_dict,
    optimizer_state_dict}, plus a rolling checkpoint.pth.tar for resume.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import make_dataloader
from src.experiment_log import log_experiment, render_markdown
from src.model import CSRNet
from src.utils import AverageMeter, load_checkpoint, save_checkpoint, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train CSRNet on ShanghaiTech")
    p.add_argument("--config", type=str, default=None, help="YAML file overriding the defaults below")
    p.add_argument("--part", choices=["A", "B"], default="A")
    p.add_argument("--root-dir", type=str, default=None)
    p.add_argument("--train-json", type=str, default=None)
    p.add_argument("--val-json", type=str, default=None)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--start-epoch", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--crop-ratio", type=float, default=0.5)
    p.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    p.add_argument("--lr", type=float, default=1e-7)
    p.add_argument("--momentum", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--clip-grad-norm", type=float, default=10.0,
                   help="max L2 gradient norm (0 disables). Damps the sudden "
                        "per-batch loss spikes caused by the x64-scaled, "
                        "high-variance density targets.")
    p.add_argument("--lr-patience", type=int, default=0,
                   help="epochs with no val MAE improvement before decaying lr "
                        "(ReduceLROnPlateau). 0 disables the scheduler.")
    p.add_argument("--lr-decay-factor", type=float, default=0.5)
    p.add_argument("--count-loss-weight", type=float, default=0.0,
                   help="adds w * |sum(pred) - sum(gt)| per image to the pixel loss, "
                        "anchoring the global count scale (0 disables).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--run-name", type=str, default=None,
                   help="tags this experiment; defaults to a timestamp. "
                        "Checkpoints/logs live under checkpoints/part_X/<run-name>/ "
                        "so different hyperparameter runs don't overwrite each other.")
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--log-csv", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init-weights", type=str, default=None,
                   help="start from a checkpoint's model weights only (fresh optimizer, "
                        "lr and scheduler), e.g. to warm-restart a run whose lr decayed too far")
    p.add_argument("--no-pretrained", action="store_true", help="skip ImageNet VGG16 init")
    p.add_argument("--max-train-images", type=int, default=None, help="subsample for quick runs/HPO")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def load_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    if args.config is None:
        return args
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    defaults = vars(parser.parse_args([]))
    for key, value in cfg.items():
        attr = key.replace("-", "_")
        # Only apply the YAML value when the CLI didn't explicitly override it
        # (i.e. the parsed value still matches the parser's bare default),
        # so `--config x.yaml --epochs 5` lets --epochs win over the YAML.
        if hasattr(args, attr) and getattr(args, attr) == defaults.get(attr):
            setattr(args, attr, value)
    return args


def resolve_defaults(args: argparse.Namespace) -> argparse.Namespace:
    part = args.part
    if args.train_json is None:
        args.train_json = str(PROJECT_ROOT / f"part_{part}_train.json")
    if args.val_json is None:
        args.val_json = str(PROJECT_ROOT / f"part_{part}_val.json")
    if args.run_name is None:
        args.run_name = time.strftime("%Y%m%d-%H%M%S")
    if args.checkpoint_dir is None:
        args.checkpoint_dir = str(PROJECT_ROOT / "checkpoints" / f"part_{part}" / args.run_name)
    if args.log_csv is None:
        args.log_csv = str(Path(args.checkpoint_dir) / "train_log.csv")
    return args


def build_optimizer(model: nn.Module, args: argparse.Namespace):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, print_freq,
                     clip_grad_norm: float = 0.0, count_loss_weight: float = 0.0) -> float:
    model.train()
    losses = AverageMeter()
    start = time.time()
    for i, (img, target, _) in enumerate(loader):
        img = img.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        output = model(img)
        if output.shape[-2:] != target.shape[-2:]:
            # Edge rounding mismatch between conv/pool arithmetic and the
            # cv2.resize(w//8, h//8) used when the .h5 targets were built.
            target = nn.functional.interpolate(
                target, size=output.shape[-2:], mode="bilinear", align_corners=False
            )
        # sum-reduced Euclidean loss, averaged over the batch so the
        # effective per-sample gradient magnitude is batch-size independent.
        loss = criterion(output, target) / img.size(0)
        if count_loss_weight > 0:
            count_err = (output.sum(dim=(1, 2, 3)) - target.sum(dim=(1, 2, 3))).abs().mean()
            loss = loss + count_loss_weight * count_err

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss ({loss.item()}) at epoch {epoch} step {i}: "
                "lower --lr or check the density-map preprocessing."
            )

        optimizer.zero_grad()
        loss.backward()
        if clip_grad_norm and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()
        losses.update(loss.item(), img.size(0))

        if (i + 1) % print_freq == 0 or (i + 1) == len(loader):
            elapsed = time.time() - start
            print(
                f"Epoch [{epoch}] Step [{i + 1}/{len(loader)}] "
                f"Loss {losses.val:.4f} (avg {losses.avg:.4f}) [{elapsed:.1f}s]"
            )
    return losses.avg


@torch.no_grad()
def validate(model, loader, device) -> tuple[float, float]:
    model.eval()
    abs_errors = []
    sq_errors = []
    for img, target, _ in loader:
        img = img.to(device, non_blocking=True)
        output = model(img)
        pred_count = output.sum().item()
        gt_count = target.sum().item()
        abs_errors.append(abs(pred_count - gt_count))
        sq_errors.append((pred_count - gt_count) ** 2)
    mae = sum(abs_errors) / max(len(abs_errors), 1)
    mse = math.sqrt(sum(sq_errors) / max(len(sq_errors), 1))
    return mae, mse


def append_log_row(log_csv: str, row: dict):
    log_path = Path(log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main(args=None):
    parser = build_argparser()
    args = parser.parse_args(args)
    args = load_config(args, parser)
    args = resolve_defaults(args)

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"[train] part={args.part} device={device} epochs={args.epochs} "
          f"batch_size={args.batch_size} lr={args.lr}")

    train_loader = make_dataloader(
        args.train_json, args.root_dir, train=True,
        batch_size=args.batch_size, num_workers=args.workers, crop_ratio=args.crop_ratio,
    )
    if args.max_train_images is not None:
        train_loader.dataset.image_paths = train_loader.dataset.image_paths[: args.max_train_images]

    val_loader = make_dataloader(
        args.val_json, args.root_dir, train=False, batch_size=1, num_workers=args.workers,
    )

    model = CSRNet(load_vgg_weights=not args.no_pretrained and not args.init_weights).to(device)
    if args.init_weights:
        load_checkpoint(args.init_weights, model, map_location=str(device))
        print(f"[train] initialized weights from {args.init_weights}")
    optimizer = build_optimizer(model, args)
    criterion = nn.MSELoss(reduction="sum")
    scheduler = None
    if args.lr_patience > 0:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_decay_factor, patience=args.lr_patience
        )

    # Persist the resolved config next to the checkpoints so each run_name
    # is independently reproducible (part of the experiment ledger).
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.checkpoint_dir) / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(vars(args), f, sort_keys=False)

    best_mae = float("inf")
    best_mse = float("inf")
    start_epoch = args.start_epoch
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, map_location=str(device))
        start_epoch = ckpt.get("epoch", 0)
        best_mae = ckpt.get("best_prec1", best_mae)
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}, best_mae={best_mae:.2f}")

    run_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, args.print_freq,
            clip_grad_norm=args.clip_grad_norm, count_loss_weight=args.count_loss_weight,
        )
        val_mae, val_mse = validate(model, val_loader, device)
        is_best = val_mae < best_mae
        if is_best:
            best_mae, best_mse = val_mae, val_mse
        if scheduler is not None:
            scheduler.step(val_mae)

        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"[val] epoch={epoch} loss={train_loss:.4f} MAE={val_mae:.2f} "
              f"MSE={val_mse:.2f} best_MAE={best_mae:.2f} lr={cur_lr:.3e}"
              f"{' *' if is_best else ''}")
        append_log_row(args.log_csv, {
            "epoch": epoch, "train_loss": train_loss, "val_mae": val_mae,
            "val_mse": val_mse, "best_mae": best_mae, "lr": cur_lr,
        })

        save_checkpoint(
            {
                "epoch": epoch + 1,
                "best_prec1": best_mae,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "args": vars(args),
            },
            is_best,
            args.checkpoint_dir,
        )

    duration_min = (time.time() - run_start) / 60.0
    print(f"[train] done. best val MAE={best_mae:.2f}. "
          f"checkpoints in {args.checkpoint_dir}")

    log_experiment({
        "run_type": "train",
        "part": args.part,
        "run_name": args.run_name,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "crop_ratio": args.crop_ratio,
        "epochs_or_trials": args.epochs,
        "best_val_mae": round(best_mae, 3) if math.isfinite(best_mae) else best_mae,
        "best_val_mse": round(best_mse, 3) if math.isfinite(best_mse) else best_mse,
        "checkpoint_or_output": str(Path(args.checkpoint_dir) / "model_best.pth.tar"),
        "notes": f"duration={duration_min:.1f}min",
    })
    render_markdown()

    return best_mae


if __name__ == "__main__":
    main()
