"""Hyperparameter search for CSRNet with Optuna.

Searches learning rate, momentum, weight decay (and batch size / crop ratio
for Part B, whose images share a fixed 1024x768 resolution) against
validation MAE, using short training budgets and median pruning so bad
trials are abandoned early.

Usage:
    python -m src.tune --part B --n-trials 30 --epochs-per-trial 8
    python -m src.tune --part A --n-trials 20 --epochs-per-trial 5 --max-train-images 80

Writes the winning hyperparameters to configs/part_{A,B}_best_hparams.json,
ready to be merged into configs/part_a.yaml / part_b.yaml for the full run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import optuna
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import make_dataloader
from src.experiment_log import log_experiment, render_markdown
from src.model import CSRNet
from src.train import train_one_epoch, validate
from src.utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def suggest_params(trial: optuna.Trial, part: str) -> dict:
    params = {
        "lr": trial.suggest_float("lr", 1e-8, 1e-5, log=True),
        "momentum": trial.suggest_float("momentum", 0.85, 0.98),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "crop_ratio": trial.suggest_float("crop_ratio", 0.35, 0.65),
    }
    if part == "B":
        params["batch_size"] = trial.suggest_categorical("batch_size", [1, 4, 8, 16])
    else:
        params["batch_size"] = 1  # Part A images have heterogeneous sizes
    return params


def make_objective(args: argparse.Namespace):
    train_json = args.train_json or str(PROJECT_ROOT / f"part_{args.part}_train.json")
    val_json = args.val_json or str(PROJECT_ROOT / f"part_{args.part}_val.json")
    device = torch.device(args.device)

    def objective(trial: optuna.Trial) -> float:
        set_seed(args.seed)
        params = suggest_params(trial, args.part)

        train_loader = make_dataloader(
            train_json, args.root_dir, train=True,
            batch_size=params["batch_size"], num_workers=args.workers,
            crop_ratio=params["crop_ratio"],
        )
        if args.max_train_images is not None:
            train_loader.dataset.image_paths = train_loader.dataset.image_paths[: args.max_train_images]
        val_loader = make_dataloader(
            val_json, args.root_dir, train=False, batch_size=1, num_workers=args.workers,
        )

        model = CSRNet(load_vgg_weights=not args.no_pretrained).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=params["lr"], momentum=params["momentum"],
            weight_decay=params["weight_decay"],
        )
        criterion = nn.MSELoss(reduction="sum")

        best_mae = float("inf")
        for epoch in range(args.epochs_per_trial):
            try:
                train_one_epoch(
                    model, train_loader, optimizer, criterion, device, epoch,
                    print_freq=args.print_freq,
                )
            except RuntimeError as exc:
                print(f"[tune] trial {trial.number} diverged: {exc}")
                return float("inf")

            val_mae, _ = validate(model, val_loader, device)
            best_mae = min(best_mae, val_mae)

            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_mae

    return objective


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optuna HPO for CSRNet")
    p.add_argument("--part", choices=["A", "B"], default="A")
    p.add_argument("--root-dir", type=str, default=None)
    p.add_argument("--train-json", type=str, default=None)
    p.add_argument("--val-json", type=str, default=None)
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--epochs-per-trial", type=int, default=8)
    p.add_argument("--max-train-images", type=int, default=None,
                   help="subsample the train set so each trial finishes quickly")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--print-freq", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--study-name", type=str, default=None)
    p.add_argument("--storage", type=str, default=None,
                   help="e.g. sqlite:///tune.db to persist/resume the study")
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main(args=None):
    parser = build_argparser()
    args = parser.parse_args(args)

    study_name = args.study_name or f"csrnet_part_{args.part}"
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=2)
    study = optuna.create_study(
        study_name=study_name,
        storage=args.storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    study.optimize(make_objective(args), n_trials=args.n_trials)

    print(f"[tune] best MAE={study.best_value:.2f}")
    print(f"[tune] best params={study.best_params}")

    output_path = Path(args.output or PROJECT_ROOT / "configs" / f"part_{args.part}_best_hparams.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "part": args.part,
                "best_val_mae": study.best_value,
                "best_params": study.best_params,
                "n_trials": len(study.trials),
                "epochs_per_trial": args.epochs_per_trial,
            },
            f,
            indent=2,
        )
    print(f"[tune] wrote {output_path}")

    bp = study.best_params
    log_experiment({
        "run_type": "tune",
        "part": args.part,
        "run_name": study_name,
        "optimizer": "sgd",
        "lr": bp.get("lr", ""),
        "momentum": bp.get("momentum", ""),
        "weight_decay": bp.get("weight_decay", ""),
        "batch_size": bp.get("batch_size", ""),
        "crop_ratio": bp.get("crop_ratio", ""),
        "epochs_or_trials": f"{len(study.trials)} trials x {args.epochs_per_trial} epochs",
        "best_val_mae": round(study.best_value, 3) if math.isfinite(study.best_value) else study.best_value,
        "best_val_mse": "",
        "checkpoint_or_output": str(output_path),
        "notes": f"max_train_images={args.max_train_images}",
    })
    render_markdown()

    return study


if __name__ == "__main__":
    main()
