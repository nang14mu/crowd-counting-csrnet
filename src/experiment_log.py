"""Cross-run experiment journal ("nhật ký thực nghiệm").

train.py and tune.py each append one summary row here when they finish, so
every experiment (full training run or HPO study) ends up in a single,
append-only ledger that can be rendered into a markdown report for hand-off
alongside reports/DATA_EDA_REPORT.md.

CSV: reports/experiment_log.csv (one row per run/study)
Markdown: reports/EXPERIMENT_LOG.md (regenerated from the CSV on demand)
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_CSV = PROJECT_ROOT / "reports" / "experiment_log.csv"
LOG_MD = PROJECT_ROOT / "reports" / "EXPERIMENT_LOG.md"

FIELDNAMES = [
    "timestamp", "run_type", "part", "run_name", "git_commit",
    "optimizer", "lr", "momentum", "weight_decay", "batch_size", "crop_ratio",
    "epochs_or_trials", "best_val_mae", "best_val_mse", "checkpoint_or_output",
    "notes",
]


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def log_experiment(entry: dict, log_csv: Optional[Path] = None):
    """Append one row to the master experiment ledger. Missing fields are
    filled with blanks so the CSV header stays stable across run types."""
    log_csv = Path(log_csv) if log_csv else LOG_CSV
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    row = {k: entry.get(k, "") for k in FIELDNAMES}
    row["timestamp"] = row["timestamp"] or time.strftime("%Y-%m-%d %H:%M:%S")
    row["git_commit"] = row["git_commit"] or _git_commit()

    is_new = not log_csv.exists()
    with open(log_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row


def render_markdown(log_csv: Optional[Path] = None, log_md: Optional[Path] = None):
    log_csv = Path(log_csv) if log_csv else LOG_CSV
    log_md = Path(log_md) if log_md else LOG_MD

    if not log_csv.exists():
        rows = []
    else:
        with open(log_csv, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    lines = [
        "# NHẬT KÝ THỰC NGHIỆM (EXPERIMENT LOG)",
        "",
        f"_Tự động sinh từ `{log_csv.relative_to(PROJECT_ROOT)}` — {len(rows)} thí nghiệm._",
        "",
        "| Thời gian | Loại | Part | Run | Commit | Optim | LR | Momentum | WD | Batch | Crop | Epochs/Trials | Best MAE | Best MSE | Checkpoint/Output |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            "| {timestamp} | {run_type} | {part} | {run_name} | {git_commit} | "
            "{optimizer} | {lr} | {momentum} | {weight_decay} | {batch_size} | "
            "{crop_ratio} | {epochs_or_trials} | {best_val_mae} | {best_val_mse} | "
            "{checkpoint_or_output} |".format(**{k: r.get(k, "") for k in FIELDNAMES})
        )

    log_md.parent.mkdir(parents=True, exist_ok=True)
    with open(log_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return log_md


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render reports/EXPERIMENT_LOG.md from the CSV ledger")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    path = render_markdown(args.csv, args.out)
    print(f"[experiment_log] wrote {path}")
