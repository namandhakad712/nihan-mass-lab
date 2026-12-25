"""Frozen evaluator for nihan-mass-lab benchmark (60% optimization / 40% sealed holdout)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, Any

import numpy as np
import pandas as pd

from nihan_mass_lab.scoring import compute_benchmark_score

HARNESS_DIR = Path(__file__).resolve().parent


def verify_harness_lock() -> bool:
    lock_path = HARNESS_DIR / "harness_lock.sha256"
    if not lock_path.exists():
        raise FileNotFoundError(f"Missing {lock_path}")
    for line in lock_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, fname = line.split(None, 1)
        fpath = HARNESS_DIR / fname.strip()
        if not fpath.exists():
            raise FileNotFoundError(f"Locked file missing: {fpath}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected_hash:
            raise RuntimeError(f"HARNESS LOCK VIOLATION on {fname}: {actual} != {expected_hash}")
    return True


def evaluate_predictions(pred_df: pd.DataFrame, split: str = "holdout") -> Dict[str, Any]:
    """Score predictions (columns: bench_id, score, period_pred, m2_pred) on opt or holdout split."""
    cat = pd.read_parquet(HARNESS_DIR / "benchmark_catalog.parquet")
    sub = cat[cat["split"] == split].copy()
    if sub.empty:
        raise ValueError(f"No rows for split={split}")
    merged = sub.merge(pred_df, on="bench_id", how="inner")
    if len(merged) != len(sub):
        raise ValueError(f"Prediction count mismatch for split={split}: {len(merged)} vs {len(sub)}")

    return compute_benchmark_score(
        y_true=merged["label"].to_numpy(),
        scores=merged["score"].to_numpy(),
        p_true=merged["period_true"].to_numpy(),
        p_pred=merged["period_pred"].to_numpy(),
        m2_true=merged["m2_true"].to_numpy(),
        m2_pred=merged["m2_pred"].to_numpy(),
        subclasses=merged["subclass"].to_numpy(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["opt", "holdout"], default="holdout")
    parser.add_argument("--preds", type=str, required=False, help="Path to predictions parquet/csv")
    parser.add_argument("--verify-lock", action="store_true")
    args = parser.parse_args()

    if args.verify_lock:
        verify_harness_lock()
        print("harness_lock.sha256: VERIFIED OK")
    if args.preds:
        df = pd.read_parquet(args.preds) if args.preds.endswith(".parquet") else pd.read_csv(args.preds)
        res = evaluate_predictions(df, split=args.split)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
