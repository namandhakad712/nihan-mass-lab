#!/usr/bin/env python3
"""Reduce Stage 3A Track 1/2 shards into CSR datasets, score with v2_physics_clean, and select Stage 4 finalists."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from nihan_mass_lab.ir_veto import LAMBDA_UM, mag_to_mjy
from scripts.build_benchmark import _pack_csr_epochs
from scripts.run_phase3_pipeline import load_cd_solution


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shard-base", required=True)
    ap.add_argument("--out-finalists", default="data/wave2_stage4_finalists.json")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    meta_rows = {t["bench_id"]: dict(t) for t in manifest["targets"]}
    shard_base = Path(args.shard_base)
    shard_files = sorted(shard_base.glob("*/shard_*.json"))
    print(f"Found {len(shard_files)} shard files in {shard_base}")

    fetched: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        payload = json.loads(sf.read_text())
        for rec in payload["results"]:
            bid = rec.get("bench_id")
            if bid and bid != "unknown":
                fetched[bid] = rec

    print(f"Fetched records recovered: {len(fetched)}/{len(meta_rows)}")

    catalog_records: List[Dict[str, Any]] = []
    epoch_map: Dict[str, Dict[str, Any]] = {}
    sed_records: List[Dict[str, Any]] = []
    skipped = 0

    for bid in sorted(meta_rows.keys()):
        m = dict(meta_rows[bid])
        f = fetched.get(bid)
        if not f or not f.get("ok") or "epoch_data" not in f:
            skipped += 1
            continue

        ep = {k: np.asarray(v) if isinstance(v, list) else v for k, v in f["epoch_data"].items()}
        m["n_transits"] = int(ep["n_transits"])
        m["n_ccd_valid"] = int(ep["n_ccd_valid"])
        m["has_2mass"] = len(f.get("tmass", {})) > 0
        m["has_allwise"] = len(f.get("allwise", {})) > 0
        catalog_records.append(m)
        epoch_map[bid] = ep

        for band, col in [("G", "phot_g_mean_mag"), ("BP", "phot_bp_mean_mag"), ("RP", "phot_rp_mean_mag")]:
            mv = m.get(col)
            if mv is not None and np.isfinite(mv):
                fl, fe = mag_to_mjy(float(mv), band, 0.02)
                sed_records.append({
                    "bench_id": bid, "source": "Gaia", "band": band,
                    "lambda_um": LAMBDA_UM[band], "dlambda_um": 0.1,
                    "flux_mjy": fl, "flux_err_mjy": fe, "edge_excess_ratio": 0.0,
                })
        tm = f.get("tmass", {})
        for band in ("J", "H", "Ks"):
            if f"{band}_mag" in tm:
                fl, fe = mag_to_mjy(float(tm[f"{band}_mag"]), band, float(tm.get(f"{band}_err", 0.04)))
                sed_records.append({
                    "bench_id": bid, "source": "2MASS", "band": band,
                    "lambda_um": LAMBDA_UM[band], "dlambda_um": 0.2,
                    "flux_mjy": fl, "flux_err_mjy": fe, "edge_excess_ratio": 0.0,
                })
        aw = f.get("allwise", {})
        for band in ("W1", "W2"):
            if f"{band}_mag" in aw:
                fl, fe = mag_to_mjy(float(aw[f"{band}_mag"]), band, float(aw.get(f"{band}_err", 0.04)))
                sed_records.append({
                    "bench_id": bid, "source": "AllWISE", "band": band,
                    "lambda_um": LAMBDA_UM[band], "dlambda_um": 0.5,
                    "flux_mjy": fl, "flux_err_mjy": fe, "edge_excess_ratio": 0.0,
                })

    cat_df = pd.DataFrame(catalog_records)
    sed_df = pd.DataFrame(sed_records)
    ordered_ids = cat_df["bench_id"].tolist()
    packed = _pack_csr_epochs(ordered_ids, epoch_map)

    data_dir = REPO_ROOT / "data"
    cat_df.to_parquet(data_dir / "wave2_tracks12_catalog.parquet", index=False)
    np.savez_compressed(data_dir / "wave2_tracks12_epochs.npz", **packed)
    sed_df.to_parquet(data_dir / "wave2_tracks12_seds.parquet", index=False)
    print(f"Saved Track 1/2 datasets: {len(cat_df)} stars (skipped={skipped}), {len(sed_df)} SED pts.")
    print(cat_df["channel"].value_counts().to_string())

    # Score ALL reduced stars using frozen v2_physics_clean
    sol_path = REPO_ROOT / "solutions" / "v2_physics_clean" / "solution.py"
    print(f"\nScoring {len(cat_df)} Wave 2 Track 1/2 targets with {sol_path.name}...")
    t0 = time.time()
    sol = load_cd_solution(sol_path)
    ep_npz = np.load(data_dir / "wave2_tracks12_epochs.npz", allow_pickle=True)
    preds = sol.predict_all(cat_df, ep_npz, sed_df)
    print(f"v2_physics_clean scoring finished in {time.time() - t0:.1f}s.")

    merged = cat_df.merge(preds, on="bench_id", how="left")
    merged = merged.sort_values("score", ascending=False).reset_index(drop=True)
    merged.to_csv(data_dir / "wave2_tracks12_scores.csv", index=False)

    print("\n=== WAVE 2 TRACK 1/2 SCORE DISTRIBUTION ===")
    for ch, grp in merged.groupby("channel"):
        print(
            f"  {ch}: n={len(grp)} | score>=0.50: {int((grp['score']>=0.50).sum())} | "
            f"score>=0.30: {int((grp['score']>=0.30).sum())} | "
            f"m2_pred>=1.40: {int((grp['m2_pred']>=1.40).sum())} | "
            f"m2_pred>=2.0: {int((grp['m2_pred']>=2.0).sum())} | "
            f"m2_pred>=3.0: {int((grp['m2_pred']>=3.0).sum())}"
        )

    print("\nTop 25 scored Track 1 (Super-Chandra MS):")
    t1_df = merged[merged["channel"] == "wave2_track1_super_chandra_ms"]
    cols_s = ["source_id", "score", "m2_pred", "cat_m2_msun", "m1_msun", "m_g_abs", "period_pred", "cat_period", "in_gaia_dr3_tbooc", "cat_solution_type"]
    print(t1_df[cols_s].head(25).to_string(index=False))

    print("\nTop 20 scored Track 2 (Remaining BH >=3.0):")
    t2_df = merged[merged["channel"] == "wave2_track2_remaining_bh"]
    print(t2_df[cols_s].head(20).to_string(index=False))

    # Select Stage 4 Finalists (~96-112 targets for 16-worker Critic + SPHEREx + Gate 5B Swarm!):
    # 1. ALL Track 1 true-MS/low-mass stars with score >= 0.35 OR (m2_pred >= 1.40 & score >= 0.20) (up to 72, prioritizing M_G>3.2 & M2>=2.0 & DR4-only)
    # 2. ALL Track 2 BH candidates with score >= 0.40 OR top 32 by score (up to 36)
    t1_cand = t1_df[
        (t1_df["score"] >= 0.35)
        | ((t1_df["m2_pred"] >= 1.40) & (t1_df["score"] >= 0.20))
        | ((t1_df["cat_m2_msun"] >= 2.0) & (t1_df["m_g_abs"] > 3.2) & (t1_df["score"] >= 0.15))
    ].copy()
    t1_cand["prio"] = (
        (t1_cand["m_g_abs"] > 3.2).astype(int) * 2
        + (~t1_cand["in_gaia_dr3_tbooc"]).astype(int)
        + (t1_cand["m2_pred"] >= 2.0).astype(int) * 2
    )
    t1_fin = t1_cand.sort_values(["score", "prio", "m2_pred"], ascending=[False, False, False]).head(80)

    t2_cand = t2_df[(t2_df["score"] >= 0.35) | (t2_df["m2_pred"] >= 3.0)].copy()
    t2_fin = t2_cand.sort_values(["score", "m2_pred"], ascending=[False, False]).head(32)

    fin_df = pd.concat([t1_fin, t2_fin], ignore_index=True).drop_duplicates(subset=["bench_id"])
    fin_records = json.loads(fin_df.to_json(orient="records"))
    Path(args.out_finalists).write_text(json.dumps({"targets": fin_records}, indent=2))
    print(f"\n>>> Promoted {len(fin_records)} Stage 4 finalists (Track 1={len(t1_fin)}, Track 2={len(t2_fin)}) -> {args.out_finalists}")


if __name__ == "__main__":
    main()
