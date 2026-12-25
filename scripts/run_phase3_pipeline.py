#!/usr/bin/env python3
"""Phase 3 end-to-end runner: sealed 40% holdout verification, 568-target scoring, and Critic audit."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from harness.evaluate import evaluate_predictions, verify_harness_lock
from nihan_mass_lab.critic import run_full_critic_audit
from nihan_mass_lab.ir_veto import compute_delta_bic_ir
from nihan_mass_lab.orbit_solver import scan_period_ecc_grid
from nihan_mass_lab.scoring import compute_benchmark_score


class BaselineSolution:
    """Wrapper around original src/nihan_mass_lab starter orbit + IR veto solver."""

    def predict_all(self, meta_df: pd.DataFrame, epochs_npz: Any, seds_df: pd.DataFrame) -> pd.DataFrame:
        bids = [str(b) for b in epochs_npz["bench_ids"]]
        bidx = {b: i for i, b in enumerate(bids)}
        sed_groups = {k: g for k, g in seds_df.groupby("bench_id")}
        rows = []
        for _, r in meta_df.iterrows():
            bid = str(r["bench_id"])
            i = bidx[bid]
            s, e = int(epochs_npz["tr_offsets"][i]), int(epochs_npz["tr_offsets"][i + 1])
            t_d = epochs_npz["transit_t_days"][s:e]
            psi = epochs_npz["transit_scan_rad"][s:e]
            pif = epochs_npz["transit_pif_al"][s:e]
            al = epochs_npz["transit_al_mas"][s:e]
            err = epochs_npz["transit_err_mas"][s:e]
            if len(al) < 15:
                sc, ec = int(epochs_npz["ccd_offsets"][i]), int(epochs_npz["ccd_offsets"][i + 1])
                t_d = epochs_npz["t_days"][sc:ec]
                psi = epochs_npz["scan_angle_rad"][sc:ec]
                pif = epochs_npz["parallax_factor_al"][sc:ec]
                al = epochs_npz["centroid_al_mas"][sc:ec]
                err = epochs_npz["centroid_err_al_mas"][sc:ec]

            m1 = float(r["m1_msun"]) if np.isfinite(r["m1_msun"]) else 1.0
            sig35 = float(r["astro_scanangle_sig35"]) if np.isfinite(r["astro_scanangle_sig35"]) else 0.0
            plx = float(r["parallax"]) if np.isfinite(r["parallax"]) else 1.0
            bp_rp = float(r["bp_rp"]) if np.isfinite(r["bp_rp"]) else 1.0
            orb = scan_period_ecc_grid(t_d, psi, pif, al, err, m1_msun=m1)
            if not orb.get("ok"):
                rows.append({"bench_id": bid, "score": 0.01, "period_pred": 500.0, "m2_pred": 0.1})
                continue
            sed_sub = sed_groups.get(bid, pd.DataFrame(columns=["lambda_um", "flux_mjy", "flux_err_mjy"]))
            ir = compute_delta_bic_ir(
                sed_sub["lambda_um"].to_numpy() if not sed_sub.empty else np.array([]),
                sed_sub["flux_mjy"].to_numpy() if not sed_sub.empty else np.array([]),
                sed_sub["flux_err_mjy"].to_numpy() if not sed_sub.empty else np.array([]),
                m2_msun=orb["m2_msun"],
                parallax_mas=orb["parallax_mas"] if orb["parallax_mas"] > 0.05 else plx,
                bp_rp=bp_rp,
            )
            z_orb = math.log1p(orb["delta_chi2_vs_scan"]) - 3.2
            m2h = orb["m2_msun"]
            z_mass = 2.0 * (m2h - 1.2) if m2h < 3.0 else 3.6 + 0.5 * min(6.0, m2h - 3.0)
            z_gof = -1.2 * max(0.0, math.log10(max(1.0, orb["red_chi2_orb"])) - 0.8)
            z_scan = -0.35 * max(0.0, sig35 - 10.0)
            z_ir = 0.20 * np.clip(ir["delta_bic_ir"], -15.0, 20.0)
            logit = 0.55 * z_orb + 0.45 * z_mass + z_gof + z_scan + z_ir - 1.5
            score = float(1.0 / (1.0 + math.exp(-np.clip(logit, -20.0, 20.0))))
            rows.append({"bench_id": bid, "score": score, "period_pred": float(orb["period_d"]), "m2_pred": float(m2h)})
        return pd.DataFrame(rows)


def load_cd_solution(solution_py: Path):
    """Dynamically load exported CD Solution subclass without modifying global namespace."""
    src_text = solution_py.read_text()
    # Provide notebook prelude namespace required by exported solution.py
    ns: Dict[str, Any] = {
        "__name__": "cd_exported_solution",
        "math": math,
        "np": np,
        "pd": pd,
        "ABC": ABC,
        "abstractmethod": abstractmethod,
    }
    from typing import List as _List, Optional as _Optional, Tuple as _Tuple
    from scipy.optimize import least_squares, minimize

    ns.update(
        {
            "Any": Any,
            "Dict": Dict,
            "List": _List,
            "Optional": _Optional,
            "Tuple": _Tuple,
            "least_squares": least_squares,
            "minimize": minimize,
        }
    )

    class Solution(ABC):
        @abstractmethod
        def predict_all(self, meta_df: pd.DataFrame, epochs_npz: Any, seds_df: pd.DataFrame) -> pd.DataFrame:
            ...

    ns["Solution"] = Solution
    exec(compile(src_text, str(solution_py), "exec"), ns)
    for obj in ns.values():
        if isinstance(obj, type) and issubclass(obj, Solution) and obj is not Solution:
            return obj()
    raise RuntimeError(f"No Solution subclass found in {solution_py}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution-py", type=Path, required=True, help="Exported CD winning solution .py")
    parser.add_argument("--max-critic-ab", type=int, default=15, help="Max non-Channel-0 top candidates for full live critic")
    parser.add_argument("--skip-live-controls", action="store_true", help="Skip live network calls in critic (offline test mode)")
    args = parser.parse_args()

    verify_harness_lock()
    print("[1/4] Harness lock verified OK.")

    bench_cat = pd.read_parquet(ROOT / "harness" / "benchmark_catalog.parquet")
    bench_ep = np.load(ROOT / "harness" / "benchmark_epochs.npz")
    bench_seds = pd.read_parquet(ROOT / "harness" / "benchmark_seds.parquet")

    champion = load_cd_solution(args.solution_py)
    baseline = BaselineSolution()

    # Evaluate on sealed holdout AND opt split for full comparison
    hold_meta = bench_cat[bench_cat["split"] == "holdout"].drop(columns=["label", "subclass", "period_true", "m2_true"], errors="ignore").copy()
    opt_meta = bench_cat[bench_cat["split"] == "opt"].drop(columns=["label", "subclass", "period_true", "m2_true"], errors="ignore").copy()

    print(f"[2/4] Evaluating Champion ({args.solution_py.name}) vs Baseline on 40% sealed holdout (N={len(hold_meta)})...")
    champ_hold_preds = champion.predict_all(hold_meta, bench_ep, bench_seds)
    base_hold_preds = baseline.predict_all(hold_meta, bench_ep, bench_seds)
    champ_opt_preds = champion.predict_all(opt_meta, bench_ep, bench_seds)

    hold_champ_metrics = evaluate_predictions(champ_hold_preds, split="holdout")
    hold_base_metrics = evaluate_predictions(base_hold_preds, split="holdout")
    opt_champ_metrics = evaluate_predictions(champ_opt_preds, split="opt")

    hold_summary = {
        "solution_py": str(args.solution_py.relative_to(ROOT)) if args.solution_py.is_relative_to(ROOT) else str(args.solution_py),
        "opt_champion": opt_champ_metrics,
        "holdout_baseline": hold_base_metrics,
        "holdout_champion": hold_champ_metrics,
    }
    (ROOT / "data" / "holdout_comparison.json").write_text(json.dumps(hold_summary, indent=2))
    champ_hold_preds.to_parquet(ROOT / "data" / "holdout_champion_predictions.parquet", index=False)
    print("Holdout Champion S =", round(hold_champ_metrics["S"], 6), "| Baseline S =", round(hold_base_metrics["S"], 6))
    print("Holdout Subclasses:", json.dumps(hold_champ_metrics["subclasses"], indent=2))

    # [3/4] Score 568-target Phase 2 Discovery Dataset
    disc_cat = pd.read_parquet(ROOT / "data" / "discovery_catalog.parquet")
    disc_ep = np.load(ROOT / "data" / "discovery_epochs.npz")
    disc_seds = pd.read_parquet(ROOT / "data" / "discovery_seds.parquet")

    print(f"[3/4] Scoring Phase 2 Discovery dataset (N={len(disc_cat)} targets across Channels 0, A, B)...")
    disc_preds = champion.predict_all(disc_cat, disc_ep, disc_seds)
    scored = disc_cat.merge(disc_preds, on="bench_id", how="left")
    scored = scored.sort_values(["score", "m2_pred"], ascending=[False, False]).reset_index(drop=True)
    scored.to_parquet(ROOT / "data" / "discovery_scored.parquet", index=False)
    scored.drop(columns=["all_channels"], errors="ignore").to_csv(ROOT / "data" / "discovery_scored_summary.csv", index=False)

    # [4/4] Phase 3 Adversarial Skeptic Critic Audit
    # Audit ALL 29 Channel 0 targets + top non-Channel-0 targets above threshold (score >= 0.50 & m2_pred >= 1.2)
    ch0_rows = scored[scored["channel"] == "channel_0"].copy()
    ab_survivors = scored[(scored["channel"] != "channel_0") & (scored["score"] >= 0.50) & (scored["m2_pred"] >= 1.20)].head(args.max_critic_ab)
    audit_queue = pd.concat([ch0_rows, ab_survivors], ignore_index=True).drop_duplicates(subset=["bench_id"])

    print(f"[4/4] Running Adversarial Skeptic Critic on {len(audit_queue)} targets (Channel 0={len(ch0_rows)}, Channels A/B={len(ab_survivors)})...")
    bids = [str(b) for b in disc_ep["bench_ids"]]
    bidx = {b: i for i, b in enumerate(bids)}
    sed_groups = {k: g for k, g in disc_seds.groupby("bench_id")}

    critic_results: List[Dict[str, Any]] = []
    for idx_r, row in audit_queue.iterrows():
        bid = str(row["bench_id"])
        i = bidx[bid]
        s, e = int(disc_ep["tr_offsets"][i]), int(disc_ep["tr_offsets"][i + 1])
        t_d = disc_ep["transit_t_days"][s:e]
        psi = disc_ep["transit_scan_rad"][s:e]
        pif = disc_ep["transit_pif_al"][s:e]
        al = disc_ep["transit_al_mas"][s:e]
        err = disc_ep["transit_err_mas"][s:e]
        if len(al) < 12:
            sc, ec = int(disc_ep["ccd_offsets"][i]), int(disc_ep["ccd_offsets"][i + 1])
            t_d = disc_ep["t_days"][sc:ec]
            psi = disc_ep["scan_angle_rad"][sc:ec]
            pif = disc_ep["parallax_factor_al"][sc:ec]
            al = disc_ep["centroid_al_mas"][sc:ec]
            err = disc_ep["centroid_err_al_mas"][sc:ec]

        m1 = float(row["m1_msun"]) if np.isfinite(row["m1_msun"]) else 1.0
        orb_diag = scan_period_ecc_grid(t_d, psi, pif, al, err, m1_msun=m1)
        e_est = float(orb_diag.get("ecc", 0.35))
        dchi2_scan = float(orb_diag.get("delta_chi2_vs_scan", 0.0))
        sed_sub = sed_groups.get(bid, pd.DataFrame(columns=["lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio"]))

        # Only fetch expensive 15-control Gaia queries for targets clearing score >= 0.50 & m2_pred >= 1.2 (or top 12 Channel 0)
        do_live = (not args.skip_live_controls) and (
            (float(row["score"]) >= 0.50 and float(row["m2_pred"]) >= 1.20)
            or (str(row["channel"]) == "channel_0" and float(row["score"]) >= 0.35)
        )
        res = run_full_critic_audit(
            row=row,
            t_days=t_d,
            psi_rad=psi,
            pif_al=pif,
            al_mas=al,
            err_mas=err,
            sed_sub=sed_sub,
            p_pred=float(row["period_pred"]),
            e_pred=e_est,
            m2_pred=float(row["m2_pred"]),
            dchi2_vs_scan=dchi2_scan,
            fetch_live_controls=do_live,
        )
        res["champion_score"] = float(row["score"])
        res["champion_period_d"] = float(row["period_pred"])
        res["champion_m2_msun"] = float(row["m2_pred"])
        res["ra"] = float(row["ra"])
        res["dec"] = float(row["dec"])
        res["parallax"] = float(row["parallax"])
        res["phot_g_mean_mag"] = float(row["phot_g_mean_mag"])
        res["bp_rp"] = float(row["bp_rp"]) if np.isfinite(row["bp_rp"]) else None
        res["astro_scanangle_sig35"] = float(row["astro_scanangle_sig35"]) if np.isfinite(row["astro_scanangle_sig35"]) else None
        res["cat_period"] = float(row["cat_period"]) if np.isfinite(row["cat_period"]) else None
        res["cat_m2"] = float(row["cat_m2"]) if np.isfinite(row["cat_m2"]) else None
        critic_results.append(res)
        g = res["gates"]
        print(
            f"  [{len(critic_results)}/{len(audit_queue)}] {bid} ({row['channel']}) "
            f"score={row['score']:.3f} P={row['period_pred']:.1f}d M2={row['m2_pred']:.2f} "
            f"dBIC={res['ir_audit']['delta_bic_ir']:.1f} LOTO={g['loto_pass']} SURVIVOR={g['overall_survivor']}"
        )

    (ROOT / "data" / "critic_audit_results.json").write_text(json.dumps(critic_results, indent=2, default=str))

    # Build clean flat CSV for Channel 0 + survivors
    flat_rows = []
    for r in critic_results:
        mcmc = r["mcmc"]
        flat_rows.append(
            {
                "bench_id": r["bench_id"],
                "source_id": r["source_id"],
                "channel": r["channel"],
                "ra": r["ra"],
                "dec": r["dec"],
                "phot_g_mean_mag": r["phot_g_mean_mag"],
                "parallax_mas": r["parallax"],
                "champion_score": r["champion_score"],
                "period_pred_d": r["champion_period_d"],
                "m2_pred_msun": r["champion_m2_msun"],
                "mcmc_m2_p16": mcmc["m2_msun"]["p16"] if mcmc.get("ok") else np.nan,
                "mcmc_m2_p50": mcmc["m2_msun"]["median"] if mcmc.get("ok") else np.nan,
                "mcmc_m2_p84": mcmc["m2_msun"]["p84"] if mcmc.get("ok") else np.nan,
                "mcmc_p_p50": mcmc["period_d"]["median"] if mcmc.get("ok") else np.nan,
                "mcmc_ecc_p50": mcmc["ecc"]["median"] if mcmc.get("ok") else np.nan,
                "mcmc_prob_m2_gt_1_2": mcmc.get("prob_m2_gt_1_2", np.nan),
                "mcmc_prob_m2_gt_3_0": mcmc.get("prob_m2_gt_3_0", np.nan),
                "delta_bic_ir": r["ir_audit"]["delta_bic_ir"],
                "max_edge_excess": r["ir_audit"]["max_edge_excess_ratio"],
                "loto_max_dp_frac": r["loto"].get("loto_max_dp_frac", np.nan),
                "loto_max_dm2_frac": r["loto"].get("loto_max_dm2_frac", np.nan),
                "loto_pass": r["gates"]["loto_pass"],
                "ir_pass": r["gates"]["ir_pass_delta_bic_gt_10"],
                "mcmc_pass": r["gates"]["mcmc_pass"],
                "blend_ok": r["gates"]["blend_ok"],
                "controls_ok": r["gates"]["controls_ok"],
                "overall_survivor": r["gates"]["overall_survivor"],
                "heasarc_hit": r["archives"].get("heasarc", {}).get("heasarc_hit"),
                "ned_hit": r["archives"].get("ned", {}).get("ned_hit"),
                "arxiv_hits": r["archives"].get("arxiv_sid", {}).get("n_hits"),
                "simbad_status": r["archives"].get("simbad", {}).get("status"),
                "vsx_status": r["archives"].get("vsx", {}).get("status"),
            }
        )
    pd.DataFrame(flat_rows).to_csv(ROOT / "data" / "critic_audit_summary.csv", index=False)
    print("Phase 3 pipeline complete! Results saved under data/.")


if __name__ == "__main__":
    main()
