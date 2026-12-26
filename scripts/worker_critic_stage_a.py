#!/usr/bin/env python3
"""Parallel worker for Stage A of the 7-Gate Phase 3 Adversarial Skeptic Critic Swarm.

Runs pure-compute Gates 1 (4-chain Campbell MCMC + R-hat + isotropic cos i + K1_pred),
2 (Gaia DR4 catalog RVS consistency baseline), 4 (200-draw Numba transit-block bootstrap +
Split-Half + LOTO jackknife), and 5 (5-template SPHEREx+Gaia+2MASS+AllWISE SED veto)
across all promoted discovery candidates without requiring astropy on worker sandboxes.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nihan_mass_lab.critic import (
    evaluate_rv_gate,
    run_bootstrap_200_and_splithalf,
    run_campbell_mcmc,
    run_loto_jackknife,
)
from nihan_mass_lab.physics_solver import (
    aggregate_clean_transits_from_ccds,
    compute_ir_veto_physics,
)

PLX_ZP_OFFSET_MAS = 0.029


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def main() -> None:
    w_idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    w_tot = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", str(ROOT / ".scratch_critic_a")))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    df = pd.read_parquet(ROOT / "data" / "discovery_scored.parquet")
    prom = df[df["critic_promoted"]].reset_index(drop=True)
    seds_df = pd.read_parquet(ROOT / "data" / "discovery_seds.parquet")
    sed_groups = {str(k): g for k, g in seds_df.groupby("bench_id")}

    # Plain np.load (no mmap_mode on 9p) and pre-extract arrays once
    npz = np.load(ROOT / "data" / "discovery_epochs.npz", allow_pickle=True)
    bench_ids = [str(b) for b in npz["bench_ids"]]
    bidx = {b: i for i, b in enumerate(bench_ids)}
    ccd_offsets = np.asarray(npz["ccd_offsets"])
    t_days_all = np.asarray(npz["t_days"], dtype=np.float64)
    psi_all = np.asarray(npz["scan_angle_rad"], dtype=np.float64)
    pif_all = np.asarray(npz["parallax_factor_al"], dtype=np.float64)
    al_all = np.asarray(npz["centroid_al_mas"], dtype=np.float64)
    err_all = np.asarray(npz["centroid_err_al_mas"], dtype=np.float64)

    tr_offsets = np.asarray(npz["tr_offsets"])
    tr_t_all = np.asarray(npz["transit_t_days"], dtype=np.float64)
    tr_psi_all = np.asarray(npz["transit_scan_rad"], dtype=np.float64)
    tr_pif_all = np.asarray(npz["transit_pif_al"], dtype=np.float64)
    tr_al_all = np.asarray(npz["transit_al_mas"], dtype=np.float64)
    tr_err_all = np.asarray(npz["transit_err_mas"], dtype=np.float64)
    npz.close()

    my_indices = [i for i in range(len(prom)) if (i % w_tot) == w_idx]
    results: List[Dict[str, Any]] = []

    for row_i in my_indices:
        r = prom.iloc[row_i]
        bid = str(r["bench_id"])
        sid = int(r["source_id"])
        ch = str(r["channel"])
        ts = time.perf_counter()

        i_ep = bidx[bid]
        sc, ec = int(ccd_offsets[i_ep]), int(ccd_offsets[i_ep + 1])
        agg = None
        if (ec - sc) >= 20:
            agg = aggregate_clean_transits_from_ccds(
                t_days_all[sc:ec], psi_all[sc:ec], pif_all[sc:ec], al_all[sc:ec], err_all[sc:ec]
            )
        if agg is not None and agg.get("ok"):
            tr_t = agg["t_days"]
            tr_psi = agg["psi_rad"]
            tr_pif = agg["pif_al"]
            tr_al = agg["al_mas"]
            tr_err = agg["err_mas"]
            n_clip = int(agg.get("n_ccd_clipped", 0))
        else:
            st, et = int(tr_offsets[i_ep]), int(tr_offsets[i_ep + 1])
            tr_t, tr_psi, tr_pif, tr_al, tr_err = (
                tr_t_all[st:et], tr_psi_all[st:et], tr_pif_all[st:et], tr_al_all[st:et], tr_err_all[st:et]
            )
            n_clip = 0

        plx = float(r["parallax_used"]) if np.isfinite(r["parallax_used"]) else float(r["parallax"])
        plx_err = float(r["parallax_err_used"]) if np.isfinite(r["parallax_err_used"]) else 0.15
        if not np.isfinite(plx_err) or plx_err <= 0:
            plx_err = 0.15
        m1 = float(r["m1_msun"]) if np.isfinite(r["m1_msun"]) else 1.0
        gmag = float(r["phot_g_mean_mag"]) if np.isfinite(r["phot_g_mean_mag"]) else 14.0
        bp_rp = float(r["bp_rp"]) if np.isfinite(r["bp_rp"]) else 1.0

        # Choose orbital initialization (v2 if v2_promoted or channel_0; else v1 for v1-only promotions)
        use_v2 = bool(r["v2_promoted"]) or (ch == "channel_0") or (float(r["v2_score"]) >= float(r["v1_score"]))
        if use_v2 and np.isfinite(r["v2_period_pred"]) and r["v2_period_pred"] > 15.0:
            p_init = float(r["v2_period_pred"])
            e_init = float(r["v2_ecc_pred"]) if np.isfinite(r["v2_ecc_pred"]) else 0.35
            tp_init = float(r["v2_tp_pred"]) if np.isfinite(r["v2_tp_pred"]) else 0.0
            m2_init = float(r["v2_m2_pred"]) if np.isfinite(r["v2_m2_pred"]) else 1.5
            sig_jit = float(r["v2_sigma_jit_mas"]) if np.isfinite(r["v2_sigma_jit_mas"]) else 0.05
            init_source = "v2_physics_clean"
        else:
            p_init = float(r["v1_period_pred"]) if (np.isfinite(r["v1_period_pred"]) and r["v1_period_pred"] > 15.0) else 500.0
            e_init = 0.35
            tp_init = 0.0
            m2_init = float(r["v1_m2_pred"]) if np.isfinite(r["v1_m2_pred"]) else 1.5
            sig_jit = 0.05
            init_source = "v1_cand332"

        t_mean = float(np.mean(tr_t)) if len(tr_t) > 0 else 0.0
        m0_init = float(-2.0 * math.pi * (tp_init - t_mean) / max(1.0, p_init))

        # Gate 1: 4-chain Collapsed Campbell MCMC
        mcmc = run_campbell_mcmc(
            tr_t, tr_psi, tr_pif, tr_al, tr_err,
            m1_msun=m1,
            parallax_cat=plx,
            parallax_err_cat=plx_err,
            p_init=p_init,
            e_init=max(0.05, min(0.94, e_init)),
            m0_init=m0_init,
            n_chains=4,
            n_steps=1600,
            burn_in=500,
            seed=1000 + row_i,
            plx_zp_offset_mas=PLX_ZP_OFFSET_MAS,
        )
        p_eval = float(mcmc["period_d"]["median"]) if mcmc.get("ok") else p_init
        e_eval = float(mcmc["ecc"]["median"]) if mcmc.get("ok") else max(0.05, min(0.94, e_init))
        m2_eval = float(mcmc["m2_msun"]["median"]) if mcmc.get("ok") else m2_init
        jit_eval = float(mcmc["sigma_jit_mas"]["median"]) if mcmc.get("ok") else sig_jit

        # Gate 2: Gaia DR4 gaia_source RVS consistency baseline (orbital RVs overlaid in Stage B)
        rv_audit = evaluate_rv_gate(
            mcmc,
            radial_velocity=float(r["radial_velocity"]) if pd.notna(r["radial_velocity"]) else np.nan,
            radial_velocity_error=float(r["radial_velocity_error"]) if pd.notna(r["radial_velocity_error"]) else np.nan,
            rv_nb_transits=float(r["rv_nb_transits"]) if pd.notna(r["rv_nb_transits"]) else np.nan,
            rv_renormalised_gof=float(r["rv_renormalised_gof"]) if pd.notna(r["rv_renormalised_gof"]) else np.nan,
            rv_assumed_sb2=r["rv_assumed_sb2"] if pd.notna(r["rv_assumed_sb2"]) else False,
            rv_orbit_entry=None,
        )

        # Gate 4: 200-draw Numba transit-block bootstrap + Split-Half + LOTO jackknife
        boot_audit = run_bootstrap_200_and_splithalf(
            tr_t, tr_psi, tr_pif, tr_al, tr_err,
            m1_msun=m1,
            parallax_cat=plx,
            parallax_err_cat=plx_err,
            p_ref=p_eval,
            e_ref=e_eval,
            tp_ref=tp_init,
            sigma_jit=jit_eval,
            n_boot=200,
            plx_zp_offset_mas=PLX_ZP_OFFSET_MAS,
        )
        loto_audit = run_loto_jackknife(
            tr_t, tr_psi, tr_pif, tr_al, tr_err,
            m1_msun=m1,
            parallax_cat=plx,
            p_ref=p_eval,
            e_ref=e_eval,
            m2_ref=m2_eval,
            max_folds=20,
        )

        # Gate 5: 5-template SPHEREx + Gaia + 2MASS + AllWISE SED veto
        sed_sub = sed_groups.get(bid, pd.DataFrame())
        plx_for_sed = (float(mcmc["parallax_mas"]["median"]) if mcmc.get("ok") else (plx + PLX_ZP_OFFSET_MAS))
        if not np.isfinite(plx_for_sed) or plx_for_sed <= 0.02:
            plx_for_sed = max(0.05, plx + PLX_ZP_OFFSET_MAS) if np.isfinite(plx) else 1.0
        ir_audit = compute_ir_veto_physics(
            sed_sub,
            m2_msun=m2_eval,
            m1_msun=m1,
            parallax_mas=plx_for_sed,
            parallax_err_mas=plx_err,
            bp_rp=bp_rp,
            g_mag=gmag,
        )
        max_edge = float(sed_sub["edge_excess_ratio"].max()) if (not sed_sub.empty and "edge_excess_ratio" in sed_sub.columns) else 0.0
        ir_audit["max_edge_excess_ratio"] = max_edge

        rec = {
            "bench_id": bid,
            "source_id": sid,
            "channel": ch,
            "name": str(r["name"]),
            "ra": float(r["ra"]),
            "dec": float(r["dec"]),
            "phot_g_mean_mag": gmag,
            "bp_rp": bp_rp,
            "m1_msun": m1,
            "parallax_used": plx,
            "parallax_err_used": plx_err,
            "v1_score": float(r["v1_score"]),
            "v2_score": float(r["v2_score"]),
            "v1_promoted": bool(r["v1_promoted"]),
            "v2_promoted": bool(r["v2_promoted"]),
            "v2_dchi2_scan": float(r["v2_dchi2_scan"]),
            "v2_dbic_scan": float(r["v2_dbic_scan"]),
            "cat_solution_type": str(r["cat_solution_type"]),
            "cat_period": float(r["cat_period"]) if pd.notna(r["cat_period"]) else None,
            "cat_m2": float(r["cat_m2"]) if pd.notna(r["cat_m2"]) else None,
            "init_source": init_source,
            "n_transits_clean": int(len(tr_t)),
            "n_ccd_clipped": int(n_clip),
            "mcmc": mcmc,
            "rv_audit": rv_audit,
            "boot_audit": boot_audit,
            "loto": loto_audit,
            "ir_audit": ir_audit,
            "elapsed_s": round(time.perf_counter() - ts, 3),
        }
        results.append(_clean_json(rec))

    out_path = out_dir / f"critic_stage_a_shard_{w_idx:03d}.json"
    out_path.write_text(json.dumps(results))
    print(f"[worker {w_idx:02d}/{w_tot}] completed {len(results)} targets in {time.perf_counter() - t0:.1f}s -> {out_path.name}")


if __name__ == "__main__":
    main()
