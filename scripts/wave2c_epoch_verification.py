#!/usr/bin/env python3
"""Wave 2C Un-Hold Pass: Live ESA Gaia DR4 EPOCH_ASTROMETRY + EPOCH_PHOTOMETRY Verification.

Executes the full 7-Gate epoch-level skeptic battery on:
  - Priority #1-3 Super-Chandrasekhar candidates:
      5400670862165771008 (cleanest period P=422.77 d, GOF=-1.132)
      2244790053399892608 (cleanest SED, precession-zone P=67.45 d stress test)
      5223559089623567616 (high-risk GOF=7.925, P=79.81 d verification)
  - Top 5 Tier 2 novel boundary candidates:
      1976285499975087744, 3715719801411960320, 1162338825994552960,
      5382685703794320768, 6810010431261026432

For each target:
  1. Fetch live Gaia DR4 EPOCH_ASTROMETRY & EPOCH_PHOTOMETRY (cached in .scratch/wave2c/cache/)
  2. CCD-to-transit outlier-clipped aggregation + multipeak/blended transit fraction audit
  3. 9-parameter scan-angle null vs orbital delta_chi2_vs_scan
  4. 4-chain Collapsed Campbell MCMC (2000 steps, 600 burn-in, per-star Lindegren ZP + +/-7% M1 sys)
  5. 200-draw Numba transit-block bootstrap + Split-Half temporal consistency
  6. 20-fold Leave-One-Transit-Out (LOTO) jackknife stability
  7. Gate 3 Gaia DR4 Epoch Photometry eclipse veto
  8. Gate 6 15 matched field-star controls (G & BP-RP matched nearby single stars, live EPOCH_ASTROMETRY)
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

socket.setdefaulttimeout(60)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from nihan_mass_lab.critic import (
    _design_matrix_9p,
    evaluate_epoch_photometry_gate,
    fit_single_star_and_scanangle,
    run_bootstrap_200_and_splithalf,
    run_campbell_mcmc,
    run_loto_jackknife,
    scan_period_ecc_grid,
    thiele_innes_to_campbell,
)
from nihan_mass_lab.gaia_client import (
    fetch_epoch_astrometry,
    fetch_epoch_photometry,
    tap_query,
)
from nihan_mass_lab.physics_solver import aggregate_clean_transits_from_ccds

import os
SCRATCH = Path(os.environ.get("NIHAN_SCRATCH_DIR", str(Path(__file__).resolve().parent.parent.parent / ".scratch" / "wave2c")))
CACHE_DIR = SCRATCH / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_IDS = [
    # Priority #1-3 Heroes
    5400670862165771008,
    2244790053399892608,
    5223559089623567616,
    # Top 5 Tier 2 Novel Boundary Candidates (highest p_gt_1p40 / m2_p05)
    1976285499975087744,
    3715719801411960320,
    1162338825994552960,
    5382685703794320768,
    6810010431261026432,
]

OUT_JSON = REPO / "data" / "wave2c_epoch_verification.json"
OUT_CSV = REPO / "data" / "wave2c_epoch_verification.csv"
OUT_NPZ = SCRATCH / "wave2c_epoch_fits.npz"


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


def _load_or_fetch_astrometry(sid: int, timeout: int = 90) -> Dict[str, Any]:
    p = CACHE_DIR / f"astro_{sid}.npz"
    if p.exists() and p.stat().st_size > 200:
        z = np.load(p, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        z.close()
        out: Dict[str, Any] = {}
        for k, v in d.items():
            if v.ndim == 0:
                out[k] = v.item()
            else:
                out[k] = v
        return out
    ep = fetch_epoch_astrometry(sid, timeout=timeout, max_retries=3)
    save_d = {k: np.asarray(v) for k, v in ep.items()}
    np.savez_compressed(p, **save_d)
    return ep


def _load_or_fetch_photometry(sid: int, timeout: int = 75) -> Dict[str, Any]:
    p = CACHE_DIR / f"phot_{sid}.npz"
    if p.exists() and p.stat().st_size > 200:
        z = np.load(p, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        z.close()
        out: Dict[str, Any] = {}
        for k, v in d.items():
            out[k] = v.item() if v.ndim == 0 else v
        return out
    ph = fetch_epoch_photometry(sid, timeout=timeout, max_retries=3)
    save_d = {k: np.asarray(v) for k, v in ph.items()}
    np.savez_compressed(p, **save_d)
    return ph


def _compute_best_9p_fit(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    p_orb: float,
    ecc: float,
    sigma_jit: float = 0.05,
) -> Dict[str, Any]:
    """Profile over M0 at fixed (P, e) to get exact 9-param chi2 and orbital AL waveform."""
    t_mean = float(np.mean(t_days))
    w = 1.0 / np.sqrt(err_mas * err_mas + max(0.005, sigma_jit) ** 2)
    yw = al_mas * w
    best_c2 = np.inf
    best_m0 = 0.0
    best_b = np.zeros(9)
    best_X = None
    for m0 in np.linspace(-np.pi, np.pi, 36, endpoint=False):
        X = _design_matrix_9p(t_days, t_mean, psi_rad, pif_al, p_orb, ecc, float(m0))
        Xw = X * w[:, None]
        b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        c2 = float(np.sum((yw - Xw @ b) ** 2))
        if c2 < best_c2:
            best_c2 = c2
            best_m0 = float(m0)
            best_b = b
            best_X = X
    # Refine M0 locally
    for m0 in np.linspace(best_m0 - np.pi / 18.0, best_m0 + np.pi / 18.0, 25):
        X = _design_matrix_9p(t_days, t_mean, psi_rad, pif_al, p_orb, ecc, float(m0))
        Xw = X * w[:, None]
        b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        c2 = float(np.sum((yw - Xw @ b) ** 2))
        if c2 < best_c2:
            best_c2 = c2
            best_m0 = float(m0)
            best_b = b
            best_X = X
    astrom_5p = best_X[:, :5] @ best_b[:5]
    orb_4p = best_X[:, 5:] @ best_b[5:]
    al_orb = al_mas - astrom_5p
    resid_9p = al_mas - best_X @ best_b
    tp_ref = float(t_mean - best_m0 * p_orb / (2.0 * np.pi))
    a0_fit, inc_fit, om_fit, Om_fit = thiele_innes_to_campbell(
        float(best_b[5]), float(best_b[6]), float(best_b[7]), float(best_b[8])
    )
    return {
        "chi2_9p": best_c2,
        "m0_best": best_m0,
        "tp_ref": tp_ref,
        "beta_9p": best_b,
        "a0_mas_fit": float(a0_fit),
        "inc_deg_fit": float(np.rad2deg(inc_fit)),
        "al_orb_mas": al_orb,
        "model_orb_mas": orb_4p,
        "resid_9p_mas": resid_9p,
    }


def _run_matched_controls(
    sid: int,
    ra_deg: float,
    dec_deg: float,
    gmag: float,
    bp_rp: float,
    p_cand: float,
    cand_dchi2_scan: float,
    n_controls: int = 15,
) -> Dict[str, Any]:
    """Fetch 15 nearby Gaia DR4 single-star controls matched in G and BP-RP with caching."""
    c_path = CACHE_DIR / f"controls_{sid}.json"
    if c_path.exists() and c_path.stat().st_size > 100:
        prev = json.loads(c_path.read_text())
        if prev.get("n_controls_fetched", 0) >= n_controls:
            # Re-evaluate controls_pass against current cand_dchi2_scan
            max_c = float(prev["control_max_dchi2_vs_scan"])
            prev["candidate_dchi2_vs_scan"] = float(cand_dchi2_scan)
            prev["controls_pass"] = bool(cand_dchi2_scan > max(20.0, 2.0 * max_c))
            return prev

    color_clause = f"AND bp_rp BETWEEN {bp_rp - 0.45:.3f} AND {bp_rp + 0.45:.3f} " if np.isfinite(bp_rp) else ""

    def _adql(rad_deg: float, use_c: bool) -> str:
        cc = color_clause if use_c else ""
        return (
            f"SELECT TOP 26 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe "
            f"FROM gaiadr4.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.2f})) "
            f"AND source_id != {int(sid)} "
            f"AND phot_g_mean_mag BETWEEN {gmag - 0.8:.3f} AND {gmag + 0.8:.3f} "
            f"{cc}"
            f"AND ruwe < 1.25 AND astrometric_matched_transits >= 20 "
            f"AND parallax > 0.2"
        )

    ctrl_df = pd.DataFrame()
    for rad_deg, use_c in [(0.45, True), (1.20, True), (2.00, False)]:
        try:
            ctrl_df = tap_query(_adql(rad_deg, use_c), timeout=35, max_retries=2)
            if len(ctrl_df) >= n_controls + 2:
                break
        except Exception:
            continue
    if ctrl_df.empty:
        return {"status": "unavailable", "n_controls_fetched": 0, "controls_pass": None}

    ctrl_sids = [int(x) for x in ctrl_df["source_id"].tolist()[: n_controls + 6]]

    def _one(csid: int) -> Optional[Dict[str, Any]]:
        try:
            ep = _load_or_fetch_astrometry(csid, timeout=60)
            if int(ep.get("n_transits", 0)) < 15:
                return None
            # Use identical clean CCD-to-transit aggregation when available
            agg = None
            if int(ep.get("n_ccd_valid", 0)) >= 20:
                agg = aggregate_clean_transits_from_ccds(
                    ep["t_days"], ep["scan_angle_rad"], ep["parallax_factor_al"],
                    ep["centroid_al_mas"], ep["centroid_err_al_mas"],
                )
            if agg is not None and agg.get("ok"):
                td, ps, pf, al, er = agg["t_days"], agg["psi_rad"], agg["pif_al"], agg["al_mas"], agg["err_mas"]
            else:
                td, ps, pf, al, er = (
                    ep["transit_t_days"], ep["transit_scan_rad"], ep["transit_pif_al"],
                    ep["transit_al_mas"], ep["transit_err_mas"],
                )
            null_s = fit_single_star_and_scanangle(td, ps, pf, al, er, sigma_jit=0.05)
            orb_s = scan_period_ecc_grid(
                td, ps, pf, al, er,
                m1_msun=1.0,
                period_grid=np.geomspace(max(25.0, 0.7 * p_cand), min(4500.0, 1.4 * p_cand), 9),
                ecc_grid=np.array([0.1, 0.4, 0.7]),
            )
            return {
                "source_id": csid,
                "n_transits": int(len(td)),
                "delta_chi2_scan": float(null_s["delta_chi2_scan"]),
                "delta_chi2_vs_scan": float(orb_s.get("delta_chi2_vs_scan", 0.0)),
                "m2_ctrl_msun": float(orb_s.get("m2_msun", 0.0)),
            }
        except Exception:
            return None

    # Gentle concurrency (max_workers=4) to keep ESA DataLink stable
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_one, ctrl_sids):
            if res is not None:
                results.append(res)
                if len(results) >= n_controls:
                    break

    if not results:
        return {"status": "unavailable", "n_controls_fetched": 0, "controls_pass": None}

    dchi2_vals = np.array([r["delta_chi2_vs_scan"] for r in results], dtype=np.float64)
    med_c = float(np.median(dchi2_vals))
    max_c = float(np.max(dchi2_vals))
    p95_c = float(np.percentile(dchi2_vals, 95.0))
    controls_pass = bool(cand_dchi2_scan > max(20.0, 2.0 * max_c))
    out = {
        "status": "ok",
        "n_controls_fetched": int(len(results)),
        "control_median_dchi2_vs_scan": med_c,
        "control_p95_dchi2_vs_scan": p95_c,
        "control_max_dchi2_vs_scan": max_c,
        "candidate_dchi2_vs_scan": float(cand_dchi2_scan),
        "ratio_cand_to_max_ctrl": float(cand_dchi2_scan / max(1e-3, max_c)),
        "controls_pass": controls_pass,
        "controls": results,
    }
    c_path.write_text(json.dumps(_clean_json(out), indent=2))
    return out


def main() -> None:
    t_start = time.perf_counter()
    cat = pd.read_csv(
        REPO / "findings_wave2" / "code" / "gaia-dr4-spherex-wave2-super-chandrasekhar-heroes" / "catalog.csv",
        dtype={"source_id": str},
    )
    cat_map = {int(r["source_id"]): r for r in cat.to_dict(orient="records")}

    # Fetch exact parallax_error from gaiadr4.nss_two_body_orbit for all 8 targets
    ids_csv = ",".join(str(x) for x in TARGET_IDS)
    print(f"[Wave 2C] Querying gaiadr4.gaia_source + nss_two_body_orbit for {len(TARGET_IDS)} targets...", flush=True)
    nss_df = tap_query(
        f"SELECT s.source_id, s.ra, s.dec, n.parallax, n.parallax_error, "
        f"n.period, n.period_error, n.eccentricity, n.eccentricity_error, n.significance "
        f"FROM gaiadr4.gaia_source AS s "
        f"JOIN gaiadr4.nss_two_body_orbit AS n ON s.source_id = n.source_id "
        f"WHERE s.source_id IN ({ids_csv})",
        timeout=35,
    )
    nss_map = {int(r["source_id"]): r for r in nss_df.to_dict(orient="records")}
    print(f"[Wave 2C] Retrieved {len(nss_map)} nss_two_body_orbit rows.", flush=True)

    # Load prior checkpoint if exists
    all_results: Dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            prev_j = json.loads(OUT_JSON.read_text())
            if isinstance(prev_j, dict) and isinstance(prev_j.get("targets"), dict):
                all_results = prev_j["targets"]
        except Exception:
            pass

    fit_arrays: Dict[str, np.ndarray] = {}

    for idx, sid in enumerate(TARGET_IDS, 1):
        ts = time.perf_counter()
        rc = cat_map[sid]
        rn = nss_map[sid]
        tier_prev = str(rc["wave2b_tier"])
        ra = float(rn["ra"])
        dec = float(rn["dec"])
        gmag = float(rc["phot_g_mean_mag"])
        bp_rp = float(rc["bp_rp"])
        m1 = float(rc["m1_msun"])
        plx_cat = float(rn["parallax"])
        plx_err = float(rn["parallax_error"])
        plx_zp = float(rc["plx_zp_mas"])
        p_cat = float(rn["period"])
        e_cat = float(rn["eccentricity"])

        print(f"\n=== [{idx}/{len(TARGET_IDS)}] Gaia DR4 {sid} ({tier_prev}, P={p_cat:.2f} d, e={e_cat:.3f}) ===", flush=True)

        # 1. Fetch live EPOCH_ASTROMETRY & EPOCH_PHOTOMETRY
        ep = _load_or_fetch_astrometry(sid, timeout=90)
        ph = _load_or_fetch_photometry(sid, timeout=75)
        n_tr_raw = int(ep.get("n_transits", 0))
        n_ccd = int(ep.get("n_ccd_valid", 0))
        frac_mp = float(np.mean(ep["transit_multipeak"])) if n_tr_raw > 0 and "transit_multipeak" in ep else 0.0
        frac_bl = float(np.mean(ep["transit_blended"])) if n_tr_raw > 0 and "transit_blended" in ep else 0.0
        print(f"  DataLink OK: n_transits={n_tr_raw}, n_ccd={n_ccd}, multipeak={frac_mp:.3f}, blended={frac_bl:.3f}, G_phot={ph.get('n_epochs_g', 0)}", flush=True)

        # 2. Clean CCD-to-transit aggregation
        agg = aggregate_clean_transits_from_ccds(
            ep["t_days"], ep["scan_angle_rad"], ep["parallax_factor_al"],
            ep["centroid_al_mas"], ep["centroid_err_al_mas"],
        )
        if agg.get("ok"):
            tr_t, tr_psi, tr_pif, tr_al, tr_err = (
                agg["t_days"], agg["psi_rad"], agg["pif_al"], agg["al_mas"], agg["err_mas"]
            )
            n_ccd_clipped = int(agg.get("n_ccd_clipped", 0))
        else:
            tr_t, tr_psi, tr_pif, tr_al, tr_err = (
                ep["transit_t_days"], ep["transit_scan_rad"], ep["transit_pif_al"],
                ep["transit_al_mas"], ep["transit_err_mas"],
            )
            n_ccd_clipped = 0

        t_span = float(np.max(tr_t) - np.min(tr_t))
        # 3. Single-star + 9-param scan-angle null vs 9-param orbital fit
        null_s = fit_single_star_and_scanangle(tr_t, tr_psi, tr_pif, tr_al, tr_err, sigma_jit=0.05)
        fit9_cat = _compute_best_9p_fit(tr_t, tr_psi, tr_pif, tr_al, tr_err, p_cat, max(0.01, min(0.94, e_cat)), sigma_jit=0.05)
        dchi2_vs_scan_cat = max(0.0, float(null_s["chi2_scan"] - fit9_cat["chi2_9p"]))
        dchi2_vs_5p_cat = max(0.0, float(null_s["chi2_5"] - fit9_cat["chi2_9p"]))
        print(f"  Scan-angle null: chi2_5={null_s['chi2_5']:.1f}, chi2_scan={null_s['chi2_scan']:.1f}, chi2_9p={fit9_cat['chi2_9p']:.1f} => dchi2_vs_scan={dchi2_vs_scan_cat:.1f}", flush=True)

        # 4. Full 4-chain Collapsed Campbell MCMC from epoch astrometry
        mcmc = run_campbell_mcmc(
            tr_t, tr_psi, tr_pif, tr_al, tr_err,
            m1_msun=m1,
            parallax_cat=plx_cat,
            parallax_err_cat=plx_err,
            p_init=p_cat,
            e_init=max(0.02, min(0.94, e_cat)),
            m0_init=fit9_cat["m0_best"],
            n_chains=4,
            n_steps=2000,
            burn_in=600,
            seed=2026 + idx,
            plx_zp_offset_mas=plx_zp,
            m1_sys_frac=0.07,
        )
        p_mc = float(mcmc["period_d"]["median"]) if mcmc.get("ok") else p_cat
        e_mc = float(mcmc["ecc"]["median"]) if mcmc.get("ok") else max(0.02, min(0.94, e_cat))
        m2_mc = float(mcmc["m2_msun"]["median"]) if mcmc.get("ok") else float(rc["m2_corr_mc_med_msun"])
        jit_mc = float(mcmc["sigma_jit_mas"]["median"]) if mcmc.get("ok") else 0.05
        rhat = float(mcmc.get("rhat_max", np.nan))
        m2_p05_comb = float(mcmc.get("m2_p05_combined", np.nan))
        p_gt_1p40 = float(mcmc.get("prob_m2_gt_1_40_combined", np.nan))
        print(
            f"  Gate 1 MCMC: P={p_mc:.2f} d (cat {p_cat:.2f}), e={e_mc:.3f} (cat {e_cat:.3f}), "
            f"M2={m2_mc:.3f} (p05_comb={m2_p05_comb:.3f}, P>1.40={p_gt_1p40:.4f}), "
            f"jit={jit_mc:.4f} mas, Rhat={rhat:.4f}",
            flush=True,
        )

        # Recompute best 9p waveform at MCMC median (P, e) for plotting & exact dchi2
        fit9_mc = _compute_best_9p_fit(tr_t, tr_psi, tr_pif, tr_al, tr_err, p_mc, max(0.01, min(0.94, e_mc)), sigma_jit=0.05)
        dchi2_vs_scan_mc = max(0.0, float(null_s["chi2_scan"] - fit9_mc["chi2_9p"]))
        dchi2_vs_scan = max(dchi2_vs_scan_cat, dchi2_vs_scan_mc)

        # 5. Gate 4a: 200-draw Transit-Block Bootstrap + Split-Half
        boot = run_bootstrap_200_and_splithalf(
            tr_t, tr_psi, tr_pif, tr_al, tr_err,
            m1_msun=m1,
            parallax_cat=plx_cat,
            parallax_err_cat=plx_err,
            p_ref=p_mc,
            e_ref=e_mc,
            tp_ref=fit9_mc["tp_ref"],
            sigma_jit=max(0.02, jit_mc),
            n_boot=200,
            plx_zp_offset_mas=plx_zp,
        )
        print(
            f"  Gate 4a Bootstrap(200)+SplitHalf: boot_pass={boot.get('boot_pass')} "
            f"(drift={boot.get('boot_drift_frac', np.nan):.3f}, collapse<1.2={boot.get('boot_collapse_frac', np.nan):.3f}, "
            f"P_med={boot.get('boot_p_med', np.nan):.2f}, M2_p05={boot.get('boot_m2_p05', np.nan):.3f}) | "
            f"splithalf={boot.get('splithalf_pass')} (h1={boot.get('half1_dchi2', np.nan):.1f}, h2={boot.get('half2_dchi2', np.nan):.1f}, rms_rat={boot.get('half_rms_ratio', np.nan):.2f})",
            flush=True,
        )

        # 6. Gate 4b: 20-fold LOTO Jackknife
        loto = run_loto_jackknife(
            tr_t, tr_psi, tr_pif, tr_al, tr_err,
            m1_msun=m1,
            parallax_cat=plx_cat + plx_zp,
            p_ref=p_mc,
            e_ref=e_mc,
            m2_ref=m2_mc,
            max_folds=20,
        )
        print(
            f"  Gate 4b LOTO(20): loto_pass={loto.get('loto_pass')} "
            f"(max_dP={loto.get('loto_max_dp_frac', np.nan):.4f}, max_dM2={loto.get('loto_max_dm2_frac', np.nan):.4f}, "
            f"min_dchi2_scan={loto.get('loto_min_dchi2_vs_scan', np.nan):.1f})",
            flush=True,
        )

        # 7. Gate 3: Gaia DR4 Epoch Photometry eclipse veto
        phot_gate = evaluate_epoch_photometry_gate(ph, p_orb=p_mc)
        print(
            f"  Gate 3 Gaia EpochPhot: {phot_gate.get('phot_verdict')} "
            f"(N_G={phot_gate.get('n_epochs_g')}, rms={phot_gate.get('g_rms_mag', np.nan):.4f} mag, "
            f"max_dip={phot_gate.get('max_eclipse_dip_mag', np.nan):.4f} mag, snr={phot_gate.get('max_eclipse_snr', np.nan):.2f})",
            flush=True,
        )

        # 8. Gate 6: 15 Matched Field-Star Controls
        controls = _run_matched_controls(
            sid, ra, dec, gmag, bp_rp, p_mc, dchi2_vs_scan, n_controls=15
        )
        print(
            f"  Gate 6 Controls({controls.get('n_controls_fetched')}): pass={controls.get('controls_pass')} "
            f"(cand_dchi2={dchi2_vs_scan:.1f} vs ctrl_med={controls.get('control_median_dchi2_vs_scan', np.nan):.1f}, "
            f"ctrl_max={controls.get('control_max_dchi2_vs_scan', np.nan):.1f})",
            flush=True,
        )

        # Evaluate strict 7-Gate Wave 2C verdict
        gate1_epoch_mcmc = bool(mcmc.get("ok") and m2_p05_comb >= 1.40 and p_gt_1p40 >= 0.95 and rhat < 1.10)
        gate1_boundary = bool(mcmc.get("ok") and m2_p05_comb >= 1.25 and p_gt_1p40 >= 0.85 and rhat < 1.10)
        gate3_phot = bool(phot_gate.get("phot_pass", True))
        gate4_boot = bool(boot.get("boot_pass", False))
        gate4_split = bool(boot.get("splithalf_pass", False))
        gate4_loto = bool(loto.get("loto_pass", False))
        gate5_sed = bool(float(rc["delta_bic_uv_ir_cons"]) >= 20.0)
        gate6_ctrl = bool(controls.get("controls_pass") is True)
        gof_ok = bool(float(rc["astrometric_gof_al"]) < 5.0)
        rv_ok = str(rc["rv_gate_wave2b"]) not in ("FAIL_RV_FLAT_VS_PRED_K1", "REFUTED_RV_INCONSISTENT", "REFUTED_SB2_LUMINOUS")
        rv_not_corrupted = str(rc["rv_gate_wave2b"]) != "RV_LOW_SNR_OUTLIER_CORRUPTED"
        mp_ok = bool(frac_mp < 0.05 and frac_bl < 0.05)

        all_7_strict = bool(
            gate1_epoch_mcmc and gate3_phot and gate4_boot and gate4_split and gate4_loto
            and gate5_sed and gate6_ctrl and gof_ok and rv_ok and rv_not_corrupted and mp_ok
        )
        epoch_verified_orbit = bool(gate4_boot and gate4_split and gate4_loto and gate6_ctrl and gate3_phot)

        if all_7_strict:
            wave2c_verdict = "GOLD_7GATE_EPOCH_CONFIRMED_SUPER_CHANDRA"
        elif epoch_verified_orbit and gate1_boundary and gof_ok and rv_ok and rv_not_corrupted:
            wave2c_verdict = "EPOCH_CONFIRMED_BOUNDARY_COMPACT_CANDIDATE"
        elif epoch_verified_orbit and (not gof_ok or not rv_not_corrupted):
            wave2c_verdict = "EPOCH_ORBIT_CONFIRMED_WITH_HIGH_RISK_FLAGS"
        else:
            fail_reasons = []
            if not gate4_boot:
                fail_reasons.append("FAIL_BOOTSTRAP")
            if not gate4_split:
                fail_reasons.append("FAIL_SPLITHALF")
            if not gate4_loto:
                fail_reasons.append("FAIL_LOTO")
            if not gate6_ctrl:
                fail_reasons.append("FAIL_CONTROLS")
            if not gate3_phot:
                fail_reasons.append("FAIL_PHOT_ECLIPSE")
            if not gate1_epoch_mcmc:
                fail_reasons.append("M2_BELOW_1.40_P05")
            if not gof_ok:
                fail_reasons.append("HIGH_GOF")
            if not rv_not_corrupted:
                fail_reasons.append("RVS_OUTLIER_CORRUPTED")
            wave2c_verdict = "REJECTED_OR_HELD:" + "+".join(fail_reasons)

        print(f"  ==> WAVE 2C VERDICT: {wave2c_verdict} ({time.perf_counter() - ts:.1f}s)", flush=True)

        # Save phased arrays for visualization
        fit_arrays[f"t_{sid}"] = tr_t
        fit_arrays[f"psi_{sid}"] = tr_psi
        fit_arrays[f"al_orb_{sid}"] = fit9_mc["al_orb_mas"]
        fit_arrays[f"model_orb_{sid}"] = fit9_mc["model_orb_mas"]
        fit_arrays[f"resid_{sid}"] = fit9_mc["resid_9p_mas"]
        fit_arrays[f"err_{sid}"] = tr_err

        all_results[str(sid)] = _clean_json({
            "source_id": sid,
            "wave2b_tier": tier_prev,
            "ra_deg": round(ra, 6),
            "dec_deg": round(dec, 6),
            "phot_g_mean_mag": round(gmag, 3),
            "m1_msun": round(m1, 3),
            "plx_cat_mas": round(plx_cat, 4),
            "plx_err_mas": round(plx_err, 4),
            "plx_zp_mas": round(plx_zp, 4),
            "period_cat_d": round(p_cat, 3),
            "ecc_cat": round(e_cat, 4),
            "astrometric_gof_al": float(rc["astrometric_gof_al"]),
            "astro_scanangle_sig35": float(rc["astro_scanangle_sig35"]),
            "rv_gate_wave2b": str(rc["rv_gate_wave2b"]),
            "delta_bic_uv_ir_cons": float(rc["delta_bic_uv_ir_cons"]),
            "n_transits_raw": n_tr_raw,
            "n_transits_clean": int(len(tr_t)),
            "n_ccd_valid": n_ccd,
            "n_ccd_clipped": n_ccd_clipped,
            "time_span_d": round(t_span, 2),
            "frac_multipeak": round(frac_mp, 4),
            "frac_blended": round(frac_bl, 4),
            "null_scan": null_s,
            "dchi2_vs_5p": round(dchi2_vs_5p_cat, 2),
            "dchi2_vs_scan": round(dchi2_vs_scan, 2),
            "mcmc_epoch": mcmc,
            "boot_splithalf": boot,
            "loto_20fold": loto,
            "gaia_epoch_phot": phot_gate,
            "neighbor_controls_15": controls,
            "gates": {
                "gate1_epoch_mcmc_super_chandra": gate1_epoch_mcmc,
                "gate1_epoch_mcmc_boundary": gate1_boundary,
                "gate3_gaia_phot_pass": gate3_phot,
                "gate4_boot_pass": gate4_boot,
                "gate4_splithalf_pass": gate4_split,
                "gate4_loto_pass": gate4_loto,
                "gate5_uv_ir_sed_pass": gate5_sed,
                "gate6_controls_15_pass": gate6_ctrl,
                "gof_lt_5": gof_ok,
                "rv_not_corrupted": rv_not_corrupted,
                "multipeak_blended_clean": mp_ok,
                "all_7_strict_pass": all_7_strict,
            },
            "wave2c_verdict": wave2c_verdict,
        })

        # Checkpoint after every target
        OUT_JSON.write_text(json.dumps({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "targets": all_results}, indent=2) + "\n")

    np.savez_compressed(OUT_NPZ, **fit_arrays)

    # Build flat summary CSV
    rows = []
    for sid in TARGET_IDS:
        d = all_results[str(sid)]
        mc = d["mcmc_epoch"]
        bt = d["boot_splithalf"]
        lt = d["loto_20fold"]
        ph = d["gaia_epoch_phot"]
        ct = d["neighbor_controls_15"]
        rows.append({
            "source_id": sid,
            "wave2b_tier": d["wave2b_tier"],
            "wave2c_verdict": d["wave2c_verdict"],
            "ra_deg": d["ra_deg"],
            "dec_deg": d["dec_deg"],
            "n_transits": d["n_transits_clean"],
            "time_span_d": d["time_span_d"],
            "frac_multipeak": d["frac_multipeak"],
            "frac_blended": d["frac_blended"],
            "period_cat_d": d["period_cat_d"],
            "period_epoch_med_d": round(float(mc["period_d"]["median"]), 2) if mc.get("ok") else None,
            "ecc_cat": d["ecc_cat"],
            "ecc_epoch_med": round(float(mc["ecc"]["median"]), 3) if mc.get("ok") else None,
            "inc_epoch_med_deg": round(float(mc["inc_deg"]["median"]), 1) if mc.get("ok") else None,
            "m2_epoch_med_msun": round(float(mc["m2_msun"]["median"]), 3) if mc.get("ok") else None,
            "m2_epoch_stat_plus": round(float(mc["m2_msun"]["p84"] - mc["m2_msun"]["median"]), 3) if mc.get("ok") else None,
            "m2_epoch_stat_minus": round(float(mc["m2_msun"]["median"] - mc["m2_msun"]["p16"]), 3) if mc.get("ok") else None,
            "m2_epoch_sys_plus": round(float(mc["m2_sys_plus_msun"]), 3) if mc.get("ok") else None,
            "m2_epoch_sys_minus": round(float(mc["m2_sys_minus_msun"]), 3) if mc.get("ok") else None,
            "m2_epoch_p05_comb": round(float(mc["m2_p05_combined"]), 3) if mc.get("ok") else None,
            "p_gt_1p40_epoch": round(float(mc["prob_m2_gt_1_40_combined"]), 5) if mc.get("ok") else None,
            "rhat_max": round(float(mc["rhat_max"]), 4) if mc.get("ok") else None,
            "sigma_jit_mas": round(float(mc["sigma_jit_mas"]["median"]), 4) if mc.get("ok") else None,
            "dchi2_vs_scan": d["dchi2_vs_scan"],
            "boot_pass": bt.get("boot_pass"),
            "boot_drift_frac": round(float(bt["boot_drift_frac"]), 4) if bt.get("ok") else None,
            "boot_collapse_frac": round(float(bt["boot_collapse_frac"]), 4) if bt.get("ok") else None,
            "boot_m2_p05": round(float(bt["boot_m2_p05"]), 3) if bt.get("ok") else None,
            "splithalf_pass": bt.get("splithalf_pass"),
            "half1_dchi2": round(float(bt["half1_dchi2"]), 1) if bt.get("half1_dchi2") is not None else None,
            "half2_dchi2": round(float(bt["half2_dchi2"]), 1) if bt.get("half2_dchi2") is not None else None,
            "half_rms_ratio": round(float(bt["half_rms_ratio"]), 2) if bt.get("half_rms_ratio") is not None else None,
            "loto_pass": lt.get("loto_pass"),
            "loto_max_dp_frac": round(float(lt["loto_max_dp_frac"]), 4) if lt.get("ok") else None,
            "loto_max_dm2_frac": round(float(lt["loto_max_dm2_frac"]), 4) if lt.get("ok") else None,
            "loto_min_dchi2_scan": round(float(lt["loto_min_dchi2_vs_scan"]), 1) if lt.get("ok") else None,
            "gaia_phot_verdict": ph.get("phot_verdict"),
            "gaia_phot_n_g": ph.get("n_epochs_g"),
            "gaia_phot_rms_mag": round(float(ph["g_rms_mag"]), 4) if ph.get("g_rms_mag") is not None else None,
            "n_controls": ct.get("n_controls_fetched"),
            "ctrl_med_dchi2": round(float(ct["control_median_dchi2_vs_scan"]), 1) if ct.get("control_median_dchi2_vs_scan") is not None else None,
            "ctrl_max_dchi2": round(float(ct["control_max_dchi2_vs_scan"]), 1) if ct.get("control_max_dchi2_vs_scan") is not None else None,
            "controls_pass": ct.get("controls_pass"),
            "astrometric_gof_al": d["astrometric_gof_al"],
            "rv_gate_wave2b": d["rv_gate_wave2b"],
            "delta_bic_uv_ir_cons": d["delta_bic_uv_ir_cons"],
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\n=== WAVE 2C EPOCH VERIFICATION COMPLETE ({time.perf_counter() - t_start:.1f}s) ===", flush=True)
    print(df_out[["source_id", "wave2c_verdict", "m2_epoch_med_msun", "m2_epoch_p05_comb", "period_epoch_med_d", "dchi2_vs_scan", "ctrl_max_dchi2", "boot_pass", "splithalf_pass", "loto_pass", "controls_pass"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
