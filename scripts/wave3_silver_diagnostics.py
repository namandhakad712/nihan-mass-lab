#!/usr/bin/env python3
"""Wave 3B Catch #3: Forensic Diagnostic on the 2 Wave 3 SILVER Watchlist Systems.

Investigates Gaia DR4 5486406346493956096 (LOTO 27.72%) and Gaia DR4 441882251351598336
(LOTO 27.44%) WITHOUT relaxing the pre-registered 25% LOTO GOLD cutoff:
  (a) Per-fold 20-fold LOTO anatomy: which exact transit / orbital phase / residual
      drove the ~27% mass swing (genuine periastron-phase leverage vs. outlier transit).
  (b) Live 15 matched nearby Gaia DR4 single-star field controls (same G and BP-RP).
  (c) Live 36"x36" optical cutouts (Pan-STARRS / DESI Legacy DR10 / DSS2-Red) and
      Gaia DR4 15" neighbor cone audit for optical blending.
"""
from __future__ import annotations

import io
import json
import math
import os
import socket
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

socket.setdefaulttimeout(30)

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("NIHAN_SCRATCH_DIR", ROOT / ".cache" / "wave3"))
CACHE = SCRATCH / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from nihan_mass_lab.gaia_client import fetch_epoch_astrometry, tap_query
from nihan_mass_lab.orbit_solver import (
    fit_single_star_and_scanangle,
    scan_period_ecc_grid,
    solve_m2_from_mass_function,
    thiele_innes_to_campbell,
)
from nihan_mass_lab.critic import _design_matrix_9p

from scipy.optimize import least_squares

SILVER_IDS = [5486406346493956096, 441882251351598336]


def load_astro(sid: int) -> Dict[str, Any]:
    p = CACHE / f"astro_{sid}.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        return {k: d[k] for k in d.files}
    parsed = fetch_epoch_astrometry(sid)
    np.savez_compressed(p, **parsed)
    return parsed


def diagnose_loto_folds(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    m1_msun: float,
    parallax_cat: float,
    p_ref: float,
    e_ref: float,
    m2_ref: float,
    max_folds: int = 20,
) -> Dict[str, Any]:
    """Run exact 20-fold chronological-block LOTO matching critic.run_loto_jackknife and record per-fold anatomy."""
    n = len(t_days)
    t_mean = float(np.mean(t_days))
    sigma_jit = 0.05
    w_all = 1.0 / np.sqrt(err_mas * err_mas + sigma_jit * sigma_jit)
    p_local = np.geomspace(max(20.0, 0.72 * p_ref), min(5000.0, 1.38 * p_ref), 17)
    e_local = np.unique(np.clip([e_ref - 0.15, e_ref, e_ref + 0.15], 0.02, 0.94))

    # Full-sample baseline fit to compute exact per-transit residuals and orbital phases
    best_c2_0, best_m0_0, best_b0 = np.inf, 0.0, np.zeros(9)
    yw_all = al_mas * w_all
    for m0 in np.linspace(-np.pi, np.pi, 36, endpoint=False):
        X = _design_matrix_9p(t_days, t_mean, psi_rad, pif_al, p_ref, e_ref, float(m0))
        Xw = X * w_all[:, None]
        b, *_ = np.linalg.lstsq(Xw, yw_all, rcond=None)
        c2 = float(np.sum((yw_all - Xw @ b) ** 2))
        if c2 < best_c2_0:
            best_c2_0, best_m0_0, best_b0 = c2, float(m0), b
    X0 = _design_matrix_9p(t_days, t_mean, psi_rad, pif_al, p_ref, e_ref, best_m0_0)
    resid0 = al_mas - X0 @ best_b0
    z_resid0 = resid0 / err_mas
    phase0 = np.mod((t_days - t_mean) / p_ref + best_m0_0 / (2.0 * np.pi), 1.0)

    order = np.argsort(t_days)
    if n <= max_folds:
        drop_groups = [[int(i)] for i in order]
    else:
        chunks = np.array_split(order, max_folds)
        drop_groups = [c.tolist() for c in chunks]

    folds: List[Dict[str, Any]] = []
    for fold_idx, drop in enumerate(drop_groups):
        mask = np.ones(n, dtype=bool)
        mask[drop] = False
        td, ps, pf, al, er = t_days[mask], psi_rad[mask], pif_al[mask], al_mas[mask], err_mas[mask]
        w = w_all[mask]
        yw = al * w

        best_c2 = np.inf
        best_P, best_e, best_m0 = p_ref, e_ref, best_m0_0
        best_b = np.zeros(9)
        for P in p_local:
            for e in e_local:
                for m0 in np.linspace(-np.pi, np.pi, 6, endpoint=False):
                    X = _design_matrix_9p(td, t_mean, ps, pf, float(P), float(e), float(m0))
                    Xw = X * w[:, None]
                    b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
                    c2 = float(np.sum((yw - Xw @ b) ** 2))
                    if c2 < best_c2:
                        best_c2 = c2
                        best_P, best_e, best_m0, best_b = float(P), float(e), float(m0), b

        e_c = float(np.clip(best_e / 0.96, 1e-3, 1.0 - 1e-3))
        th0 = np.array([math.log(best_P), math.log(e_c / (1.0 - e_c)), best_m0])

        def _res(th):
            P_t = float(np.exp(np.clip(th[0], math.log(18.0), math.log(6000.0))))
            e_t = float(0.96 / (1.0 + math.exp(-np.clip(th[1], -5.0, 4.0))))
            X = _design_matrix_9p(td, t_mean, ps, pf, P_t, e_t, float(th[2]))
            Xw = X * w[:, None]
            b_t, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            return yw - Xw @ b_t

        try:
            res = least_squares(_res, th0, max_nfev=15, xtol=1e-3, ftol=1e-3)
            P_h = float(np.exp(np.clip(res.x[0], math.log(18.0), math.log(6000.0))))
            e_h = float(0.96 / (1.0 + math.exp(-np.clip(res.x[1], -5.0, 4.0))))
            X_h = _design_matrix_9p(td, t_mean, ps, pf, P_h, e_h, float(res.x[2]))
            Xw_h = X_h * w[:, None]
            b_h, *_ = np.linalg.lstsq(Xw_h, yw, rcond=None)
            c2_h = float(np.sum((yw - Xw_h @ b_h) ** 2))
            if c2_h < best_c2:
                best_c2, best_P, best_e, best_b = c2_h, P_h, e_h, b_h
        except Exception:
            pass

        plx_h = (
            float(best_b[2])
            if (np.isfinite(best_b[2]) and np.isfinite(parallax_cat) and 0.25 * parallax_cat < best_b[2] < 2.5 * parallax_cat)
            else max(0.05, float(parallax_cat))
        )
        a0_h, _, _, _ = thiele_innes_to_campbell(float(best_b[5]), float(best_b[6]), float(best_b[7]), float(best_b[8]))
        fm_h = ((a0_h / plx_h) ** 3) / max(1e-6, (best_P / 365.25) ** 2)
        m2_h = float(solve_m2_from_mass_function(fm_h, max(0.3, m1_msun)))
        dm2_frac = abs(m2_h - m2_ref) / max(1e-6, m2_ref)
        dp_frac = abs(best_P - p_ref) / max(1e-6, p_ref)

        drop_phases = phase0[drop]
        drop_z = z_resid0[drop]
        folds.append({
            "fold_idx": int(fold_idx),
            "n_dropped": int(len(drop)),
            "t_rel_min_d": round(float(np.min(t_days[drop])), 1),
            "t_rel_max_d": round(float(np.max(t_days[drop])), 1),
            "phase_min": round(float(np.min(drop_phases)), 3),
            "phase_max": round(float(np.max(drop_phases)), 3),
            "contains_periastron": bool(np.any((drop_phases < 0.12) | (drop_phases > 0.88))),
            "max_abs_resid_sigma_in_fold": round(float(np.max(np.abs(drop_z))), 2),
            "p_drop_d": round(best_P, 3),
            "e_drop": round(best_e, 3),
            "plx_drop_mas": round(plx_h, 4),
            "a0_drop_mas": round(float(a0_h), 4),
            "m2_drop_msun": round(m2_h, 4),
            "dp_frac": round(dp_frac, 5),
            "dm2_frac": round(dm2_frac, 4),
        })

    folds_sorted = sorted(folds, key=lambda f: f["dm2_frac"], reverse=True)
    worst = folds_sorted[0]
    n_gt_20 = sum(1 for f in folds if f["dm2_frac"] > 0.20)
    n_gt_25 = sum(1 for f in folds if f["dm2_frac"] > 0.25)
    is_glitch = worst["max_abs_resid_sigma_in_fold"] >= 3.0
    plx_shift_pct = 100.0 * abs(worst["plx_drop_mas"] - parallax_cat) / max(1e-6, parallax_cat)
    if is_glitch:
        cause = (
            f"OUTLIER_TRANSIT_OR_JITTER (fold #{worst['fold_idx']} max |z|={worst['max_abs_resid_sigma_in_fold']:.1f} sigma, "
            f"plx_shift={plx_shift_pct:.1f}%, dm2={100*worst['dm2_frac']:.2f}%)"
        )
    elif worst["contains_periastron"] and e_ref >= 0.15:
        cause = (
            f"PERIASTRON_PHASE_LEVERAGE (fold #{worst['fold_idx']} spans periastron phase {worst['phase_min']:.2f}-{worst['phase_max']:.2f}, "
            f"max |z|={worst['max_abs_resid_sigma_in_fold']:.1f} sigma, dm2={100*worst['dm2_frac']:.2f}%)"
        )
    else:
        cause = (
            f"PARALLAX_ORBIT_SCAN_LEVERAGE (fold #{worst['fold_idx']} t=[{worst['t_rel_min_d']},{worst['t_rel_max_d']}]d, "
            f"plx_fit={worst['plx_drop_mas']:.3f} vs cat={parallax_cat:.3f} mas ({plx_shift_pct:.1f}% shift), "
            f"e_drop={worst['e_drop']:.3f}, max |z|={worst['max_abs_resid_sigma_in_fold']:.1f} sigma)"
        )

    return {
        "n_transits": n,
        "n_folds": len(folds),
        "p_ref_d": round(p_ref, 3),
        "e_ref": round(e_ref, 3),
        "m2_ref_msun": round(m2_ref, 4),
        "plx_cat_mas": round(parallax_cat, 4),
        "max_abs_resid_sigma_all": round(float(np.max(np.abs(z_resid0))), 2),
        "rms_resid_mas": round(float(np.sqrt(np.mean(resid0 * resid0))), 4),
        "max_dm2_frac_reproduced": worst["dm2_frac"],
        "n_folds_gt_20pct": n_gt_20,
        "n_folds_gt_25pct": n_gt_25,
        "worst_fold": worst,
        "second_worst_fold": folds_sorted[1],
        "third_worst_fold": folds_sorted[2],
        "diagnosed_loto_cause": cause,
    }


def run_15_matched_controls(
    sid: int, ra_deg: float, dec_deg: float, g_mag: float, bp_rp: float, p_target: float, target_dchi2_scan: float
) -> Dict[str, Any]:
    """Fetch 15 nearby matched Gaia DR4 single-star controls and score them at target period window."""
    cdf = pd.DataFrame()
    for rad_deg, use_c in [(0.45, True), (1.20, True), (1.50, False)]:
        c_clause = f"AND bp_rp BETWEEN {bp_rp - 0.45:.3f} AND {bp_rp + 0.45:.3f} " if use_c else ""
        adql = (
            f"SELECT TOP 25 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe "
            f"FROM gaiadr4.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.2f})) "
            f"AND source_id != {int(sid)} "
            f"AND phot_g_mean_mag BETWEEN {g_mag - 0.8:.3f} AND {g_mag + 0.8:.3f} "
            f"{c_clause}"
            f"AND ruwe < 1.25 AND astrometric_matched_transits >= 20 AND parallax > 0.2"
        )
        try:
            cdf = tap_query(adql, timeout=45, max_retries=4)
            if len(cdf) >= 15:
                break
        except Exception:
            continue
    ctrl_ids = [int(x) for x in cdf["source_id"].tolist()][:18] if len(cdf) > 0 else []
    p_lo = max(25.0, 0.75 * p_target)
    p_hi = min(3500.0, 1.35 * p_target)
    p_grid = np.geomspace(p_lo, p_hi, 28)

    def _eval_one(csid: int) -> Tuple[int, float, int]:
        try:
            cp = CACHE / f"ctrl_{csid}.npz"
            if cp.exists():
                d = np.load(cp, allow_pickle=True)
                astro = {k: d[k] for k in d.files}
            else:
                astro = fetch_epoch_astrometry(csid, timeout=60, max_retries=3)
                if astro.get("n_transits", 0) >= 20:
                    np.savez_compressed(cp, **astro)
            if int(astro.get("n_transits", 0)) < 25:
                return csid, float("nan"), 0
            t = np.asarray(astro["transit_t_days"], dtype=np.float64)
            psi = np.asarray(astro["transit_scan_rad"], dtype=np.float64)
            pif = np.asarray(astro["transit_pif_al"], dtype=np.float64)
            al = np.asarray(astro["transit_al_mas"], dtype=np.float64)
            err = np.asarray(astro["transit_err_mas"], dtype=np.float64)
            scan_res = scan_period_ecc_grid(t, psi, pif, al, err, period_grid=p_grid)
            dchi2_vs_scan = float(scan_res.get("delta_chi2_vs_scan", float("nan")))
            return csid, max(0.0, dchi2_vs_scan), len(t)
        except Exception:
            return csid, float("nan"), 0

    ctrl_vals = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_eval_one, csid) for csid in ctrl_ids]
        for f in as_completed(futs):
            csid, dc2, ntr = f.result()
            if np.isfinite(dc2) and len(ctrl_vals) < 15:
                ctrl_vals.append({"source_id": csid, "dchi2_vs_scan": round(dc2, 2), "n_transits": ntr})

    vals = [c["dchi2_vs_scan"] for c in ctrl_vals]
    med_c = float(np.median(vals)) if vals else float("nan")
    max_c = float(np.max(vals)) if vals else float("nan")
    ratio = float(target_dchi2_scan / max(1.0, max_c)) if np.isfinite(max_c) else float("nan")
    return {
        "n_controls_fetched": len(ctrl_vals),
        "target_dchi2_vs_scan": round(target_dchi2_scan, 2),
        "ctrl_median_dchi2": round(med_c, 2),
        "ctrl_max_dchi2": round(max_c, 2),
        "target_over_max_ctrl_ratio": round(ratio, 2),
        "controls_pass_gt_2x_max": bool(len(ctrl_vals) >= 10 and target_dchi2_scan > 2.0 * max_c),
        "controls": sorted(ctrl_vals, key=lambda x: x["dchi2_vs_scan"], reverse=True)[:5],
    }


def check_optical_cutout_and_neighbors(sid: int, ra_deg: float, dec_deg: float, g_mag: float) -> Dict[str, Any]:
    """Fetch 36"x36" optical cutout availability (PS1 / DESI Legacy DR10 / DSS2) + Gaia DR4 15" neighbors."""
    fov_deg = 36.0 / 3600.0
    surveys = [
        ("PS1_i", "CDS/P/PanSTARRS/DR1/i"),
        ("DESI_DR10", "CDS/P/DESI-Legacy-Surveys/DR10/color"),
        ("DSS2_red", "CDS/P/DSS2/red"),
    ]
    cutout_status: Dict[str, Any] = {}
    for key, hips in surveys:
        url = (
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
            + urllib.parse.urlencode({
                "hips": hips, "width": 180, "height": 180, "fov": f"{fov_deg:.6f}",
                "projection": "TAN", "coordsys": "icrs",
                "ra": f"{ra_deg:.6f}", "dec": f"{dec_deg:.6f}",
                "format": "jpg", "min_cut": "2%", "max_cut": "99.5%",
            })
        )
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nihan-mass-lab/1.0"}), timeout=25) as r:
                raw = r.read()
            im = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.float64)
            in_fp = bool(np.std(im) > 2.0)
            cutout_status[key] = {"http_ok": True, "in_footprint": in_fp, "std": round(float(np.std(im)), 2)}
            if in_fp:
                (CACHE / f"cutout36_{sid}_{key}.jpg").write_bytes(raw)
        except Exception as exc:
            cutout_status[key] = {"http_ok": False, "in_footprint": False, "error": str(exc)[:120]}

    # Live Gaia DR4 15" neighbor cone (sort locally in Python to avoid ADQL alias ORDER BY errors)
    adql = (
        f"SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, "
        f"DISTANCE(POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f}), POINT('ICRS', ra, dec))*3600.0 AS sep_arcsec "
        f"FROM gaiadr4.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.00417)) "
        f"AND source_id != {int(sid)}"
    )
    ndf = tap_query(adql, timeout=45, max_retries=4)
    if len(ndf) > 0 and "sep_arcsec" in ndf.columns:
        ndf = ndf.sort_values("sep_arcsec", ascending=True)
    neighbors = []
    for _, r in ndf.iterrows():
        dg = float(r["phot_g_mean_mag"]) - g_mag if pd.notna(r["phot_g_mean_mag"]) else float("nan")
        neighbors.append({
            "source_id": int(r["source_id"]),
            "sep_arcsec": round(float(r["sep_arcsec"]), 2),
            "g_mag": round(float(r["phot_g_mean_mag"]), 2) if pd.notna(r["phot_g_mean_mag"]) else None,
            "delta_g_mag": round(dg, 2) if np.isfinite(dg) else None,
        })
    return {
        "fov_arcsec": 36,
        "cutouts": cutout_status,
        "n_gaia_neighbors_15arcsec": len(neighbors),
        "closest_neighbor_arcsec": neighbors[0]["sep_arcsec"] if neighbors else None,
        "neighbors_15arcsec": neighbors[:5],
    }


def main() -> None:
    w3 = json.loads((ROOT / "data" / "wave3_epoch_verification.json").read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "silver_targets": {}}

    for sid in SILVER_IDS:
        rec = w3["targets"][str(sid)]
        print(f"\n=== SILVER DIAGNOSTIC: Gaia DR4 {sid} (G={rec['phot_g_mean_mag']}, P={rec['mcmc_epoch']['period_d']['median']:.2f} d) ===")
        astro = load_astro(sid)
        t = np.asarray(astro["transit_t_days"], dtype=np.float64)
        psi = np.asarray(astro["transit_scan_rad"], dtype=np.float64)
        pif = np.asarray(astro["transit_pif_al"], dtype=np.float64)
        al = np.asarray(astro["transit_al_mas"], dtype=np.float64)
        err = np.asarray(astro["transit_err_mas"], dtype=np.float64)

        plx_cat = float(rec["plx_cat_mas"])
        loto_diag = diagnose_loto_folds(
            t, psi, pif, al, err,
            m1_msun=float(rec["m1_msun"]),
            parallax_cat=plx_cat,
            p_ref=float(rec["mcmc_epoch"]["period_d"]["median"]),
            e_ref=float(rec["mcmc_epoch"]["ecc"]["median"]),
            m2_ref=float(rec["mcmc_epoch"]["m2_msun"]["median"]),
            max_folds=20,
        )
        print(f"  LOTO diagnosis: {loto_diag['diagnosed_loto_cause']}")
        print(f"  Worst fold: {loto_diag['worst_fold']}")
        print(f"  Max |resid/err| across all {loto_diag['n_transits']} transits: {loto_diag['max_abs_resid_sigma_all']} sigma, RMS={loto_diag['rms_resid_mas']} mas")

        ctrl_diag = run_15_matched_controls(
            sid, float(rec["ra_deg"]), float(rec["dec_deg"]),
            float(rec["phot_g_mean_mag"]), float(rec["bp_rp"]),
            float(rec["mcmc_epoch"]["period_d"]["median"]),
            float(rec["dchi2_vs_scan"]),
        )
        print(f"  15 Controls: n={ctrl_diag['n_controls_fetched']}, target={ctrl_diag['target_dchi2_vs_scan']} vs ctrl_max={ctrl_diag['ctrl_max_dchi2']} ({ctrl_diag['target_over_max_ctrl_ratio']}x), pass={ctrl_diag['controls_pass_gt_2x_max']}")

        cut_diag = check_optical_cutout_and_neighbors(sid, float(rec["ra_deg"]), float(rec["dec_deg"]), float(rec["phot_g_mean_mag"]))
        print(f"  36\" Cutouts: {cut_diag['cutouts']}")
        print(f"  15\" Neighbors ({cut_diag['n_gaia_neighbors_15arcsec']}): {cut_diag['neighbors_15arcsec'][:3]}")

        out["silver_targets"][str(sid)] = {
            "source_id": sid,
            "ra_deg": rec["ra_deg"],
            "dec_deg": rec["dec_deg"],
            "phot_g_mean_mag": rec["phot_g_mean_mag"],
            "m1_msun": rec["m1_msun"],
            "m2_epoch_med_msun": round(float(rec["mcmc_epoch"]["m2_msun"]["median"]), 3),
            "m2_p05_combined": round(float(rec["mcmc_epoch"]["m2_p05_combined"]), 3),
            "m2_iso_p05": round(float(rec["mcmc_epoch"]["m2_msun_iso_cosi"]["p05"]), 3),
            "sigma_jit_mas": round(float(rec["mcmc_epoch"]["sigma_jit_mas"]["median"]), 4),
            "delta_bic_ir": rec["sed"]["delta_bic_ir"],
            "wave3_loto_max_dm2_frac": rec["loto_20fold"]["loto_max_dm2_frac"],
            "loto_anatomy": loto_diag,
            "neighbor_controls_15": ctrl_diag,
            "optical_36arcsec_and_15arcsec_cone": cut_diag,
            "pre_registered_status": "SILVER_WATCHLIST_LOCKED (25% LOTO gate preserved; 0 new Wave 3 GOLD)",
        }

    out_path = ROOT / "data" / "wave3_silver_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({out_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
