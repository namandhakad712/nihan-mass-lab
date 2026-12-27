#!/usr/bin/env python3
"""Wave 3 Task B: 2027 Multi-Observatory Follow-Up Ephemeris, Finder Charts & Observing Package.

Propagates exact 4-chain Gaia DR4 EPOCH_ASTROMETRY Campbell MCMC posteriors into calendar
year 2027 (MJD 61406.0 to 61771.0), cross-validating epoch periastron phase against
gaiadr4.nss_two_body_orbit, computing 2027 RV quadrature UTC dates (+/- 1 sigma) for both
astrometric (omega, omega+pi) sign branches, evaluating exact dark-time airmass windows
for ARIES 3.6m DOT, IIA 2m HCT, Palomar 5m, Keck 10m, and ESO VLT 8.2m, and rendering
publication-grade 2027 RV ephemeris and 2'x2' optical finder charts.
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

socket.setdefaulttimeout(30)

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body, get_sun
from astropy.time import Time

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("NIHAN_SCRATCH_DIR", ROOT / ".cache" / "wave3"))
OBS_DIR = ROOT / "observing"
PROOFS_DIR = ROOT / "docs" / "assets" / "proofs"
OBS_DIR.mkdir(parents=True, exist_ok=True)
PROOFS_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from nihan_mass_lab.critic import (
    K1_CONV_KMS,
    _design_matrix_9p,
    _rv_curve_kms,
    _split_gelman_rubin,
)
from nihan_mass_lab.gaia_client import fetch_epoch_astrometry, tap_query
from nihan_mass_lab.orbit_solver import solve_kepler_e, solve_m2_from_mass_function, thiele_innes_to_campbell

# Gaia DR4 obs_time_tcb zero point: J2010.0 TCB = JD 2455197.5 = MJD 55197.0
GAIA_TCB_MJD0 = 55197.0
GAIA_REF_EPOCH_MJD = 57936.375  # J2017.5 = JD 2457936.875

# Exact 2027 calendar window
MJD_2027_START = Time("2027-01-01T00:00:00", scale="utc").mjd  # 61406.0
MJD_2027_END = Time("2027-12-31T23:59:59", scale="utc").mjd    # 61771.0

OBSERVATORIES = {
    "ARIES_DOT_3.6m": {
        "label": "ARIES 3.6m DOT (Devasthal)",
        "loc": EarthLocation(lat=29.3610 * u.deg, lon=79.6840 * u.deg, height=2450 * u.m),
        "utc_offset_h": 5.5,
        "inst": "TANSPEC / ADFOSC / HESP-class",
    },
    "IIA_HCT_2m": {
        "label": "IIA 2m HCT (Hanle)",
        "loc": EarthLocation(lat=32.7794 * u.deg, lon=78.9642 * u.deg, height=4500 * u.m),
        "utc_offset_h": 5.5,
        "inst": "HESP (R~30,000) / HFOSC",
    },
    "Palomar_5m": {
        "label": "Palomar 5m Hale",
        "loc": EarthLocation(lat=33.3563 * u.deg, lon=-116.8650 * u.deg, height=1712 * u.m),
        "utc_offset_h": -8.0,
        "inst": "DBSP / Chimera",
    },
    "Keck_10m": {
        "label": "Keck 10m (Maunakea)",
        "loc": EarthLocation(lat=19.8263 * u.deg, lon=-155.4744 * u.deg, height=4145 * u.m),
        "utc_offset_h": -10.0,
        "inst": "ESI (R~8,000) / HIRES",
    },
    "VLT_8.2m": {
        "label": "ESO VLT 8.2m (Paranal)",
        "loc": EarthLocation(lat=-24.6275 * u.deg, lon=-70.4044 * u.deg, height=2635 * u.m),
        "utc_offset_h": -4.0,
        "inst": "UVES / X-Shooter / ESPRESSO",
    },
}

def _load_canonical_params() -> Dict[int, Dict[str, float]]:
    """Load canonical (m1_msun, plx_zp_mas, m2_pub_msun) from Wave 2C and Wave 1 published JSONs."""
    out: Dict[int, Dict[str, float]] = {}
    w2c_path = ROOT / "data" / "wave2c_epoch_verification.json"
    w2c = json.loads(w2c_path.read_text(encoding="utf-8"))
    for sid_s in ("2244790053399892608", "5400670862165771008"):
        rec = w2c["targets"][sid_s]
        out[int(sid_s)] = {
            "m1_msun": float(rec["m1_msun"]),
            "plx_zp_mas": float(rec["plx_zp_mas"]),
            "m2_pub_msun": float(rec["mcmc_epoch"]["m2_msun"]["median"]),
            "m2_pub_p05_comb": float(rec["mcmc_epoch"]["m2_p05_combined"]),
        }
    w1_path = ROOT / "findings" / "code" / "gaia-dr4-spherex-6012744383779376640-compact-binaries" / "summary.json"
    w1 = json.loads(w1_path.read_text(encoding="utf-8"))
    for cand in w1["candidates"]:
        sid = int(cand["source_id"])
        out[sid] = {
            "m1_msun": float(cand["m1_msun"]),
            "plx_zp_mas": 0.0,  # Wave 1 published summary used raw Gaia DR4 parallax (ZP = 0.0 mas)
            "m2_pub_msun": float(cand["m2_med_msun"]),
            "m2_pub_p05_comb": float(cand["m2_p05_combined_msun"]),
        }
    return out


CANONICAL = _load_canonical_params()

TARGETS_CFG = [
    {
        "source_id": 2244790053399892608,
        "short_name": "Gaia DR4 224479...2608",
        "wave": "Wave 2C GOLD #1",
        "astro_path": SCRATCH / "cache" / "astro_2244790053399892608.npz",
        "m1_msun": CANONICAL[2244790053399892608]["m1_msun"],
        "plx_zp_mas": CANONICAL[2244790053399892608]["plx_zp_mas"],
        "m2_pub_msun": CANONICAL[2244790053399892608]["m2_pub_msun"],
        "p_init": 67.447069,
        "e_init": 0.197271,
        "priority_note": "Primary Northern-sky Super-Chandrasekhar NS candidate (ARIES DOT / IIA HCT / Keck prime target; 2.795 d TESS spot test)",
    },
    {
        "source_id": 5400670862165771008,
        "short_name": "Gaia DR4 540067...1008",
        "wave": "Wave 2C GOLD #2",
        "astro_path": SCRATCH / "cache" / "astro_5400670862165771008.npz",
        "m1_msun": CANONICAL[5400670862165771008]["m1_msun"],
        "plx_zp_mas": CANONICAL[5400670862165771008]["plx_zp_mas"],
        "m2_pub_msun": CANONICAL[5400670862165771008]["m2_pub_msun"],
        "p_init": 422.767814,
        "e_init": 0.360885,
        "priority_note": "Southern-sky Super-Chandrasekhar compact binary (VLT/Magellan prime target; orient slit PA=90 deg E-W to exclude +3.26 mag red star 5.05 arcsec N)",
    },
    {
        "source_id": 5923703183421288064,
        "short_name": "Gaia DR4 592370...8064",
        "wave": "Wave 1 GOLD",
        "astro_path": SCRATCH / "cache" / "astro_5923703183421288064.npz",
        "m1_msun": CANONICAL[5923703183421288064]["m1_msun"],
        "plx_zp_mas": CANONICAL[5923703183421288064]["plx_zp_mas"],
        "m2_pub_msun": CANONICAL[5923703183421288064]["m2_pub_msun"],
        "p_init": 1441.630920,
        "e_init": 0.017571,
        "priority_note": "Bright (G=13.84) wide-orbit K-dwarf dark companion (VLT/Magellan ESPRESSO/MIKE target; K1~4 km/s)",
    },
    {
        "source_id": 6012744383779376640,
        "short_name": "Gaia DR4 601274...6640",
        "wave": "Wave 1 (Stahl 2026 indep.)",
        "astro_path": SCRATCH / "cache" / "astro_6012744383779376640.npz",
        "m1_msun": CANONICAL[6012744383779376640]["m1_msun"],
        "plx_zp_mas": CANONICAL[6012744383779376640]["plx_zp_mas"],
        "m2_pub_msun": CANONICAL[6012744383779376640]["m2_pub_msun"],
        "p_init": 344.918,
        "e_init": 0.4071,
        "priority_note": "Bright (G=13.04) massive WD/NS candidate (independently identified by Stahl 2026, Zenodo 24910217; VLT/Magellan)",
    },
]


def load_or_fetch_astro(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = cfg["astro_path"]
    if p.exists():
        d = np.load(p, allow_pickle=True)
        return {k: d[k] for k in d.files}
    print(f"Fetching live Gaia DR4 EPOCH_ASTROMETRY for {cfg['source_id']}...")
    parsed = fetch_epoch_astrometry(int(cfg["source_id"]))
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **parsed)
    return parsed


def run_mcmc_with_draws(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    m1_msun: float,
    parallax_cat: float,
    parallax_err_cat: float,
    p_init: float,
    e_init: float,
    plx_zp_mas: float,
    n_chains: int = 4,
    n_steps: int = 2000,
    burn_in: int = 600,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact replica of critic.run_campbell_mcmc returning full posterior draw arrays."""
    rng = np.random.default_rng(seed)
    t_days = np.asarray(t_days, dtype=np.float64)
    psi_rad = np.asarray(psi_rad, dtype=np.float64)
    pif_al = np.asarray(pif_al, dtype=np.float64)
    al_mas = np.asarray(al_mas, dtype=np.float64)
    err_mas = np.asarray(err_mas, dtype=np.float64)

    t_mean = float(np.mean(t_days))
    plx_prior_val = float(parallax_cat)
    plx_sig = max(0.03, float(parallax_err_cat))
    plx_prec = 1.0 / (plx_sig * plx_sig)
    e_max = 0.97

    def _log_posterior(log_p: float, logit_e: float, m0: float, log_jit: float):
        if log_p < math.log(15.0) or log_p > math.log(6500.0):
            return -np.inf, np.zeros(9), np.eye(9)
        if logit_e < -6.0 or logit_e > 5.0:
            return -np.inf, np.zeros(9), np.eye(9)
        if log_jit < math.log(0.003) or log_jit > math.log(2.5):
            return -np.inf, np.zeros(9), np.eye(9)

        P = math.exp(log_p)
        u_e = 1.0 / (1.0 + math.exp(-logit_e))
        e = e_max * u_e
        jit = math.exp(log_jit)

        X = _design_matrix_9p(t_days, t_mean, psi_rad, pif_al, P, e, m0)
        var = err_mas * err_mas + jit * jit
        inv_var = 1.0 / var
        Xw = X * inv_var[:, None]
        H = Xw.T @ X + np.eye(9) * 1e-6
        H[2, 2] += plx_prec
        rhs = Xw.T @ al_mas
        rhs[2] += plx_prior_val * plx_prec
        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            return -np.inf, np.zeros(9), np.eye(9)

        mu = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        resid = al_mas - X @ mu
        chi2 = float(np.sum(resid * resid * inv_var)) + ((mu[2] - plx_prior_val) ** 2) * plx_prec
        log_det_H = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_det_C = float(np.sum(np.log(var)))
        log_prior = math.log(max(1e-12, u_e * (1.0 - u_e)))
        return -0.5 * (log_det_C + log_det_H + chi2) + log_prior, mu, L

    # Initial M0 grid scan at (p_init, e_init) so all chains start near the global phase mode
    m0_grid = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    e_c = float(np.clip(e_init / e_max, 0.01, 0.99))
    logit_e0 = math.log(e_c / (1.0 - e_c))
    best_m0, best_lp = 0.0, -np.inf
    for m0_try in m0_grid:
        lp_try, _, _ = _log_posterior(math.log(p_init), logit_e0, float(m0_try), math.log(0.03))
        if lp_try > best_lp:
            best_lp = lp_try
            best_m0 = float(m0_try)

    th_start = np.array([math.log(p_init), logit_e0, best_m0, math.log(0.03)], dtype=np.float64)
    base_scales = np.array([0.008, 0.08, 0.08, 0.15], dtype=np.float64)
    adapt_end = max(50, burn_in // 2)

    draws: Dict[str, List[float]] = {k: [] for k in ["P", "e", "M0", "a0", "inc", "omega", "Omega", "plx", "m2", "k1", "jit"]}
    ch_logp_all, ch_m2_all = [], []

    for c_idx in range(n_chains):
        step_scales = base_scales.copy()
        th = th_start + rng.normal(0.0, [0.003, 0.03, 0.05, 0.06])
        lp, mu, L = _log_posterior(*th)
        if not np.isfinite(lp):
            th = th_start.copy()
            lp, mu, L = _log_posterior(*th)
        acc_win = 0
        ch_lp_tr, ch_m2_tr = [], []
        for step in range(n_steps):
            prop = th + rng.normal(0.0, step_scales)
            prop[2] = float(np.mod(prop[2] + math.pi, 2.0 * math.pi) - math.pi)
            lp_p, mu_p, L_p = _log_posterior(*prop)
            if np.isfinite(lp_p) and math.log(rng.random()) < (lp_p - lp):
                th, lp, mu, L = prop, lp_p, mu_p, L_p
                acc_win += 1
            if step < adapt_end and (step + 1) % 40 == 0:
                rate = acc_win / 40.0
                if rate < 0.18:
                    step_scales *= 0.78
                elif rate > 0.42:
                    step_scales *= 1.25
                acc_win = 0
            if step >= burn_in and ((step - burn_in) % 2 == 0):
                z = rng.normal(0.0, 1.0, size=9)
                beta = mu + np.linalg.solve(L.T, z)
                P = math.exp(th[0])
                e = e_max / (1.0 + math.exp(-th[1]))
                M0 = th[2]
                jit = math.exp(th[3])
                plx_eff = float(beta[2]) + plx_zp_mas
                if plx_eff <= 0.02:
                    continue
                a0, inc, om, Om = thiele_innes_to_campbell(float(beta[5]), float(beta[6]), float(beta[7]), float(beta[8]))
                a0_au = a0 / plx_eff
                p_yr = P / 365.25
                fm = (a0_au ** 3) / (p_yr ** 2)
                m2 = solve_m2_from_mass_function(fm, m1_msun)
                k1 = K1_CONV_KMS * a0_au * abs(math.sin(inc)) / max(1e-6, P * math.sqrt(max(1e-6, 1.0 - e * e)))
                draws["P"].append(P)
                draws["e"].append(e)
                draws["M0"].append(M0)
                draws["a0"].append(a0)
                draws["inc"].append(inc)
                draws["omega"].append(om)
                draws["Omega"].append(Om)
                draws["plx"].append(plx_eff)
                draws["m2"].append(m2)
                draws["k1"].append(k1)
                draws["jit"].append(jit)
                ch_lp_tr.append(th[0])
                ch_m2_tr.append(m2)
        ch_logp_all.append(np.array(ch_lp_tr))
        ch_m2_all.append(np.array(ch_m2_tr))

    arrs = {k: np.asarray(v, dtype=np.float64) for k, v in draws.items()}
    rhat_p = _split_gelman_rubin(ch_logp_all)
    rhat_m2 = _split_gelman_rubin(ch_m2_all)
    return {
        "t_mean_rel_d": t_mean,
        "n_draws": len(arrs["P"]),
        "rhat_log_p": rhat_p,
        "rhat_m2": rhat_m2,
        "rhat_max": max(rhat_p, rhat_m2),
        "draws": arrs,
    }


def compute_2027_rv_and_quadratures(
    draws: Dict[str, np.ndarray],
    t_ref_tcb_days: float,
    t_mean_rel_d: float,
    nss_t_periastron: float,
    nss_period: float,
) -> Dict[str, Any]:
    """Propagate all MCMC draws across 2027 and compute exact quadrature UTC dates + uncertainties."""
    t_mjd_grid = np.linspace(MJD_2027_START, MJD_2027_END, 731)  # 0.5-day cadence across 2027
    t_rel_grid = (t_mjd_grid - GAIA_TCB_MJD0) - t_ref_tcb_days

    P_arr = draws["P"]
    e_arr = draws["e"]
    M0_arr = draws["M0"]
    k1_arr = draws["k1"]
    om_arr = draws["omega"]
    n_d = len(P_arr)

    # Phase cross-check against Gaia DR4 official nss_two_body_orbit.t_periastron
    # Periastron happens when 2*pi*(t_rel - t_mean)/P + M0 = 0 => t_p_rel = t_mean - M0*P/(2*pi)
    t_p_mjd_draws = GAIA_TCB_MJD0 + t_ref_tcb_days + (t_mean_rel_d - M0_arr * P_arr / (2.0 * np.pi))
    t_p_cat_mjd = GAIA_REF_EPOCH_MJD + nss_t_periastron
    # Wrapped phase difference in days
    dp_cat = ((t_p_mjd_draws - t_p_cat_mjd + 0.5 * nss_period) % nss_period) - 0.5 * nss_period
    tp_phase_diff_med_d = float(np.median(dp_cat))
    tp_phase_diff_iqr_d = float(np.percentile(dp_cat, 84) - np.percentile(dp_cat, 16)) / 2.0

    # Evaluate RV curve on 2027 grid for all posterior draws (Branch A: +omega; Branch B: omega+pi = -Branch A)
    # Note: align omega branch consistently across draws using circular reference from median (A,B,F,G)
    # Actually in Campbell MCMC, thiele_innes_to_campbell fixes Omega in [-pi/2, pi/2) or [0, pi) consistently!
    # Wait: check if omega flips by pi across draws! Let's inspect and align by circular sign if needed.
    # For pure astrometry, (omega, Omega) and (omega+pi, Omega+pi) are identical; thiele_innes_to_campbell
    # puts omega + Omega in (-pi, pi] and omega - Omega in (-pi, pi], so check if draws cluster around two antipodal modes.
    om_ref = float(np.median(om_arr))
    # Unwrap any 180-deg branch flips relative to om_ref so Branch A is coherent
    d_om = (om_arr - om_ref + np.pi) % (2.0 * np.pi) - np.pi
    om_aligned = np.where(np.abs(d_om) > 0.5 * np.pi, om_arr + np.pi, om_arr)
    om_aligned = (om_aligned + np.pi) % (2.0 * np.pi) - np.pi

    rv_mat = np.empty((n_d, len(t_rel_grid)), dtype=np.float64)
    for i in range(n_d):
        rv_mat[i] = _rv_curve_kms(t_rel_grid, t_mean_rel_d, P_arr[i], e_arr[i], M0_arr[i], k1_arr[i], om_aligned[i])

    rv_med = np.median(rv_mat, axis=0)
    rv_p16 = np.percentile(rv_mat, 16, axis=0)
    rv_p84 = np.percentile(rv_mat, 84, axis=0)
    rv_p05 = np.percentile(rv_mat, 5, axis=0)
    rv_p95 = np.percentile(rv_mat, 95, axis=0)

    # Exact analytical quadrature times per draw:
    # RV extrema occur at true anomaly nu_max = -omega (for +K1 peak) and nu_min = pi - omega (for -K1 trough).
    def _nu_to_mean_anom(nu: np.ndarray, e: np.ndarray) -> np.ndarray:
        fac = np.sqrt(np.maximum(1e-8, (1.0 - e) / np.maximum(1e-8, 1.0 + e)))
        E = 2.0 * np.arctan2(fac * np.sin(0.5 * nu), np.cos(0.5 * nu))
        return E - e * np.sin(E)

    M_qmax = _nu_to_mean_anom(-om_aligned, e_arr)          # Branch A +K1 (Branch B -K1)
    M_qmin = _nu_to_mean_anom(np.pi - om_aligned, e_arr)   # Branch A -K1 (Branch B +K1)

    # Find all quadrature epochs falling inside 2027 (MJD 61406..61771) using median draw to index cycles k
    P_med = float(np.median(P_arr))
    t0_qmax_draws = GAIA_TCB_MJD0 + t_ref_tcb_days + t_mean_rel_d + (M_qmax - M0_arr) * P_arr / (2.0 * np.pi)
    t0_qmin_draws = GAIA_TCB_MJD0 + t_ref_tcb_days + t_mean_rel_d + (M_qmin - M0_arr) * P_arr / (2.0 * np.pi)

    quads: List[Dict[str, Any]] = []
    for q_label, t0_d, sign_a in [("Q+ (Branch A max / Branch B min)", t0_qmax_draws, +1), ("Q- (Branch A min / Branch B max)", t0_qmin_draws, -1)]:
        t0_med = float(np.median(t0_d))
        k_start = int(math.floor((MJD_2027_START - t0_med) / P_med)) - 1
        k_end = int(math.ceil((MJD_2027_END - t0_med) / P_med)) + 1
        for k in range(k_start, k_end + 1):
            tk_draws = t0_d + k * P_arr
            tk_med = float(np.median(tk_draws))
            if MJD_2027_START <= tk_med <= MJD_2027_END:
                tk_sig = float(np.percentile(tk_draws, 84) - np.percentile(tk_draws, 16)) / 2.0
                # Predicted RV amplitude at this quadrature (Branch A)
                # At nu = -omega: v = K1*(1 + e*cos(omega)); at nu = pi - omega: v = K1*(-1 + e*cos(omega))
                v_q_draws = k1_arr * (sign_a + e_arr * np.cos(om_aligned))
                quads.append({
                    "quad_type": "Q+" if sign_a > 0 else "Q-",
                    "quad_label": q_label,
                    "mjd_med": tk_med,
                    "mjd_sigma_d": tk_sig,
                    "utc_date": Time(tk_med, format="mjd", scale="utc").isot[:10],
                    "rv_branchA_kms_med": float(np.median(v_q_draws)),
                    "rv_branchA_kms_sig": float(np.percentile(v_q_draws, 84) - np.percentile(v_q_draws, 16)) / 2.0,
                    "rv_branchB_kms_med": float(-np.median(v_q_draws)),
                })

    # If period > 1 yr and no quadrature fell in 2027, also record the single best 2027 max-|RV| date & nearest quadrature
    quads.sort(key=lambda x: x["mjd_med"])
    peak_2027_idx = int(np.argmax(np.abs(rv_med)))
    min_2027_idx = int(np.argmin(rv_med))
    max_2027_idx = int(np.argmax(rv_med))
    span_2027_kms = float(rv_med[max_2027_idx] - rv_med[min_2027_idx])

    return {
        "t_mjd_grid": t_mjd_grid,
        "rv_med": rv_med,
        "rv_p16": rv_p16,
        "rv_p84": rv_p84,
        "rv_p05": rv_p05,
        "rv_p95": rv_p95,
        "quadratures_2027": quads,
        "span_2027_kms": span_2027_kms,
        "t_max_2027_utc": Time(t_mjd_grid[max_2027_idx], format="mjd", scale="utc").isot[:10],
        "t_min_2027_utc": Time(t_mjd_grid[min_2027_idx], format="mjd", scale="utc").isot[:10],
        "tp_phase_diff_med_d": tp_phase_diff_med_d,
        "tp_phase_diff_sig_d": tp_phase_diff_iqr_d,
    }


def compute_2027_visibility(ra_deg: float, dec_deg: float) -> Dict[str, Any]:
    """Compute 2027 night-by-night airmass < 2.0 dark-time visibility across all 5 observatories."""
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    # Sample every 5 days across 2027, evaluating 24 hourly timestamps per night around local midnight
    sample_mjds = np.arange(MJD_2027_START + 2.0, MJD_2027_END, 5.0)
    vis: Dict[str, Any] = {}
    for obs_key, obs in OBSERVATORIES.items():
        loc = obs["loc"]
        # Local midnight in UTC is roughly (24 - utc_offset) % 24 hours; sample [-6h, +6h] at 0.5h steps
        local_mid_utc_h = (-obs["utc_offset_h"]) % 24.0
        offsets_h = np.linspace(-6.5, 6.5, 27)  # 0.5h steps
        # Vectorize all (n_nights * 27) timestamps at once for speed!
        t_mat = sample_mjds[:, None] + (local_mid_utc_h + offsets_h[None, :]) / 24.0
        times_flat = Time(t_mat.ravel(), format="mjd", scale="utc")
        frame = AltAz(obstime=times_flat, location=loc)
        sun_alt = get_sun(times_flat).transform_to(frame).alt.deg.reshape(t_mat.shape)
        tgt_alt = coord.transform_to(frame).alt.deg.reshape(t_mat.shape)

        # Astronomical twilight dark time (sun < -18 deg) & target airmass < 2.0 (alt > 30 deg)
        dark_ok = (sun_alt < -18.0) & (tgt_alt > 30.0)
        hours_per_night = np.sum(dark_ok, axis=1) * 0.5
        max_alt_dark = np.where(np.any(sun_alt < -18.0, axis=1), np.max(np.where(sun_alt < -18.0, tgt_alt, -90.0), axis=1), -90.0)
        min_airmass_dark = np.where(max_alt_dark > 5.0, 1.0 / np.sin(np.deg2rad(max_alt_dark)), np.inf)

        # Find contiguous observable windows (hours_per_night >= 1.5h)
        obs_mask = hours_per_night >= 1.5
        obs_mjds = sample_mjds[obs_mask]
        if len(obs_mjds) > 0:
            # Split into contiguous intervals (gap > 20 days)
            splits = np.where(np.diff(obs_mjds) > 20.0)[0] + 1
            chunks = np.split(obs_mjds, splits)
            windows = [
                f"{Time(c[0], format='mjd').isot[:10]} to {Time(c[-1], format='mjd').isot[:10]}"
                for c in chunks
            ]
            best_idx = int(np.argmax(hours_per_night))
            best_date = Time(sample_mjds[best_idx], format="mjd").isot[:10]
            best_hours = float(hours_per_night[best_idx])
            best_airmass = float(min_airmass_dark[best_idx])
        else:
            windows = ["Unobservable (alt < 30 deg / airmass > 2.0)"]
            best_date = "NONE"
            best_hours = 0.0
            best_airmass = float(np.min(min_airmass_dark)) if np.any(np.isfinite(min_airmass_dark)) else 99.9

        vis[obs_key] = {
            "label": obs["label"],
            "inst": obs["inst"],
            "sample_mjds": sample_mjds.tolist(),
            "hours_dark_am_lt2": hours_per_night.tolist(),
            "max_alt_dark_deg": float(np.max(max_alt_dark)),
            "best_airmass_dark": round(best_airmass, 2) if np.isfinite(best_airmass) and best_airmass < 50 else None,
            "peak_hours_per_night": round(best_hours, 1),
            "peak_date_utc": best_date,
            "windows_2027": windows,
            "observable": len(obs_mjds) > 0,
        }
    return vis


def fetch_finder_cutout_and_guide_stars(ra_deg: float, dec_deg: float, source_id: int) -> Tuple[np.ndarray, pd.DataFrame]:
    """Fetch 2'x2' DSS2-Red optical cutout via CDS HiPS2FITS + nearby Gaia DR4 offset guide stars."""
    fov_deg = 2.0 / 60.0  # 2 arcmin x 2 arcmin
    hips_url = (
        "https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
        + urllib.parse.urlencode({
            "hips": "CDS/P/DSS2/red",
            "width": 360,
            "height": 360,
            "fov": f"{fov_deg:.6f}",
            "projection": "TAN",
            "coordsys": "icrs",
            "ra": f"{ra_deg:.6f}",
            "dec": f"{dec_deg:.6f}",
            "format": "jpg",
            "min_cut": "2%",
            "max_cut": "99.5%",
            "stretch": "asinh",
        })
    )
    img_arr = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(hips_url, headers={"User-Agent": "nihan-mass-lab/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            img_arr = np.asarray(Image.open(io.BytesIO(data)).convert("L"), dtype=np.float64)
            break
        except Exception as exc:
            print(f"  HiPS2FITS attempt {attempt+1} failed for {source_id}: {exc}")
            time.sleep(2.0)

    # Fetch nearby Gaia DR4 stars within 55" for accurate offset guide-star annotation (cached locally)
    gcache = SCRATCH / "cache" / f"guides_{source_id}.csv"
    if gcache.exists() and gcache.stat().st_size > 20:
        gdf = pd.read_csv(gcache)
        return img_arr, gdf
    adql = f"""
    SELECT TOP 12 source_id, ra, dec, phot_g_mean_mag, bp_rp,
           DISTANCE(POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f}), POINT('ICRS', ra, dec))*3600.0 AS sep_arcsec
    FROM gaiadr4.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0155))
      AND phot_g_mean_mag < 16.5
    ORDER BY phot_g_mean_mag ASC
    """
    try:
        gdf = tap_query(adql, timeout=45, max_retries=6)
        if len(gdf) > 0:
            gdf.to_csv(gcache, index=False)
    except Exception as exc:
        print(f"  Guide star query failed for {source_id}: {exc}")
        gdf = pd.DataFrame()
    return img_arr, gdf


def plot_2027_rv_ephemeris(results: List[Dict[str, Any]]) -> None:
    """Render 3-panel 2027 RV Ephemeris & Multi-Observatory Visibility figure."""
    primary_3 = results[:3]
    plt.rcParams.update({"font.size": 9.5, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.2), sharex=True)
    colors_obs = {
        "ARIES_DOT_3.6m": "#1b9e77",
        "IIA_HCT_2m": "#66a61e",
        "Keck_10m": "#386cb0",
        "VLT_8.2m": "#d95f02",
    }

    for ax, res in zip(axes, primary_3):
        t_dates = [Time(m, format="mjd").to_datetime() for m in res["ephem"]["t_mjd_grid"]]
        rv_med = res["ephem"]["rv_med"]
        rv_p16 = res["ephem"]["rv_p16"]
        rv_p84 = res["ephem"]["rv_p84"]

        # Branch A (solid navy) and Branch B (dashed slate, 180-deg astrometric omega+pi flip)
        ax.fill_between(t_dates, rv_p16, rv_p84, color="#2b5c8f", alpha=0.22, label=r"Branch A ($\omega$, 16–84%)")
        ax.plot(t_dates, rv_med, color="#163a63", lw=1.8, label=r"Branch A median ($\omega$)")
        ax.plot(t_dates, -rv_med, color="#b24a2b", lw=1.3, ls="--", alpha=0.85, label=r"Branch B median ($\omega+\pi$)")
        ax.axhline(0.0, color="#888888", lw=0.7, ls=":")

        # Mark 2027 quadratures
        quads = res["ephem"]["quadratures_2027"]
        q_labeled = False
        for q in quads:
            qd = Time(q["mjd_med"], format="mjd").to_datetime()
            ax.axvline(qd, color="#c0392b", lw=0.9, ls="-.", alpha=0.55)
            y_pos = q["rv_branchA_kms_med"]
            va = "bottom" if y_pos >= 0 else "top"
            dy = 0.08 * (np.max(np.abs(rv_p84)) + 1.0) * (1 if y_pos >= 0 else -1)
            ax.scatter([qd], [y_pos], color="#c0392b", s=26, zorder=5, label="Quadrature UTC" if not q_labeled else None)
            q_labeled = True
            if len(quads) <= 4 or q["utc_date"] in ("2027-03-18", "2027-04-21", "2027-07-31", "2027-09-03", "2027-12-13"):
                ax.text(
                    qd, y_pos + dy,
                    f"{q['utc_date'][5:]}\n(±{q['mjd_sigma_d']:.1f}d)",
                    ha="center", va=va, fontsize=7.5, color="#7f1d1d",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80),
                )

        # Pad y limits dynamically and place observatory visibility bars cleanly along top
        ymax = max(float(np.max(np.abs(rv_p84))), float(np.max(np.abs(rv_p16))), 3.0) * 1.40
        ax.set_ylim(-ymax, ymax * 1.42)

        # Draw dark-time airmass<2.0 horizontal observability bars at top of panel
        y_bar_top = ymax * 1.32
        bar_step = ymax * 0.13
        obs_order = ["ARIES_DOT_3.6m", "IIA_HCT_2m", "Keck_10m", "VLT_8.2m"]
        short_lbl = {"ARIES_DOT_3.6m": "DOT", "IIA_HCT_2m": "HCT", "Keck_10m": "Keck", "VLT_8.2m": "VLT"}
        bar_idx = 0
        for ok in obs_order:
            v = res["visibility"][ok]
            if not v["observable"]:
                continue
            mjds_s = np.asarray(v["sample_mjds"])
            hrs = np.asarray(v["hours_dark_am_lt2"])
            mask = hrs >= 1.5
            y_b = y_bar_top - bar_idx * bar_step
            for j in range(len(mjds_s)):
                if mask[j]:
                    d0 = Time(mjds_s[j] - 2.5, format="mjd").to_datetime()
                    d1 = Time(mjds_s[j] + 2.5, format="mjd").to_datetime()
                    ax.plot([d0, d1], [y_b, y_b], color=colors_obs[ok], lw=4.0, solid_capstyle="butt", alpha=0.85)
            ax.text(
                Time(MJD_2027_START + 4, format="mjd").to_datetime(),
                y_b, f" {short_lbl[ok]} (am<2)",
                fontsize=7.3, va="center", ha="left", color=colors_obs[ok], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82),
            )
            bar_idx += 1

        ax.set_ylabel(r"Orbital RV $v_{\mathrm{orb}}$ (km s$^{-1}$)")
        title_str = (
            f"Gaia DR4 {res['source_id']} ({res['wave']}) | G={res['phot_g_mean_mag']:.2f}, "
            f"Dec={res['dec_deg']:+.2f}°, P={res['P_med']:.2f} d, K1={res['K1_med']:.1f} km/s"
        )
        ax.set_title(title_str, fontsize=10, fontweight="bold", loc="left", pad=4)
        ax.grid(alpha=0.25, lw=0.6)

    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 1.34), ncol=4, frameon=True, fontsize=8.2)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n2027"))
    axes[-1].set_xlabel("UTC Date in Calendar Year 2027")
    fig.suptitle("2027 Radial-Velocity Ephemerides & Observatory Windows", fontsize=12.5, fontweight="bold", y=0.988)
    fig.tight_layout(rect=[0, 0, 1, 0.955])

    png_path = PROOFS_DIR / "wave3_2027_rv_ephemeris.png"
    svg_path = PROOFS_DIR / "wave3_2027_rv_ephemeris.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 2027 RV ephemeris figure: {png_path} ({png_path.stat().st_size} B)")


def plot_finder_charts(results: List[Dict[str, Any]]) -> None:
    """Render 3-panel 2'x2' DSS2-Red optical finder charts with Gaia DR4 offset guide stars."""
    primary_3 = results[:3]
    plt.rcParams.update({"font.size": 9.0})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))

    for ax, res in zip(axes, primary_3):
        ra0, dec0 = res["ra_deg"], res["dec_deg"]
        img = res["finder_img"]
        gdf = res["guide_stars_df"]

        if img is not None:
            # HiPS2FITS default orientation: North UP, East LEFT; extent in arcsec relative to target
            # Left edge is +60" East, Right edge is -60" West; Bottom is -60" South, Top is +60" North
            ax.imshow(img, cmap="gray_r", origin="upper", extent=[60.0, -60.0, -60.0, 60.0], interpolation="nearest")
        else:
            ax.set_facecolor("#f0f0f0")
            ax.set_xlim(60.0, -60.0)
            ax.set_ylim(-60.0, 60.0)

        # Crosshair around target (gap in center so target PSF is clearly visible)
        for dx0, dx1, dy0, dy1 in [(5, 14, 0, 0), (-14, -5, 0, 0), (0, 0, 5, 14), (0, 0, -14, -5)]:
            ax.plot([dx0, dx1], [dy0, dy1], color="#e11d48", lw=1.6)
        # 10" acquisition circle
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot(10.0 * np.cos(th), 10.0 * np.sin(th), color="#e11d48", lw=0.9, ls="--", alpha=0.8)

        # Annotate top 2 bright offset guide stars (sep between 12" and 52")
        if gdf is not None and len(gdf) > 0:
            offsets = gdf[(gdf["source_id"] != res["source_id"]) & (gdf["sep_arcsec"] >= 10.0) & (gdf["sep_arcsec"] <= 52.0)].head(2)
            for idx_g, (_, grow) in enumerate(offsets.iterrows(), start=1):
                dra_arcsec = (float(grow["ra"]) - ra0) * math.cos(math.radians(dec0)) * 3600.0
                ddec_arcsec = (float(grow["dec"]) - dec0) * 3600.0
                ax.scatter([dra_arcsec], [ddec_arcsec], s=75, facecolors="none", edgecolors="#0284c7", lw=1.4)
                ax.text(
                    dra_arcsec - 3.5, ddec_arcsec + 4.0,
                    f"S{idx_g} (G={float(grow['phot_g_mean_mag']):.1f})",
                    color="#0369a1", fontsize=7.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#0284c7", lw=0.6, alpha=0.88),
                )

        # 30" scale bar at bottom-left (+52" to +22")
        ax.plot([52, 22], [-50, -50], color="#111827", lw=2.5)
        ax.text(37, -45, '30"', ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))

        # N-E compass at top-left
        ax.annotate("", xy=(46, 52), xytext=(46, 36), arrowprops=dict(arrowstyle="->", color="#111827", lw=1.3))
        ax.text(46, 54, "N", ha="center", va="bottom", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.75))
        ax.annotate("", xy=(55, 36), xytext=(46, 36), arrowprops=dict(arrowstyle="->", color="#111827", lw=1.3))
        ax.text(56.5, 36, "E", ha="right", va="center", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.75))

        ax.set_xlabel(r"$\Delta\alpha \cos\delta$ (arcsec, East left)")
        ax.set_ylabel(r"$\Delta\delta$ (arcsec, North up)")
        c_str = SkyCoord(ra0 * u.deg, dec0 * u.deg).to_string("hmsdms", precision=1)
        ax.set_title(f"Gaia DR4 {res['source_id']}\nG={res['phot_g_mean_mag']:.2f} | {c_str}", fontsize=8.8, fontweight="bold")
        ax.set_aspect("equal")

    fig.suptitle("2' × 2' Optical Finder Charts (DSS2-Red, N Up, E Left)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = OBS_DIR / "finder_charts_2027.png"
    svg_path = OBS_DIR / "finder_charts_2027.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved finder chart plate: {png_path} ({png_path.stat().st_size} B)")


def plot_wave3_sky_completeness() -> None:
    """Render 2-panel Wave 3 complete-sky funnel + LOTO vs M2_p05 comparison against Wave 2C GOLD."""
    w3_df = pd.read_csv(ROOT / "data" / "wave3_epoch_verification.csv")
    w2_df = pd.read_csv(ROOT / "data" / "wave2c_epoch_verification.csv")

    plt.rcParams.update({"font.size": 9.5, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # Left: Gaia DR4 Complete-Sky Funnel (horizontal bar, log scale)
    stages = [
        "All DR4 NSS M2 ≥ 1.4 Msun",
        "Primary M1 ≤ 1.25 Msun",
        "Main Sequence (M_G > 3.2)",
        "Dark Flux Ratio (< 0.05)",
        "Orbital GOF < 5.0 (All Sky)",
        "Wave 3 Unscanned Pool (All Tiers)",
        "Novel vs DR3/BH1-37/Skydex/BHOI",
        "SPHEREx DARK_CONFIRMED (ΔBIC≥20)",
        "Pass All 7 Epoch Gates (Wave 3 GOLD)",
    ]
    counts = [24876, 5839, 2917, 530, 487, 427, 405, 6, 0]
    y_pos = np.arange(len(stages))[::-1]
    bar_colors = ["#64748b", "#64748b", "#475569", "#334155", "#1e3a8a", "#2563eb", "#0284c7", "#0f766e", "#dc2626"]
    plot_vals = [max(c, 0.7) for c in counts]
    ax1.barh(y_pos, plot_vals, color=bar_colors, alpha=0.88, edgecolor="#0f172a", lw=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(0.5, 110000)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=8.3)
    for yp, c in zip(y_pos, counts):
        ax1.text(max(c, 0.7) * 1.22, yp, f"{c:,}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Gaia DR4 Binary Systems (log count)")
    ax1.set_title("Gaia DR4 Complete-Sky Main-Sequence Funnel", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)

    # Right: LOTO Max Mass Drift (%) vs M2 5th-Percentile Combined (Msun)
    ax2.axvspan(1.40, 2.05, ymin=0.0, ymax=25.0 / 55.0, color="#dcfce7", alpha=0.65)
    ax2.axvline(1.40, color="#15803d", ls="--", lw=1.2)
    ax2.axhline(25.0, color="#b91c1c", ls="--", lw=1.2)

    # Plot Wave 2C GOLD + Rejected 5223
    for _, r in w2_df.iterrows():
        sid = int(r["source_id"])
        m2p05 = float(r["m2_epoch_p05_comb"])
        loto_pct = float(r["loto_max_dm2_frac"]) * 100.0
        is_gold = str(r["wave2c_verdict"]).startswith("GOLD")
        if is_gold:
            ax2.scatter([m2p05], [loto_pct], s=115, marker="*", color="#15803d", edgecolor="#052e16", lw=0.9, zorder=6)
            ax2.annotate(f"W2C GOLD\n{str(sid)[-6:]}", (m2p05, loto_pct), xytext=(7, -14), textcoords="offset points", fontsize=7.8, fontweight="bold", color="#14532d")
        elif sid == 5223559089623567616:
            ax2.scatter([m2p05], [loto_pct], s=60, marker="X", color="#64748b", zorder=5)
            ax2.annotate("W2C Rej\n567616", (m2p05, loto_pct), xytext=(-46, 6), textcoords="offset points", fontsize=7.4, color="#475569")

    # Plot Wave 3 6 DARK_CONFIRMED finalists (cap LOTO at 48% with arrow note for 398878 at 208%)
    offsets_w3 = {
        5486406346493956096: (8, 5),
        441882251351598336: (-82, 8),
        398878015123536000: (8, -6),
        4770028818248089984: (-18, -16),
        5311042724422531200: (-12, 8),
        5700697039585140608: (8, -4),
    }
    for _, r in w3_df.iterrows():
        sid = int(r["source_id"])
        m2p05 = float(r["m2_epoch_p05_comb"])
        loto_raw = float(r["loto_max_dm2_frac"]) * 100.0
        loto_plot = min(loto_raw, 48.0)
        is_watch = (m2p05 >= 1.40) and (float(r["rhat_max"]) < 1.05)
        clr = "#d97706" if is_watch else "#dc2626"
        mk = "D" if is_watch else "o"
        ax2.scatter([m2p05], [loto_plot], s=65, marker=mk, color=clr, edgecolor="#1f2937", lw=0.7, zorder=5)
        lbl = f"W3 {str(sid)[-6:]}" + (" (208%↑)" if loto_raw > 50 else (" [Silver]" if is_watch else ""))
        dx, dy = offsets_w3.get(sid, (6, 4))
        ax2.annotate(lbl, (m2p05, loto_plot), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color="#78350f" if is_watch else "#7f1d1d")

    ax2.set_xlim(1.06, 1.98)
    ax2.set_ylim(0.0, 55.0)
    ax2.set_xlabel(r"Epoch MCMC $M_2$ 5th Percentile, Stat+Sys ($M_\odot$)")
    ax2.set_ylabel("20-Fold LOTO Max Mass Drift (%)")
    ax2.set_title("Wave 3 Finalists vs. Wave 2C GOLD Gate Boundary", fontsize=10, fontweight="bold")
    ax2.grid(alpha=0.25)

    # Place legend cleanly below the two panels so it never overlaps any title or data point
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#15803d", markeredgecolor="#052e16", markersize=11, label="Wave 2C GOLD (7/7 Gates Passed)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#d97706", markeredgecolor="#1f2937", markersize=7, label="Wave 3 Silver Watchlist (LOTO 27.4–27.7%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markeredgecolor="#1f2937", markersize=7, label="Wave 3 Rejected (M2_p05 < 1.40 or R-hat > 1.05)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=8.3, frameon=True)

    fig.suptitle("Wave 3 Complete-Sky Falsification & Completeness Audit", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    png_path = PROOFS_DIR / "wave3_sky_completeness_funnel.png"
    svg_path = PROOFS_DIR / "wave3_sky_completeness_funnel.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sky completeness plot: {png_path} ({png_path.stat().st_size} B)")


def main() -> None:
    t0 = time.time()
    nss_df = pd.read_csv(SCRATCH / "task_b_nss_exact.csv")
    # Also fetch NSS exact row for 6012744383779376640 if not in task_b_nss_exact.csv
    if 6012744383779376640 not in set(nss_df["source_id"].astype(int)):
        q = """
        SELECT n.source_id, n.solution_type, n.period, n.period_error, n.eccentricity, n.eccentricity_error,
               n.t_periastron, n.t_periastron_error, n.parallax AS nss_parallax, n.parallax_error AS nss_parallax_error,
               g.ra, g.dec, g.pmra, g.pmdec, g.ref_epoch, g.phot_g_mean_mag, g.bp_rp,
               g.parallax, g.parallax_error, g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits
        FROM gaiadr4.nss_two_body_orbit n
        JOIN gaiadr4.gaia_source g ON n.source_id = g.source_id
        WHERE n.source_id = 6012744383779376640
        """
        df4 = tap_query(q, timeout=45, max_retries=4)
        if len(df4) > 0:
            nss_df = pd.concat([nss_df, df4], ignore_index=True)
            nss_df.to_csv(SCRATCH / "task_b_nss_exact.csv", index=False)

    nss_map = {int(r["source_id"]): r for _, r in nss_df.iterrows()}

    results: List[Dict[str, Any]] = []
    ephem_rows: List[Dict[str, Any]] = []

    for idx, cfg in enumerate(TARGETS_CFG):
        sid = int(cfg["source_id"])
        row = nss_map[sid]
        print(f"\n=== [{idx+1}/{len(TARGETS_CFG)}] Processing Gaia DR4 {sid} ({cfg['wave']}) ===")
        astro = load_or_fetch_astro(cfg)
        t_ref = float(astro["t_ref_tcb_days"])

        plx_prior = float(row["nss_parallax"]) if pd.notna(row.get("nss_parallax")) else float(row["parallax"])
        plx_err_prior = float(row["nss_parallax_error"]) if pd.notna(row.get("nss_parallax_error")) else float(row["parallax_error"])
        mcmc = run_mcmc_with_draws(
            t_days=np.asarray(astro["transit_t_days"], dtype=np.float64),
            psi_rad=np.asarray(astro["transit_scan_rad"], dtype=np.float64),
            pif_al=np.asarray(astro["transit_pif_al"], dtype=np.float64),
            al_mas=np.asarray(astro["transit_al_mas"], dtype=np.float64),
            err_mas=np.asarray(astro["transit_err_mas"], dtype=np.float64),
            m1_msun=cfg["m1_msun"],
            parallax_cat=plx_prior,
            parallax_err_cat=plx_err_prior,
            p_init=float(row["period"]),
            e_init=float(row["eccentricity"]),
            plx_zp_mas=cfg["plx_zp_mas"],
            n_chains=4,
            n_steps=2000,
            burn_in=600,
            seed=42 + idx,
        )
        dr = mcmc["draws"]
        P_med = float(np.median(dr["P"]))
        P_sig = float(np.percentile(dr["P"], 84) - np.percentile(dr["P"], 16)) / 2.0
        e_med = float(np.median(dr["e"]))
        K1_med = float(np.median(dr["k1"]))
        K1_sig = float(np.percentile(dr["k1"], 84) - np.percentile(dr["k1"], 16)) / 2.0
        m2_med = float(np.median(dr["m2"]))
        m2_pub = float(cfg["m2_pub_msun"])
        print(f"  MCMC OK: n={mcmc['n_draws']}, Rhat={mcmc['rhat_max']:.4f}, P={P_med:.3f}+/-{P_sig:.3f}d, e={e_med:.3f}, K1={K1_med:.2f}+/-{K1_sig:.2f} km/s, M1={cfg['m1_msun']:.4f}, M2_pub={m2_pub:.3f} (ephem_fit={m2_med:.3f}) Msun")

        ephem = compute_2027_rv_and_quadratures(
            dr, t_ref, mcmc["t_mean_rel_d"], float(row["t_periastron"]), float(row["period"])
        )
        print(f"  Periastron phase check vs DR4 NSS catalog: dT_p = {ephem['tp_phase_diff_med_d']:+.2f} +/- {ephem['tp_phase_diff_sig_d']:.2f} d")
        print(f"  2027 Quadratures found: {len(ephem['quadratures_2027'])}, 2027 peak-to-peak swing: {ephem['span_2027_kms']:.2f} km/s")
        for q in ephem["quadratures_2027"]:
            print(f"    {q['quad_type']} {q['utc_date']} (MJD {q['mjd_med']:.2f} +/- {q['mjd_sigma_d']:.2f} d) | BranchA={q['rv_branchA_kms_med']:+.1f} km/s, BranchB={q['rv_branchB_kms_med']:+.1f} km/s")

        vis = compute_2027_visibility(float(row["ra"]), float(row["dec"]))
        for ok, v in vis.items():
            print(f"    {v['label']:28s}: obs={str(v['observable']):5s} | peak={v['peak_hours_per_night']:.1f}h/night (am={v['best_airmass_dark']}) | windows={'; '.join(v['windows_2027'])}")

        finder_img, guide_df = (None, pd.DataFrame())
        if idx < 3:
            finder_img, guide_df = fetch_finder_cutout_and_guide_stars(float(row["ra"]), float(row["dec"]), sid)
            print(f"  Finder cutout: {'OK ' + str(finder_img.shape) if finder_img is not None else 'FAILED'}, guide stars: {len(guide_df)}")

        # Build CSV rows: one per 2027 quadrature (or 2027 max/min extreme if P > 1 yr has 0-1 quadratures)
        q_list = ephem["quadratures_2027"]
        if not q_list:
            q_list = [{
                "quad_type": "2027_EXTREME",
                "mjd_med": float(ephem["t_mjd_grid"][int(np.argmax(np.abs(ephem["rv_med"])))]),
                "mjd_sigma_d": float("nan"),
                "utc_date": ephem["t_max_2027_utc"],
                "rv_branchA_kms_med": float(ephem["rv_med"][int(np.argmax(np.abs(ephem["rv_med"])))]),
                "rv_branchA_kms_sig": float("nan"),
                "rv_branchB_kms_med": float(-ephem["rv_med"][int(np.argmax(np.abs(ephem["rv_med"])))]),
            }]

        for q in q_list:
            # Check which observatories can observe within +/- 7 days of this quadrature
            obs_at_q = []
            for ok, v in vis.items():
                if not v["observable"]:
                    continue
                mjds_s = np.asarray(v["sample_mjds"])
                hrs = np.asarray(v["hours_dark_am_lt2"])
                near = hrs[np.abs(mjds_s - q["mjd_med"]) <= 8.0]
                if len(near) > 0 and float(np.max(near)) >= 1.5:
                    obs_at_q.append(ok)
            ephem_rows.append({
                "source_id": sid,
                "wave": cfg["wave"],
                "ra_deg": round(float(row["ra"]), 6),
                "dec_deg": round(float(row["dec"]), 6),
                "phot_g_mean_mag": round(float(row["phot_g_mean_mag"]), 3),
                "bp_rp": round(float(row["bp_rp"]), 3),
                "m1_msun": round(float(cfg["m1_msun"]), 4),
                "plx_zp_mas": round(float(cfg["plx_zp_mas"]), 4),
                "period_d_med": round(P_med, 4),
                "period_d_sig": round(P_sig, 4),
                "ecc_med": round(e_med, 4),
                "m2_med_msun": round(m2_pub, 3),
                "m2_ephem_mcmc_msun": round(m2_med, 3),
                "k1_kms_med": round(K1_med, 2),
                "k1_kms_sig": round(K1_sig, 2),
                "gamma_gaia_kms": round(float(row["radial_velocity"]), 2) if pd.notna(row["radial_velocity"]) else None,
                "quad_type": q["quad_type"],
                "quad_utc_2027": q["utc_date"],
                "quad_mjd_2027": round(q["mjd_med"], 2),
                "quad_timing_sigma_d": round(q["mjd_sigma_d"], 2) if np.isfinite(q["mjd_sigma_d"]) else None,
                "rv_orb_branchA_kms": round(q["rv_branchA_kms_med"], 2),
                "rv_orb_branchB_kms": round(q["rv_branchB_kms_med"], 2),
                "rv_2027_swing_kms": round(ephem["span_2027_kms"], 2),
                "observable_at_quad": ";".join(obs_at_q) if obs_at_q else "DAYTIME_CONJUNCTION",
                "aries_dot_windows": "; ".join(vis["ARIES_DOT_3.6m"]["windows_2027"]),
                "iia_hct_windows": "; ".join(vis["IIA_HCT_2m"]["windows_2027"]),
                "keck_windows": "; ".join(vis["Keck_10m"]["windows_2027"]),
                "vlt_windows": "; ".join(vis["VLT_8.2m"]["windows_2027"]),
            })

        results.append({
            "source_id": sid,
            "wave": cfg["wave"],
            "ra_deg": float(row["ra"]),
            "dec_deg": float(row["dec"]),
            "phot_g_mean_mag": float(row["phot_g_mean_mag"]),
            "bp_rp": float(row["bp_rp"]),
            "m1_msun": float(cfg["m1_msun"]),
            "plx_zp_mas": float(cfg["plx_zp_mas"]),
            "m2_pub_msun": m2_pub,
            "gamma_gaia_kms": float(row["radial_velocity"]) if pd.notna(row["radial_velocity"]) else None,
            "gamma_gaia_err_kms": float(row["radial_velocity_error"]) if pd.notna(row["radial_velocity_error"]) else None,
            "P_med": P_med,
            "P_sig": P_sig,
            "e_med": e_med,
            "K1_med": K1_med,
            "K1_sig": K1_sig,
            "m2_med": m2_med,
            "rhat_max": mcmc["rhat_max"],
            "ephem": ephem,
            "visibility": vis,
            "finder_img": finder_img,
            "guide_stars_df": guide_df,
            "priority_note": cfg["priority_note"],
        })

    ephem_df = pd.DataFrame(ephem_rows)
    ephem_csv = OBS_DIR / "ephemeris_2027.csv"
    ephem_df.to_csv(ephem_csv, index=False)
    print(f"\nSaved {ephem_csv} ({len(ephem_df)} quadrature rows)")

    # Save compact JSON summary (without numpy arrays) for provenance
    json_out = {}
    for res in results:
        json_out[str(res["source_id"])] = {
            "wave": res["wave"],
            "ra_deg": round(res["ra_deg"], 6),
            "dec_deg": round(res["dec_deg"], 6),
            "phot_g_mean_mag": round(res["phot_g_mean_mag"], 3),
            "m1_msun": round(res["m1_msun"], 4),
            "plx_zp_mas": round(res["plx_zp_mas"], 4),
            "P_med_d": round(res["P_med"], 4),
            "P_sig_d": round(res["P_sig"], 4),
            "e_med": round(res["e_med"], 4),
            "K1_med_kms": round(res["K1_med"], 2),
            "K1_sig_kms": round(res["K1_sig"], 2),
            "m2_med_msun": round(res["m2_pub_msun"], 3),
            "m2_ephem_mcmc_msun": round(res["m2_med"], 3),
            "rhat_max": round(res["rhat_max"], 4),
            "tp_phase_diff_vs_nss_d": round(res["ephem"]["tp_phase_diff_med_d"], 2),
            "span_2027_kms": round(res["ephem"]["span_2027_kms"], 2),
            "priority_note": res["priority_note"],
            "quadratures_2027": res["ephem"]["quadratures_2027"],
            "visibility": {
                ok: {k: v for k, v in vv.items() if k not in ("sample_mjds", "hours_dark_am_lt2")}
                for ok, vv in res["visibility"].items()
            },
            "guide_stars": (
                res["guide_stars_df"][["source_id", "ra", "dec", "phot_g_mean_mag", "sep_arcsec"]].head(5).to_dict(orient="records")
                if len(res["guide_stars_df"]) > 0 else []
            ),
        }
    (OBS_DIR / "ephemeris_2027_summary.json").write_text(json.dumps(json_out, indent=2), encoding="utf-8")

    # Render figures
    plot_2027_rv_ephemeris(results)
    plot_finder_charts(results)
    plot_wave3_sky_completeness()
    print(f"\nALL TASK B + VISUAL PROOF OUTPUTS COMPLETE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
