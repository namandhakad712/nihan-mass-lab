"""Phase 3 Adversarial Skeptic Critic Swarm (7-Gate Falsification Architecture).

Gates:
  Gate 1: Collapsed 4-chain Campbell MCMC posterior (Gelman-Rubin R-hat < 1.05,
          M2 5th percentile, isotropic cos(i) reweighting, predicted RV semi-amplitude K1).
  Gate 2: Gaia DR4 Radial-Velocity consistency (all_source_rvs / rvs_two_body_orbit /
          gaia_source RV scatter & SB2 check vs predicted astrometric K1).
  Gate 3: Live Gaia DR4 EPOCH_PHOTOMETRY phase-folded & Lomb-Scargle/box-dip eclipse veto
          for inner eclipsing binaries / hierarchical triples.
  Gate 4: 200-draw Numba Transit-Block Bootstrap + LOTO jackknife + Split-Half temporal check.
  Gate 5: Multi-wavelength SPHEREx DR1 + Gaia + 2MASS + AllWISE 5-template SED veto
          (DARK_CONFIRMED / SED_UNCONSTRAINED / REFUTED_LUMINOUS_EXCESS).
  Gate 6: 15 Nearby Gaia DR4 Field-Star Controls (matched G & BP-RP) + 15" blend cone.
  Gate 7: Live Novelty & Literature Deduplication (bh_two_body_orbit, nss_two_body_orbit,
          HEASARC, NED, arXiv, Skydex, SIMBAD, VizieR VSX).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lombscargle

from nihan_mass_lab.ir_veto import compute_delta_bic_ir
from nihan_mass_lab.orbit_solver import (
    DAYS_PER_YEAR,
    fit_single_star_and_scanangle,
    scan_period_ecc_grid,
    solve_kepler_e,
    solve_m2_from_mass_function,
    thiele_innes_to_campbell,
)
from nihan_mass_lab.physics_solver import (
    compute_ir_veto_physics,
    fast_transit_bootstrap_numba,
)

AU_KM = 149597870.7
SEC_PER_DAY = 86400.0
K1_CONV_KMS = 2.0 * math.pi * AU_KM / SEC_PER_DAY  # 10879.064 km/s per (AU / day)


def _design_matrix_9p(
    t_days: np.ndarray,
    t_mean: float,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    period_d: float,
    ecc: float,
    m0: float,
) -> np.ndarray:
    t_yr = (t_days - t_mean) / DAYS_PER_YEAR
    s_psi = np.sin(psi_rad)
    c_psi = np.cos(psi_rad)
    mean_anom = 2.0 * np.pi * (t_days - t_mean) / period_d + m0
    e_anom = solve_kepler_e(mean_anom, ecc, n_iter=7)
    x = np.cos(e_anom) - ecc
    y = math.sqrt(max(1e-8, 1.0 - ecc * ecc)) * np.sin(e_anom)
    return np.column_stack(
        [s_psi, c_psi, pif_al, t_yr * s_psi, t_yr * c_psi, x * c_psi, x * s_psi, y * c_psi, y * s_psi]
    )


def _split_gelman_rubin(chains: List[np.ndarray]) -> float:
    """Compute split-chain Gelman-Rubin R-hat diagnostic across chains."""
    splits: List[np.ndarray] = []
    for ch in chains:
        arr = np.asarray(ch, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) >= 20:
            mid = len(arr) // 2
            splits.append(arr[:mid])
            splits.append(arr[mid : 2 * mid])
    if len(splits) < 2:
        return float("nan")
    n = min(len(s) for s in splits)
    if n < 10:
        return float("nan")
    mat = np.vstack([s[:n] for s in splits])
    m = mat.shape[0]
    chain_means = np.mean(mat, axis=1)
    chain_vars = np.var(mat, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if W <= 1e-14:
        return 1.0
    B = float(n * np.var(chain_means, ddof=1))
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return float(math.sqrt(max(1.0, var_hat / W)))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: List[float]) -> Dict[str, float]:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        p = np.percentile(v, qs)
    else:
        cw = cw / cw[-1]
        p = np.interp([q / 100.0 for q in qs], cw, v)
    labels = ["p05", "p16", "median", "p84", "p95"]
    return {lab: float(val) for lab, val in zip(labels, p)}


def _rv_curve_kms(
    t_days: np.ndarray,
    t_mean: float,
    period_d: float,
    ecc: float,
    m0: float,
    k1_kms: float,
    omega_rad: float,
) -> np.ndarray:
    """Compute spectroscopic radial-velocity curve v_orb(t) = K1 * (cos(nu + omega) + e cos(omega))."""
    mean_anom = 2.0 * np.pi * (t_days - t_mean) / period_d + m0
    e_anom = solve_kepler_e(mean_anom, ecc, n_iter=7)
    fac = math.sqrt(max(1e-8, (1.0 + ecc) / max(1e-8, 1.0 - ecc)))
    nu = 2.0 * np.arctan2(fac * np.sin(0.5 * e_anom), np.cos(0.5 * e_anom))
    return k1_kms * (np.cos(nu + omega_rad) + ecc * math.cos(omega_rad))


def _profiled_rv_chi2(
    rv_t: np.ndarray,
    rv_v: np.ndarray,
    rv_e: np.ndarray,
    t_mean: float,
    period_d: float,
    ecc: float,
    m0: float,
    k1_kms: float,
    omega_rad: float,
) -> Tuple[float, bool]:
    """Evaluate exact gamma-profiled RV chi2 for both omega and omega+pi branches; returns (min_chi2, flipped)."""
    inv_var = 1.0 / np.maximum(0.04, rv_e * rv_e)
    w_sum = float(np.sum(inv_var))
    best_c2 = np.inf
    best_flip = False
    for flip, om in ((False, omega_rad), (True, omega_rad + math.pi)):
        v_orb = _rv_curve_kms(rv_t, t_mean, period_d, ecc, m0, k1_kms, om)
        gamma = float(np.sum(inv_var * (rv_v - v_orb)) / max(1e-12, w_sum))
        resid = rv_v - (gamma + v_orb)
        c2 = float(np.sum(resid * resid * inv_var))
        if c2 < best_c2:
            best_c2 = c2
            best_flip = flip
    return best_c2, best_flip


def run_campbell_mcmc(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    m1_msun: float,
    parallax_cat: float,
    p_init: float,
    e_init: float,
    m0_init: float = 0.0,
    parallax_err_cat: float = 0.15,
    n_chains: int = 4,
    n_steps: int = 1200,
    burn_in: int = 400,
    seed: int = 42,
    plx_zp_offset_mas: float = 0.0,
    rv_k1_obs: Optional[float] = None,
    rv_k1_err: Optional[float] = None,
    rv_period_obs: Optional[float] = None,
    rv_period_err: Optional[float] = None,
    rv_epochs: Optional[Dict[str, np.ndarray]] = None,
    m1_sys_frac: float = 0.07,
) -> Dict[str, Any]:
    """Gate 1: Collapsed 4-chain block-Gibbs MCMC over (log_P, logit_e, M0, log_jit) + exact 9D linear draw.

    Supports true joint Astrometry + RVS likelihood (using orbital K1/P constraints and/or epoch RVs
    to break the 180-deg (omega, Omega) degeneracy) and automatically propagates +/- m1_sys_frac
    primary-mass systematics into M2 and Super-Chandrasekhar (M2_p05_comb > 1.40 Msun) classification.
    """
    rng = np.random.default_rng(seed)
    t_days = np.asarray(t_days, dtype=np.float64)
    psi_rad = np.asarray(psi_rad, dtype=np.float64)
    pif_al = np.asarray(pif_al, dtype=np.float64)
    al_mas = np.asarray(al_mas, dtype=np.float64)
    err_mas = np.asarray(err_mas, dtype=np.float64)

    t_mean = float(np.mean(t_days))
    has_plx_prior = np.isfinite(parallax_cat) and (parallax_cat > 0.02)
    plx_prior_val = float(parallax_cat) if has_plx_prior else 1.0
    plx_sig = max(0.03, float(parallax_err_cat)) if (has_plx_prior and np.isfinite(parallax_err_cat)) else 10.0
    plx_prec = (1.0 / (plx_sig * plx_sig)) if has_plx_prior else 1e-4
    e_max = 0.97

    has_rv_k1 = (
        rv_k1_obs is not None
        and np.isfinite(float(rv_k1_obs))
        and float(rv_k1_obs) > 0.0
    )
    k1_obs_val = float(rv_k1_obs) if has_rv_k1 else 0.0
    k1_obs_sig = (
        max(0.25, float(rv_k1_err))
        if (has_rv_k1 and rv_k1_err is not None and np.isfinite(float(rv_k1_err)) and float(rv_k1_err) > 0.0)
        else max(0.5, 0.10 * k1_obs_val)
    )
    has_rv_p = (
        rv_period_obs is not None
        and np.isfinite(float(rv_period_obs))
        and float(rv_period_obs) > 10.0
    )
    p_rv_val = float(rv_period_obs) if has_rv_p else 0.0
    p_rv_sig = (
        max(0.5, float(rv_period_err))
        if (has_rv_p and rv_period_err is not None and np.isfinite(float(rv_period_err)) and float(rv_period_err) > 0.0)
        else max(2.0, 0.03 * p_rv_val)
    )

    has_rv_epochs = False
    rv_t = np.array([], dtype=np.float64)
    rv_v = np.array([], dtype=np.float64)
    rv_e = np.array([], dtype=np.float64)
    if isinstance(rv_epochs, dict) and len(rv_epochs.get("t_days", [])) >= 4:
        rt = np.asarray(rv_epochs["t_days"], dtype=np.float64)
        rv = np.asarray(rv_epochs["rv_kms"], dtype=np.float64)
        re_arr = np.asarray(rv_epochs.get("rv_err_kms", np.full_like(rv, 1.0)), dtype=np.float64)
        good_rv = np.isfinite(rt) & np.isfinite(rv) & np.isfinite(re_arr) & (re_arr > 0)
        if int(np.sum(good_rv)) >= 4:
            rv_t, rv_v, rv_e = rt[good_rv], rv[good_rv], np.maximum(0.2, re_arr[good_rv])
            has_rv_epochs = True

    joint_rv_active = bool(has_rv_k1 or has_rv_epochs)

    def _log_posterior(log_p: float, logit_e: float, m0: float, log_jit: float) -> Tuple[float, np.ndarray, np.ndarray]:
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
        H = Xw.T @ X
        H += np.eye(9) * 1e-6
        if has_plx_prior:
            H[2, 2] += plx_prec
        rhs = Xw.T @ al_mas
        if has_plx_prior:
            rhs[2] += plx_prior_val * plx_prec

        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            return -np.inf, np.zeros(9), np.eye(9)

        y_tmp = np.linalg.solve(L, rhs)
        mu = np.linalg.solve(L.T, y_tmp)
        resid = al_mas - X @ mu
        chi2 = float(np.sum(resid * resid * inv_var))
        if has_plx_prior:
            chi2 += ((mu[2] - plx_prior_val) ** 2) * plx_prec

        # Joint RV likelihood terms
        chi2_rv = 0.0
        if joint_rv_active:
            plx_mu = float(mu[2]) + float(plx_zp_offset_mas)
            if plx_mu > 0.02:
                a0_mu, inc_mu, om_mu, _ = thiele_innes_to_campbell(
                    float(mu[5]), float(mu[6]), float(mu[7]), float(mu[8])
                )
                k1_mu = K1_CONV_KMS * (a0_mu / plx_mu) * abs(math.sin(inc_mu)) / max(
                    1e-6, P * math.sqrt(max(1e-6, 1.0 - e * e))
                )
                if has_rv_k1:
                    chi2_rv += ((k1_mu - k1_obs_val) / k1_obs_sig) ** 2
                if has_rv_p:
                    chi2_rv += ((P - p_rv_val) / p_rv_sig) ** 2
                if has_rv_epochs:
                    c2_ep, _ = _profiled_rv_chi2(rv_t, rv_v, rv_e, t_mean, P, e, m0, k1_mu, om_mu)
                    chi2_rv += c2_ep

        log_det_H = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_det_C = float(np.sum(np.log(var)))
        log_prior = math.log(max(1e-12, u_e * (1.0 - u_e)))
        log_post = -0.5 * (log_det_C + log_det_H + chi2 + chi2_rv) + log_prior
        return log_post, mu, L

    e_c = float(np.clip(e_init / e_max, 0.01, 0.99))
    p_start = float(p_rv_val) if (has_rv_p and abs(p_rv_val - p_init) / max(1.0, p_rv_val) < 0.35) else float(p_init)
    th_start = np.array([
        float(np.clip(math.log(max(18.0, p_start)), math.log(18.0), math.log(6000.0))),
        math.log(e_c / (1.0 - e_c)),
        float(np.mod(m0_init + np.pi, 2.0 * np.pi) - np.pi),
        math.log(0.05),
    ])

    samples_p: List[float] = []
    samples_e: List[float] = []
    samples_a0: List[float] = []
    samples_inc: List[float] = []
    samples_omega: List[float] = []
    samples_Omega: List[float] = []
    samples_plx: List[float] = []
    samples_fm: List[float] = []
    samples_m2: List[float] = []
    samples_k1: List[float] = []
    samples_jit: List[float] = []
    samples_iso_w: List[float] = []
    samples_rv_w: List[float] = []

    chain_logp_traces: List[List[float]] = []
    chain_m2_traces: List[List[float]] = []
    acc_total = 0
    prop_total = 0

    base_scales = np.array([0.025, 0.12, 0.12, 0.18], dtype=np.float64)
    adapt_end = max(50, burn_in // 2)

    for c_idx in range(n_chains):
        step_scales = base_scales.copy()
        th = th_start + rng.normal(0.0, [0.012, 0.06, 0.06, 0.08])
        lp, mu, L = _log_posterior(*th)
        if not np.isfinite(lp):
            th = th_start.copy()
            lp, mu, L = _log_posterior(*th)

        ch_logp: List[float] = []
        ch_m2: List[float] = []
        acc_win = 0

        for step in range(n_steps):
            prop = th + rng.normal(0.0, step_scales)
            prop[2] = float(np.mod(prop[2] + np.pi, 2.0 * np.pi) - np.pi)
            lp_p, mu_p, L_p = _log_posterior(*prop)
            prop_total += 1
            if np.isfinite(lp_p) and math.log(max(1e-15, float(rng.random()))) < (lp_p - lp):
                th, lp, mu, L = prop, lp_p, mu_p, L_p
                acc_total += 1
                acc_win += 1

            # Adaptive step-size tuning during first half of burn-in only (preserves ergodicity)
            if step < adapt_end and (step + 1) % 40 == 0:
                rate = acc_win / 40.0
                if rate < 0.18:
                    step_scales *= 0.72
                elif rate > 0.45:
                    step_scales *= 1.32
                step_scales = np.clip(step_scales, [0.001, 0.01, 0.01, 0.02], [0.25, 0.8, 0.8, 0.8])
                acc_win = 0

            if step >= burn_in and (step % 2 == 0):
                z = rng.normal(0.0, 1.0, size=9)
                theta_lin = mu + np.linalg.solve(L.T, z)
                P_s = math.exp(th[0])
                e_s = e_max / (1.0 + math.exp(-th[1]))
                jit_s = math.exp(th[3])
                plx_s = float(theta_lin[2]) + float(plx_zp_offset_mas)
                if plx_s <= 0.02:
                    continue
                a0_s, inc_s, om_s, Om_s = thiele_innes_to_campbell(
                    float(theta_lin[5]), float(theta_lin[6]), float(theta_lin[7]), float(theta_lin[8])
                )
                p_yr = P_s / DAYS_PER_YEAR
                f_m = ((a0_s / plx_s) ** 3) / max(1e-6, p_yr * p_yr)
                m2_s = solve_m2_from_mass_function(f_m, max(0.3, m1_msun))
                sin_i = abs(math.sin(inc_s))
                k1_s = K1_CONV_KMS * (a0_s / plx_s) * sin_i / max(1e-6, P_s * math.sqrt(max(1e-6, 1.0 - e_s * e_s)))

                # Break 180-deg (omega, Omega) degeneracy using epoch RVs when available.
                # Note: chi2_rv (both K1 and epoch RVs) is already inside _log_posterior,
                # so MCMC draws are already distributed according to the joint posterior;
                # do NOT reweight draws a second time by the RV likelihood.
                if has_rv_epochs:
                    _, flipped = _profiled_rv_chi2(rv_t, rv_v, rv_e, t_mean, P_s, e_s, th[2], k1_s, om_s)
                    if flipped:
                        om_s = (om_s + math.pi) % (2.0 * math.pi)
                        Om_s = (Om_s + math.pi) % (2.0 * math.pi)

                # Exact Thiele-Innes -> (a0, cos i, omega, Omega) Jacobian weight (separate diagnostic)
                iso_w = 1.0 / (max(a0_s, 0.05) ** 3 * max(sin_i * sin_i, 0.02))

                samples_p.append(P_s)
                samples_e.append(e_s)
                samples_a0.append(a0_s)
                samples_inc.append(math.degrees(inc_s))
                samples_omega.append(math.degrees(om_s))
                samples_Omega.append(math.degrees(Om_s))
                samples_plx.append(plx_s)
                samples_fm.append(f_m)
                samples_m2.append(m2_s)
                samples_k1.append(k1_s)
                samples_jit.append(jit_s)
                samples_iso_w.append(iso_w)
                samples_rv_w.append(1.0)
                ch_logp.append(th[0])
                ch_m2.append(m2_s)

        chain_logp_traces.append(ch_logp)
        chain_m2_traces.append(ch_m2)

    if len(samples_m2) < 20:
        return {"ok": False, "reason": "insufficient_mcmc_samples", "acceptance_rate": acc_total / max(1, prop_total)}

    def _q(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        p05, p16, p50, p84, p95 = np.percentile(a, [5.0, 16.0, 50.0, 84.0, 95.0])
        return {"p05": float(p05), "p16": float(p16), "median": float(p50), "p84": float(p84), "p95": float(p95)}

    m2_arr = np.asarray(samples_m2, dtype=np.float64)
    fm_arr = np.asarray(samples_fm, dtype=np.float64)
    w_iso = np.asarray(samples_iso_w, dtype=np.float64)
    w_iso = w_iso / max(1e-30, float(np.sum(w_iso)))
    ess_iso = float(1.0 / max(1e-30, float(np.sum(w_iso * w_iso))))
    m2_iso_q = _weighted_quantile(m2_arr, w_iso, [5.0, 16.0, 50.0, 84.0, 95.0])

    # Automatic +/- m1_sys_frac (default 7%) primary-mass systematic propagation via M2^3/(M1+M2)^2 = f_M
    m1_base = max(0.3, float(m1_msun))
    m1_lo = max(0.25, m1_base * (1.0 - float(m1_sys_frac)))
    m1_hi = m1_base * (1.0 + float(m1_sys_frac))
    m2_q = _q(samples_m2)
    fm_med = float(_q(samples_fm)["median"])
    m2_at_m1_med = solve_m2_from_mass_function(fm_med, m1_base)
    m2_at_m1_lo = solve_m2_from_mass_function(fm_med, m1_lo)
    m2_at_m1_hi = solve_m2_from_mass_function(fm_med, m1_hi)
    m2_sys_minus = float(max(0.0, m2_at_m1_med - m2_at_m1_lo))
    m2_sys_plus = float(max(0.0, m2_at_m1_hi - m2_at_m1_med))

    # Combined statistical + Gaussian M1 systematic posterior draws
    rng_sys = np.random.default_rng(seed + 9091)
    m1_draws = np.maximum(0.25, rng_sys.normal(m1_base, m1_base * float(m1_sys_frac), size=len(fm_arr)))
    m2_comb = np.array([solve_m2_from_mass_function(float(f), float(m1d)) for f, m1d in zip(fm_arr, m1_draws)], dtype=np.float64)
    m2_comb_q = {
        lab: float(v) for lab, v in zip(["p05", "p16", "median", "p84", "p95"], np.percentile(m2_comb, [5.0, 16.0, 50.0, 84.0, 95.0]))
    }
    m2_p05_combined = float(m2_comb_q["p05"])
    is_super_chandra = bool(m2_p05_combined > 1.40)

    rhat_logp = _split_gelman_rubin([np.asarray(c) for c in chain_logp_traces])
    rhat_m2 = _split_gelman_rubin([np.asarray(c) for c in chain_m2_traces])
    finite_rhats = [r for r in (rhat_logp, rhat_m2) if np.isfinite(r)]
    rhat_max = float(max(finite_rhats)) if finite_rhats else float("nan")

    return {
        "ok": True,
        "joint_rv_active": joint_rv_active,
        "rv_epochs_used": int(len(rv_t)) if has_rv_epochs else 0,
        "n_samples": int(len(m2_arr)),
        "acceptance_rate": float(acc_total / max(1, prop_total)),
        "rhat_log_p": float(rhat_logp),
        "rhat_m2": float(rhat_m2),
        "rhat_max": float(rhat_max),
        "converged_rhat_lt_1_05": bool(np.isfinite(rhat_max) and rhat_max < 1.05),
        "period_d": _q(samples_p),
        "ecc": _q(samples_e),
        "a0_mas": _q(samples_a0),
        "inc_deg": _q(samples_inc),
        "omega_deg": _q(samples_omega),
        "Omega_deg": _q(samples_Omega),
        "parallax_mas": _q(samples_plx),
        "f_m_msun": _q(samples_fm),
        "m2_msun": m2_q,
        "m2_msun_iso_cosi": m2_iso_q,
        "m2_sys_m1_frac": float(m1_sys_frac),
        "m2_sys_minus_msun": m2_sys_minus,
        "m2_sys_plus_msun": m2_sys_plus,
        "m2_msun_combined": m2_comb_q,
        "m2_p05_combined": m2_p05_combined,
        "is_super_chandrasekhar": is_super_chandra,
        "ess_iso_cosi": ess_iso,
        "K1_pred_kms": _q(samples_k1),
        "sigma_jit_mas": _q(samples_jit),
        "prob_m2_gt_1_2": float(np.mean(m2_arr >= 1.2)),
        "prob_m2_gt_1_40_combined": float(np.mean(m2_comb >= 1.40)),
        "prob_m2_gt_3_0": float(np.mean(m2_arr >= 3.0)),
        "prob_m2_gt_1_2_iso": float(np.sum(w_iso[m2_arr >= 1.2])),
        "prob_m2_gt_3_0_iso": float(np.sum(w_iso[m2_arr >= 3.0])),
    }


def evaluate_rv_gate(
    mcmc: Dict[str, Any],
    radial_velocity: float = np.nan,
    radial_velocity_error: float = np.nan,
    rv_nb_transits: float = np.nan,
    rv_renormalised_gof: float = np.nan,
    rv_assumed_sb2: Any = False,
    rv_orbit_entry: Optional[Dict[str, Any]] = None,
    rv_chisq_pvalue: float = np.nan,
    phot_g_mean_mag: float = np.nan,
    rv_nb_stat_transits: float = np.nan,
    rv_nb_stat_transits_robust: float = np.nan,
    rv_std_dev_robust: float = np.nan,
) -> Dict[str, Any]:
    """Gate 2: Gaia DR4 RV consistency check comparing astrometric K1_pred to observed RVs.

    On faint stars (G > 13.5), Gaia RVS single-transit photon noise reaches ~10-30 km/s, so
    radial_velocity_error * sqrt(N) / 1.253 alone cannot confirm orbital wobble unless
    rv_chisq_pvalue < 0.01 or rv_renormalised_gof > 3.0 demonstrates true excess variance
    AND the transit set is not corrupted by low-S/N CCF outlier spikes (>25% clipped transits).
    By contrast, a flat RVS signal well below predicted K1 remains a valid refutation because
    photon noise can only inflate, never suppress, observed velocity scatter.
    """
    if not mcmc.get("ok"):
        return {"rv_verdict": "RV_UNAVAILABLE", "rv_pass": True, "reason": "mcmc_failed"}

    k1_med = float(mcmc["K1_pred_kms"]["median"])
    k1_p05 = float(mcmc["K1_pred_kms"]["p05"])
    k1_p16 = float(mcmc["K1_pred_kms"]["p16"])
    p_med = float(mcmc["period_d"]["median"])
    e_med = float(mcmc["ecc"]["median"])

    # Expected RMS radial velocity scatter over a full orbit, damped for partial-orbit coverage (>5.5 yr)
    phase_frac = min(1.0, 1950.0 / max(1.0, p_med))
    sigma_rv_pred = k1_med * math.sqrt(max(0.1, (1.0 - 0.5 * e_med * e_med) / 2.0)) * math.sqrt(phase_frac)
    sigma_rv_pred_p05 = k1_p05 * math.sqrt(max(0.1, (1.0 - 0.5 * e_med * e_med) / 2.0)) * math.sqrt(phase_frac)

    is_sb2 = bool(rv_assumed_sb2) if (rv_assumed_sb2 is not None and not (isinstance(rv_assumed_sb2, float) and np.isnan(rv_assumed_sb2))) else False
    if is_sb2:
        return {
            "rv_verdict": "REFUTED_SB2_LUMINOUS",
            "rv_pass": False,
            "k1_pred_kms": k1_med,
            "k1_pred_p05_kms": k1_p05,
            "sigma_rv_pred_kms": sigma_rv_pred,
            "rv_assumed_sb2": True,
            "reason": "Gaia DR4 rv_assumed_sb2 flag indicates double-lined luminous spectroscopic binary",
        }

    # Check if an explicit Gaia DR4 orbital RV solution exists (rvs_two_body_orbit or bh_two_body_orbit with rv_used)
    if rv_orbit_entry and np.isfinite(float(rv_orbit_entry.get("semi_amplitude_primary", np.nan))):
        k1_obs = float(rv_orbit_entry["semi_amplitude_primary"])
        k1_obs_err = float(rv_orbit_entry.get("semi_amplitude_primary_error", 1.0) or 1.0)
        p_rv = float(rv_orbit_entry.get("period", np.nan))
        p_match = (not np.isfinite(p_rv)) or (abs(p_rv - p_med) / max(1.0, p_med) < 0.20)
        k1_ratio = k1_obs / max(0.5, k1_med)
        k1_z = abs(k1_obs - k1_med) / max(1.0, k1_obs_err, 0.25 * (mcmc["K1_pred_kms"]["p84"] - mcmc["K1_pred_kms"]["p16"]))
        if p_match and (0.35 <= k1_ratio <= 2.8 or k1_z < 3.0):
            return {
                "rv_verdict": "GOLD_JOINT_ASTRO_RV_CONFIRMED",
                "rv_pass": True,
                "k1_pred_kms": k1_med,
                "k1_obs_kms": k1_obs,
                "k1_obs_err_kms": k1_obs_err,
                "period_rv_d": p_rv,
                "sigma_rv_pred_kms": sigma_rv_pred,
                "reason": "Live Gaia DR4 orbital RV solution agrees with astrometric K1 and period",
            }
        elif (k1_z > 5.0) and (k1_ratio < 0.25 or not p_match):
            return {
                "rv_verdict": "REFUTED_RV_INCONSISTENT",
                "rv_pass": False,
                "k1_pred_kms": k1_med,
                "k1_obs_kms": k1_obs,
                "k1_obs_err_kms": k1_obs_err,
                "period_rv_d": p_rv,
                "sigma_rv_pred_kms": sigma_rv_pred,
                "reason": "Gaia DR4 orbital RV solution contradicts astrometric K1/period at >5 sigma",
            }

    # Fallback: Gaia DR4 gaia_source / all_source_rvs systemic RV scatter, rv_renormalised_gof, & rv_chisq_pvalue
    has_rv = (
        np.isfinite(radial_velocity)
        and np.isfinite(radial_velocity_error)
        and np.isfinite(rv_nb_transits)
        and (rv_nb_transits >= 4)
    )
    if not has_rv:
        return {
            "rv_verdict": "RV_UNAVAILABLE",
            "rv_pass": True,
            "k1_pred_kms": k1_med,
            "k1_pred_p05_kms": k1_p05,
            "sigma_rv_pred_kms": sigma_rv_pred,
            "rv_nb_transits": int(rv_nb_transits) if np.isfinite(rv_nb_transits) else 0,
            "reason": "No Gaia DR4 multi-epoch RVS measurements available",
        }

    # Gaia DR4 radial_velocity_error = sqrt((pi / (2 * N_rv)) * sigma_epoch^2 + 0.11^2)
    n_rv = float(rv_nb_transits)
    rv_err = float(radial_velocity_error)
    rv_gof = float(rv_renormalised_gof) if np.isfinite(rv_renormalised_gof) else np.nan
    rv_pval = float(rv_chisq_pvalue) if np.isfinite(rv_chisq_pvalue) else np.nan
    g_mag = float(phot_g_mean_mag) if np.isfinite(phot_g_mean_mag) else np.nan
    n_stat = float(rv_nb_stat_transits) if np.isfinite(rv_nb_stat_transits) else np.nan
    n_stat_rob = float(rv_nb_stat_transits_robust) if np.isfinite(rv_nb_stat_transits_robust) else np.nan
    std_rob = float(rv_std_dev_robust) if np.isfinite(rv_std_dev_robust) else np.nan
    sigma_rv_obs = math.sqrt(max(0.0, (2.0 * n_rv / math.pi) * max(0.0, rv_err * rv_err - 0.11 * 0.11)))

    # Hard kill: massive predicted RV wobble over a fully sampled orbit (P < 2000 d), yet flat Gaia RVs
    # Photon noise can only inflate sigma_rv_obs, so a flat RVS signal is a valid refutation even when rv_gof is NaN.
    gof_compatible_with_flat = (not np.isfinite(rv_gof)) or (rv_gof < 2.2)
    if (
        p_med < 2000.0
        and sigma_rv_pred_p05 > 8.0
        and gof_compatible_with_flat
        and sigma_rv_obs < 0.22 * sigma_rv_pred_p05
    ):
        return {
            "rv_verdict": "REFUTED_RV_INCONSISTENT",
            "rv_pass": False,
            "k1_pred_kms": k1_med,
            "k1_pred_p05_kms": k1_p05,
            "sigma_rv_pred_kms": sigma_rv_pred,
            "sigma_rv_obs_kms": sigma_rv_obs,
            "rv_nb_transits": int(n_rv),
            "rv_renormalised_gof": rv_gof,
            "rv_chisq_pvalue": rv_pval,
            "reason": (
                f"Predicted orbital RV scatter {sigma_rv_pred:.1f} km/s (p05 {sigma_rv_pred_p05:.1f} km/s) "
                f"absent in {int(n_rv)} Gaia RVS transits (sigma_obs={sigma_rv_obs:.1f} km/s, GoF={rv_gof:.2f})"
            ),
        }

    # Check statistical RV variability significance & low-S/N CCF outlier corruption
    ratio = sigma_rv_obs / max(0.5, sigma_rv_pred)
    stat_sig_wobble = (
        (np.isfinite(rv_pval) and rv_pval < 0.01)
        or (np.isfinite(rv_gof) and rv_gof > 3.0)
    )
    is_faint_rvs = np.isfinite(g_mag) and (g_mag > 13.5)
    outlier_corrupted = bool(
        np.isfinite(n_stat)
        and np.isfinite(n_stat_rob)
        and n_stat >= 6.0
        and (n_stat_rob / n_stat) < 0.75
    ) or bool(
        is_faint_rvs
        and np.isfinite(std_rob)
        and (std_rob > max(50.0, 2.8 * sigma_rv_pred))
    )

    if outlier_corrupted:
        verdict = "RV_LOW_SNR_OUTLIER_CORRUPTED"
        reason = (
            f"Faint RVS transit set corrupted by extreme CCF outliers "
            f"(robust={n_stat_rob:.0f}/{n_stat:.0f}, std_rob={std_rob:.1f} km/s vs pred={sigma_rv_pred:.1f} km/s)"
        )
    elif stat_sig_wobble and (0.20 <= ratio <= 4.0):
        verdict = "RV_CONFIRMED_WOBBLE"
        reason = (
            f"Statistically significant Gaia RVS excess (sigma_obs={sigma_rv_obs:.1f} km/s, "
            f"GoF={rv_gof:.2f}, pval={rv_pval:.2e}) matches predicted {sigma_rv_pred:.1f} km/s"
        )
    elif is_faint_rvs and not stat_sig_wobble:
        # Faint star (G > 13.5) without proven excess above photon noise: compatible, NOT confirmed!
        if ratio < 0.22 and sigma_rv_pred >= 5.0 and p_med < 2000.0:
            verdict = "RV_TENSION_WEAK_SIGNAL"
            reason = (
                f"Observed Gaia RVS scatter ({sigma_rv_obs:.1f} km/s) below predicted ({sigma_rv_pred:.1f} km/s) "
                f"on faint star (G={g_mag:.2f})"
            )
        else:
            verdict = "RV_PHOTON_NOISE_UNCONSTRAINED"
            reason = (
                f"Faint star (G={g_mag:.2f}) RVS scatter ({sigma_rv_obs:.1f} km/s) lacks proven excess above "
                f"single-transit photon noise (GoF={rv_gof}, pval={rv_pval}); compatible but unconfirmed"
            )
    elif sigma_rv_pred < 5.0 or p_med >= 2000.0:
        verdict = "RV_CONSISTENT"
        reason = f"Low predicted RV scatter ({sigma_rv_pred:.1f} km/s) or long period ({p_med:.0f} d) compatible with Gaia RVS"
    elif ratio >= 0.22:
        verdict = "RV_CONSISTENT"
        reason = f"Observed Gaia RVS scatter ({sigma_rv_obs:.1f} km/s) compatible with predicted ({sigma_rv_pred:.1f} km/s)"
    else:
        verdict = "RV_TENSION_WEAK_SIGNAL"
        reason = (
            f"Observed Gaia RVS scatter ({sigma_rv_obs:.1f} km/s, GoF={rv_gof:.2f}) below predicted "
            f"({sigma_rv_pred:.1f} km/s), but below hard-kill threshold"
        )

    return {
        "rv_verdict": verdict,
        "rv_pass": True,
        "k1_pred_kms": k1_med,
        "k1_pred_p05_kms": k1_p05,
        "sigma_rv_pred_kms": sigma_rv_pred,
        "sigma_rv_obs_kms": sigma_rv_obs,
        "rv_nb_transits": int(n_rv),
        "rv_renormalised_gof": rv_gof,
        "rv_chisq_pvalue": rv_pval,
        "reason": reason,
    }


def evaluate_epoch_photometry_gate(
    phot: Dict[str, Any],
    p_orb: float,
) -> Dict[str, Any]:
    """Gate 3: Phase-folded & Lomb-Scargle/box-dip eclipse veto on Gaia DR4 EPOCH_PHOTOMETRY."""
    if not isinstance(phot, dict) or phot.get("status") != "ok" or int(phot.get("n_epochs_g", 0)) < 12:
        return {
            "phot_verdict": "PHOT_UNAVAILABLE",
            "phot_pass": True,
            "n_epochs_g": int(phot.get("n_epochs_g", 0)) if isinstance(phot, dict) else 0,
        }

    t = np.asarray(phot["g_time_d"], dtype=np.float64)
    m = np.asarray(phot["g_mag"], dtype=np.float64)
    me = np.asarray(phot["g_mag_err"], dtype=np.float64)
    med_m = float(np.median(m))
    mad_m = float(1.4826 * np.median(np.abs(m - med_m)))
    rms_m = float(np.std(m))
    p2p_m = float(np.percentile(m, 97.5) - np.percentile(m, 2.5))

    # Helper: phase-binned box-dip depth check at candidate period P
    def _box_dip_at_period(P_test: float, n_bins: int = 16) -> Tuple[float, float, int]:
        ph = ((t - t[0]) / max(1e-4, P_test)) % 1.0
        best_depth = 0.0
        best_snr = 0.0
        best_cnt = 0
        for b in range(n_bins):
            lo = b / n_bins
            hi = (b + 1) / n_bins
            in_b = (ph >= lo) & (ph < hi)
            cnt = int(np.sum(in_b))
            if cnt < 3:
                continue
            out_b = ~in_b
            if np.sum(out_b) < 8:
                continue
            out_med = float(np.median(m[out_b]))
            out_mad = max(0.005, float(1.4826 * np.median(np.abs(m[out_b] - out_med))))
            in_med = float(np.median(m[in_b]))
            depth = in_med - out_med  # positive = fainter (eclipse dip)
            if depth > best_depth:
                se = max(out_mad / math.sqrt(cnt), float(np.median(me[in_b])) / math.sqrt(cnt))
                snr = depth / max(0.003, se)
                best_depth = depth
                best_snr = snr
                best_cnt = cnt
        return best_depth, best_snr, best_cnt

    # 1. Phase-fold at P_orb and P_orb / 2
    d_orb, snr_orb, cnt_orb = _box_dip_at_period(max(1.0, p_orb), n_bins=12)
    d_half, snr_half, cnt_half = _box_dip_at_period(max(0.5, 0.5 * p_orb), n_bins=12)

    # 2. Lomb-Scargle scan over P_phot in [0.2, 100.0] d for inner eclipsing binary
    t0 = t - np.mean(t)
    y0 = m - med_m
    freqs = np.linspace(1.0 / 100.0, 1.0 / 0.2, 2400)
    ang_freqs = 2.0 * np.pi * freqs
    pgram = lombscargle(t0, y0, ang_freqs, precenter=False, normalize=True)
    top_idx = np.argsort(pgram)[-12:][::-1]
    best_ls_power = float(pgram[top_idx[0]])
    best_ls_period = float(1.0 / freqs[top_idx[0]])

    max_dip = max(d_orb, d_half)
    max_dip_snr = snr_orb if d_orb >= d_half else snr_half
    max_dip_period = p_orb if d_orb >= d_half else 0.5 * p_orb
    max_dip_cnt = cnt_orb if d_orb >= d_half else cnt_half

    for idx in top_idx:
        p_cand = float(1.0 / freqs[idx])
        for mult in (1.0, 2.0):
            d_c, snr_c, cnt_c = _box_dip_at_period(p_cand * mult, n_bins=16)
            if snr_c > max_dip_snr and d_c > 0.03:
                max_dip, max_dip_snr, max_dip_period, max_dip_cnt = d_c, snr_c, p_cand * mult, cnt_c

    # 3. Unphased deep eclipse excursions (>= 3 epochs > 0.08 mag fainter AND > 6*MAD)
    n_deep_dips = int(np.sum((m - med_m) > max(0.08, 6.0 * max(0.005, mad_m))))

    # Hard kill: periodic eclipse dip > 0.05 mag at SNR > 6.0 with >= 3 in-eclipse epochs
    is_eclipsing = bool(
        (max_dip > 0.05 and max_dip_snr > 6.0 and max_dip_cnt >= 3 and best_ls_power > 0.20)
        or (max_dip > 0.08 and max_dip_snr > 8.0 and max_dip_cnt >= 3)
        or (n_deep_dips >= 4 and max_dip > 0.05 and max_dip_snr > 5.5)
    )
    if is_eclipsing:
        verdict = "REFUTED_ECLIPSING_TRIPLE"
        phot_pass = False
    elif rms_m > 0.12 or p2p_m > 0.35:
        verdict = "VARIABLE_PRIMARY_FLAG"
        phot_pass = True
    else:
        verdict = "PHOT_CLEAN"
        phot_pass = True

    return {
        "phot_verdict": verdict,
        "phot_pass": phot_pass,
        "n_epochs_g": int(len(m)),
        "g_median_mag": med_m,
        "g_rms_mag": rms_m,
        "g_mad_mag": mad_m,
        "g_p2p_mag": p2p_m,
        "ls_best_period_d": best_ls_period,
        "ls_max_power": best_ls_power,
        "max_eclipse_dip_mag": float(max_dip),
        "max_eclipse_snr": float(max_dip_snr),
        "max_eclipse_period_d": float(max_dip_period),
        "max_eclipse_n_in_bin": int(max_dip_cnt),
        "n_deep_unphased_dips": n_deep_dips,
    }


def run_bootstrap_200_and_splithalf(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    m1_msun: float,
    parallax_cat: float,
    parallax_err_cat: float,
    p_ref: float,
    e_ref: float,
    tp_ref: float,
    sigma_jit: float = 0.05,
    n_boot: int = 200,
    plx_zp_offset_mas: float = 0.029,
) -> Dict[str, Any]:
    """Gate 4: 200-draw Numba transit-block bootstrap + split-half temporal consistency check."""
    t_days = np.asarray(t_days, dtype=np.float64)
    psi_rad = np.asarray(psi_rad, dtype=np.float64)
    pif_al = np.asarray(pif_al, dtype=np.float64)
    al_mas = np.asarray(al_mas, dtype=np.float64)
    err_mas = np.asarray(err_mas, dtype=np.float64)
    n = len(al_mas)
    if n < 12:
        return {"ok": False, "boot_pass": False, "reason": "too_few_transits"}

    c_psi = np.cos(psi_rad)
    s_psi = np.sin(psi_rad)
    t_mean = float(np.mean(t_days))
    t_yr = (t_days - t_mean) / DAYS_PER_YEAR
    w = 1.0 / np.sqrt(err_mas * err_mas + max(0.005, float(sigma_jit)) ** 2)

    has_plx = np.isfinite(parallax_cat) and (parallax_cat > 0.02)
    plx_p = float(parallax_cat) if has_plx else 0.0
    plx_e = max(0.03, float(parallax_err_cat)) if (has_plx and np.isfinite(parallax_err_cat)) else 1.0
    plx_w = (1.0 / plx_e) if has_plx else 0.0
    t_span = max(30.0, float(np.max(t_days) - np.min(t_days)))
    p_min = 18.0
    p_max = min(5200.0, max(2200.0, 2.5 * t_span))

    # Build a rich candidate mode bank: dense around p_ref + harmonics + competing global/annual aliases
    p_mults = [0.50, 0.67, 0.78, 0.88, 0.94, 0.97, 1.0, 1.03, 1.06, 1.12, 1.25, 1.50, 2.00]
    p_cands_raw = [p_ref * m for m in p_mults] + [182.625, 365.25, 730.5, 1200.0]
    p_cands_u = sorted({round(float(np.clip(pc, p_min, p_max)), 3) for pc in p_cands_raw})

    cand_P_list: List[float] = []
    cand_e_list: List[float] = []
    cand_tp_list: List[float] = []
    # Exact reference mode first
    cand_P_list.append(float(np.clip(p_ref, p_min, p_max)))
    cand_e_list.append(float(np.clip(e_ref, 0.02, 0.94)))
    cand_tp_list.append(float(tp_ref))
    for pc in p_cands_u:
        if abs(pc - p_ref) / max(1.0, p_ref) < 0.08:
            e_grid = [float(np.clip(e_ref, 0.02, 0.94)), float(np.clip(e_ref * 0.75, 0.02, 0.94))]
            tp_grid = [float(tp_ref), float(tp_ref + 0.15 * pc), float(tp_ref - 0.15 * pc)]
        else:
            e_grid = [float(np.clip(e_ref, 0.05, 0.85)), 0.20]
            tp_grid = [0.0, 0.25 * pc, 0.50 * pc, 0.75 * pc]
        for ec in e_grid:
            for tpc in tp_grid:
                cand_P_list.append(pc)
                cand_e_list.append(ec)
                cand_tp_list.append(tpc)

    rng_b = np.random.default_rng(1337)
    counts = rng_b.multinomial(n, np.full(n, 1.0 / n, dtype=np.float64), size=int(n_boot))
    boot_weights = np.sqrt(counts.astype(np.float64))

    p_arr, a0_arr, plx_arr = fast_transit_bootstrap_numba(
        t_days, t_yr, c_psi, s_psi, pif_al, al_mas, w,
        np.asarray(cand_P_list, dtype=np.float64),
        np.asarray(cand_e_list, dtype=np.float64),
        np.asarray(cand_tp_list, dtype=np.float64),
        bool(has_plx), float(plx_p), float(plx_w),
        boot_weights,
    )

    m2_list = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        plx_b = float(plx_arr[bi]) + float(plx_zp_offset_mas)
        if not np.isfinite(plx_b) or plx_b <= 0.02:
            plx_b = max(0.05, plx_p + float(plx_zp_offset_mas)) if has_plx else np.nan
        if np.isfinite(plx_b) and plx_b > 0.02 and np.isfinite(a0_arr[bi]) and a0_arr[bi] > 0:
            p_yr_b = p_arr[bi] / DAYS_PER_YEAR
            fm_b = ((a0_arr[bi] / plx_b) ** 3) / max(1e-6, p_yr_b * p_yr_b)
            m2_list[bi] = solve_m2_from_mass_function(fm_b, max(0.3, m1_msun))
        else:
            m2_list[bi] = np.nan

    valid = np.isfinite(p_arr) & (p_arr > 0) & np.isfinite(m2_list)
    if np.sum(valid) < 20:
        return {"ok": False, "boot_pass": False, "reason": "bootstrap_diverged"}

    pv = p_arr[valid]
    m2v = m2_list[valid]
    p_med = float(np.median(pv))
    drift_frac = float(np.mean(np.abs(pv - p_med) / max(1.0, p_med) > 0.20))
    collapse_frac = float(np.mean(m2v < 1.2))
    boot_pass = bool((drift_frac <= 0.15) and (collapse_frac <= 0.15))

    # Split-half temporal consistency (when P_orb < 0.85 * time_span and n >= 20)
    splithalf_checked = bool((p_ref < 0.85 * t_span) and (n >= 20))
    splithalf_pass = True
    half1_dchi2 = float("nan")
    half2_dchi2 = float("nan")
    half_rms_ratio = float("nan")

    if splithalf_checked:
        t_med = float(np.median(t_days))
        m1_mask = t_days <= t_med
        m2_mask = t_days > t_med
        if int(np.sum(m1_mask)) >= 8 and int(np.sum(m2_mask)) >= 8:
            # Evaluate global 9p fit vs global 5p fit separately on each temporal half
            X5_all = np.column_stack([s_psi, c_psi, pif_al, t_yr * s_psi, t_yr * c_psi])
            m0_ref = -2.0 * math.pi * (tp_ref - t_mean) / max(1.0, p_ref)
            X9_all = _design_matrix_9p(t_days, t_mean, psi_rad, pif_al, p_ref, e_ref, m0_ref)
            yw_all = al_mas * w
            b5, *_ = np.linalg.lstsq(X5_all * w[:, None], yw_all, rcond=None)
            b9, *_ = np.linalg.lstsq(X9_all * w[:, None], yw_all, rcond=None)
            r5 = yw_all - (X5_all * w[:, None]) @ b5
            r9 = yw_all - (X9_all * w[:, None]) @ b9
            half1_dchi2 = float(np.sum(r5[m1_mask] ** 2) - np.sum(r9[m1_mask] ** 2))
            half2_dchi2 = float(np.sum(r5[m2_mask] ** 2) - np.sum(r9[m2_mask] ** 2))
            rms1 = float(np.sqrt(np.mean(r9[m1_mask] ** 2)))
            rms2 = float(np.sqrt(np.mean(r9[m2_mask] ** 2)))
            half_rms_ratio = max(rms1, rms2) / max(1e-6, min(rms1, rms2))
            splithalf_pass = bool((min(half1_dchi2, half2_dchi2) > 4.0) and (half_rms_ratio < 3.5))

    return {
        "ok": True,
        "n_boot": int(np.sum(valid)),
        "boot_p_med": p_med,
        "boot_p_p05": float(np.percentile(pv, 5.0)),
        "boot_p_p95": float(np.percentile(pv, 95.0)),
        "boot_drift_frac": drift_frac,
        "boot_m2_med": float(np.median(m2v)),
        "boot_m2_p05": float(np.percentile(m2v, 5.0)),
        "boot_collapse_frac": collapse_frac,
        "boot_pass": boot_pass,
        "splithalf_checked": splithalf_checked,
        "half1_dchi2": half1_dchi2,
        "half2_dchi2": half2_dchi2,
        "half_rms_ratio": half_rms_ratio,
        "splithalf_pass": splithalf_pass,
    }


def run_loto_jackknife(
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
    max_folds: int = 24,
) -> Dict[str, Any]:
    """Leave-One-Transit-Out (or stratified block) jackknife stability on (P, M2, delta_chi2_vs_scan)."""
    n = len(al_mas)
    if n < 12:
        return {"ok": False, "reason": "too_few_transits", "loto_pass": False}

    if n <= max_folds:
        drop_groups = [[i] for i in range(n)]
    else:
        order = np.argsort(t_days)
        chunks = np.array_split(order, max_folds)
        drop_groups = [c.tolist() for c in chunks]

    t_mean = float(np.mean(t_days))
    sigma_jit = 0.05
    w_all = 1.0 / np.sqrt(err_mas * err_mas + sigma_jit * sigma_jit)
    p_local = np.geomspace(max(20.0, 0.72 * p_ref), min(5000.0, 1.38 * p_ref), 17)
    e_local = np.unique(np.clip([e_ref - 0.15, e_ref, e_ref + 0.15], 0.02, 0.94))

    dp_list: List[float] = []
    dm2_list: List[float] = []
    dchi2_scan_list: List[float] = []

    for drop in drop_groups:
        mask = np.ones(n, dtype=bool)
        mask[drop] = False
        td, ps, pf, al, er = t_days[mask], psi_rad[mask], pif_al[mask], al_mas[mask], err_mas[mask]
        null_s = fit_single_star_and_scanangle(td, ps, pf, al, er, sigma_jit=sigma_jit)
        w = w_all[mask]
        yw = al * w

        best_c2 = np.inf
        best_P, best_e, best_m0 = p_ref, e_ref, 0.0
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
                best_c2, best_P, best_b = c2_h, P_h, b_h
        except Exception:
            pass

        plx_h = float(best_b[2]) if (np.isfinite(best_b[2]) and np.isfinite(parallax_cat) and 0.25 * parallax_cat < best_b[2] < 2.5 * parallax_cat) else max(0.05, float(parallax_cat) if np.isfinite(parallax_cat) else 1.0)
        a0_h, _, _, _ = thiele_innes_to_campbell(best_b[5], best_b[6], best_b[7], best_b[8])
        p_yr = best_P / DAYS_PER_YEAR
        f_m = ((a0_h / plx_h) ** 3) / max(1e-6, p_yr * p_yr)
        m2_h = solve_m2_from_mass_function(f_m, max(0.3, m1_msun))

        dp_list.append(abs(best_P - p_ref) / max(1e-6, p_ref))
        dm2_list.append(abs(m2_h - m2_ref) / max(0.1, m2_ref))
        dchi2_scan_list.append(max(0.0, null_s["chi2_scan"] - best_c2))

    max_dp = float(np.max(dp_list))
    max_dm2 = float(np.max(dm2_list))
    min_dchi2 = float(np.min(dchi2_scan_list))
    return {
        "ok": True,
        "loto_n_folds": len(drop_groups),
        "loto_max_dp_frac": max_dp,
        "loto_max_dm2_frac": max_dm2,
        "loto_min_dchi2_vs_scan": min_dchi2,
        "loto_pass": bool(max_dp < 0.15 and max_dm2 < 0.25 and min_dchi2 >= 10.0),
    }


def run_neighbor_control_audit(
    source_id: int,
    ra_deg: float,
    dec_deg: float,
    phot_g_mean_mag: float,
    p_cand: float,
    cand_dchi2_scan: float,
    n_controls: int = 15,
    bp_rp: Optional[float] = None,
) -> Dict[str, Any]:
    """Gate 6: Fetch up to 15 nearby Gaia DR4 single-star controls matched in G and BP-RP."""
    from nihan_mass_lab.gaia_client import fetch_epoch_astrometry, tap_query

    color_clause = ""
    if bp_rp is not None and np.isfinite(bp_rp):
        color_clause = f"AND bp_rp BETWEEN {bp_rp - 0.45:.3f} AND {bp_rp + 0.45:.3f} "

    def _build_adql(rad_deg: float, use_color: bool) -> str:
        c_clause = color_clause if use_color else ""
        return (
            f"SELECT TOP 25 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe "
            f"FROM gaiadr4.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.2f})) "
            f"AND source_id != {int(source_id)} "
            f"AND phot_g_mean_mag BETWEEN {phot_g_mean_mag - 0.8:.3f} AND {phot_g_mean_mag + 0.8:.3f} "
            f"{c_clause}"
            f"AND ruwe < 1.25 AND astrometric_matched_transits >= 20 "
            f"AND parallax > 0.2"
        )

    ctrl_df = pd.DataFrame()
    last_exc: Optional[Exception] = None
    for rad_deg, use_c in [(0.45, True), (1.20, True), (1.50, False)]:
        try:
            ctrl_df = tap_query(_build_adql(rad_deg, use_c), timeout=35, max_retries=2)
            if len(ctrl_df) >= min(10, n_controls):
                break
        except Exception as exc:
            last_exc = exc
            continue
    if ctrl_df.empty and last_exc is not None:
        return {"status": "unavailable", "error": str(last_exc), "n_controls_fetched": 0, "controls_pass": None}

    if ctrl_df.empty:
        return {"status": "ok", "n_controls_fetched": 0, "controls_pass": None, "note": "no_nearby_controls_matched"}

    ctrl_sids = [int(x) for x in ctrl_df["source_id"].tolist()[: n_controls + 4]]

    def _check_one(sid: int) -> Optional[Dict[str, Any]]:
        try:
            ep = fetch_epoch_astrometry(sid, timeout=45, max_retries=2)
            if ep.get("n_transits", 0) < 15:
                return None
            td = ep["transit_t_days"]
            ps = ep["transit_scan_rad"]
            pf = ep["transit_pif_al"]
            al = ep["transit_al_mas"]
            er = ep["transit_err_mas"]
            null_s = fit_single_star_and_scanangle(td, ps, pf, al, er, sigma_jit=0.05)
            orb_s = scan_period_ecc_grid(
                td, ps, pf, al, er,
                m1_msun=1.0,
                period_grid=np.geomspace(max(25.0, 0.7 * p_cand), min(4500.0, 1.4 * p_cand), 9),
                ecc_grid=np.array([0.1, 0.4, 0.7]),
            )
            return {
                "source_id": sid,
                "n_transits": int(ep["n_transits"]),
                "delta_chi2_scan": float(null_s["delta_chi2_scan"]),
                "delta_chi2_vs_scan": float(orb_s.get("delta_chi2_vs_scan", 0.0)),
                "m2_ctrl_msun": float(orb_s.get("m2_msun", 0.0)),
            }
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = [r for r in pool.map(_check_one, ctrl_sids) if r is not None][:n_controls]

    if not results:
        return {"status": "unavailable", "n_controls_fetched": 0, "controls_pass": None}

    dchi2_vals = np.array([r["delta_chi2_vs_scan"] for r in results], dtype=np.float64)
    med_c = float(np.median(dchi2_vals))
    max_c = float(np.max(dchi2_vals))
    controls_pass = bool(cand_dchi2_scan > max(20.0, 2.0 * max_c))
    return {
        "status": "ok",
        "n_controls_fetched": int(len(results)),
        "control_median_dchi2_vs_scan": med_c,
        "control_max_dchi2_vs_scan": max_c,
        "candidate_dchi2_vs_scan": float(cand_dchi2_scan),
        "controls_pass": controls_pass,
        "controls": results,
    }


def run_gaia_blend_cone(
    source_id: int, ra_deg: float, dec_deg: float, target_g: float, radius_arcsec: float = 15.0
) -> Dict[str, Any]:
    """Gate 6: Check Gaia DR4 within 15 arcsec for optical blends contaminating SPHEREx ~6.2\" PSF."""
    from nihan_mass_lab.gaia_client import tap_query

    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT source_id, ra, dec, phot_g_mean_mag, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f})) * 3600.0 AS sep_arcsec "
        "FROM gaiadr4.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {r_deg:.6f})) "
        f"AND source_id != {int(source_id)}"
    )
    try:
        df = tap_query(adql, timeout=30, max_retries=3)
        if df.empty:
            return {"status": "ok", "n_neighbors_15arcsec": 0, "bright_blend_6arcsec": False, "neighbors": []}
        df["sep_arcsec"] = pd.to_numeric(df["sep_arcsec"], errors="coerce")
        df["phot_g_mean_mag"] = pd.to_numeric(df["phot_g_mean_mag"], errors="coerce")
        bright = df[(df["sep_arcsec"] <= 7.0) & (df["phot_g_mean_mag"] <= target_g + 4.5)]
        return {
            "status": "ok",
            "n_neighbors_15arcsec": int(len(df)),
            "bright_blend_6arcsec": bool(len(bright) > 0),
            "closest_sep_arcsec": float(df["sep_arcsec"].min()),
            "neighbors": df.sort_values("sep_arcsec").head(5).to_dict(orient="records"),
        }
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc), "bright_blend_6arcsec": None}


def run_full_critic_audit(
    row: pd.Series,
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    sed_sub: pd.DataFrame,
    p_pred: float,
    e_pred: float,
    m2_pred: float,
    dchi2_vs_scan: float,
    fetch_live_controls: bool = True,
    plx_zp_offset_mas: float = 0.0,
    rv_orbit_entry: Optional[Dict[str, Any]] = None,
    phot_data: Optional[Dict[str, Any]] = None,
    bh_catalog_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run complete 7-Gate Phase 3 Adversarial Skeptic Critic battery on a candidate."""
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])
    gmag = float(row["phot_g_mean_mag"])
    plx = float(row["parallax"]) if np.isfinite(row.get("parallax", np.nan)) else float(row.get("parallax_used", np.nan))
    plx_err = float(row.get("parallax_err_used", row.get("parallax_error", 0.15)))
    if not np.isfinite(plx_err) or plx_err <= 0:
        plx_err = 0.15
    bp_rp = float(row["bp_rp"]) if np.isfinite(row.get("bp_rp", np.nan)) else 1.0
    m1 = float(row["m1_msun"]) if np.isfinite(row.get("m1_msun", np.nan)) else 1.0
    tp_ref = float(row.get("v2_tp_pred", 0.0)) if np.isfinite(row.get("v2_tp_pred", np.nan)) else 0.0
    sig_jit = float(row.get("v2_sigma_jit_mas", 0.05)) if np.isfinite(row.get("v2_sigma_jit_mas", np.nan)) else 0.05

    # Gate 1: Full Collapsed Joint Astro+RV Campbell MCMC posterior (+ automatic +/-7% M1 systematics)
    rv_k1_obs = None
    rv_k1_err = None
    rv_p_obs = None
    rv_p_err = None
    if isinstance(rv_orbit_entry, dict):
        k1_raw = rv_orbit_entry.get("semi_amplitude_primary")
        if k1_raw is not None and np.isfinite(float(k1_raw)) and float(k1_raw) > 0:
            rv_k1_obs = float(k1_raw)
            ke_raw = rv_orbit_entry.get("semi_amplitude_primary_error")
            if ke_raw is not None and np.isfinite(float(ke_raw)) and float(ke_raw) > 0:
                rv_k1_err = float(ke_raw)
        p_raw = rv_orbit_entry.get("period")
        if p_raw is not None and np.isfinite(float(p_raw)) and float(p_raw) > 10:
            rv_p_obs = float(p_raw)
            pe_raw = rv_orbit_entry.get("period_error")
            if pe_raw is not None and np.isfinite(float(pe_raw)) and float(pe_raw) > 0:
                rv_p_err = float(pe_raw)

    mcmc = run_campbell_mcmc(
        t_days, psi_rad, pif_al, al_mas, err_mas,
        m1_msun=m1,
        parallax_cat=plx,
        parallax_err_cat=plx_err,
        p_init=p_pred,
        e_init=max(0.05, min(0.94, e_pred)),
        plx_zp_offset_mas=plx_zp_offset_mas,
        rv_k1_obs=rv_k1_obs,
        rv_k1_err=rv_k1_err,
        rv_period_obs=rv_p_obs,
        rv_period_err=rv_p_err,
    )
    m2_eval = mcmc["m2_msun"]["median"] if mcmc.get("ok") else m2_pred
    p_eval = mcmc["period_d"]["median"] if mcmc.get("ok") else p_pred
    e_eval = mcmc["ecc"]["median"] if mcmc.get("ok") else max(0.05, min(0.94, e_pred))

    # Gate 2: Gaia DR4 RV consistency (with Wave 2B faint-star & CCF-outlier guards)
    def _opt_f(key: str) -> float:
        val = row.get(key, np.nan)
        try:
            return float(val) if val is not None else np.nan
        except (TypeError, ValueError):
            return np.nan

    rv_audit = evaluate_rv_gate(
        mcmc,
        radial_velocity=_opt_f("radial_velocity"),
        radial_velocity_error=_opt_f("radial_velocity_error"),
        rv_nb_transits=_opt_f("rv_nb_transits"),
        rv_renormalised_gof=_opt_f("rv_renormalised_gof"),
        rv_assumed_sb2=row.get("rv_assumed_sb2", False),
        rv_orbit_entry=rv_orbit_entry,
        rv_chisq_pvalue=_opt_f("rv_chisq_pvalue"),
        phot_g_mean_mag=gmag,
        rv_nb_stat_transits=_opt_f("rv_nb_stat_transits"),
        rv_nb_stat_transits_robust=_opt_f("rv_nb_stat_transits_robust"),
        rv_std_dev_robust=_opt_f("rv_std_dev_robust"),
    )

    # Gate 3: Resilient Epoch Photometry eclipse / inner-binary veto (Gaia DR4 -> ZTF -> ASAS-SN)
    if phot_data is None and fetch_live_controls:
        from nihan_mass_lab.archive_client import fetch_resilient_lightcurve
        phot_data = fetch_resilient_lightcurve(sid, ra, dec)
    phot_audit = evaluate_epoch_photometry_gate(phot_data or {"status": "skipped"}, p_orb=p_eval)

    # Gate 4: 200-draw Transit-Block Bootstrap + Split-Half + LOTO Jackknife
    boot_audit = run_bootstrap_200_and_splithalf(
        t_days, psi_rad, pif_al, al_mas, err_mas,
        m1_msun=m1,
        parallax_cat=plx,
        parallax_err_cat=plx_err,
        p_ref=p_eval,
        e_ref=e_eval,
        tp_ref=tp_ref,
        sigma_jit=sig_jit,
        n_boot=200,
        plx_zp_offset_mas=plx_zp_offset_mas,
    )
    loto = run_loto_jackknife(
        t_days, psi_rad, pif_al, al_mas, err_mas,
        m1_msun=m1, parallax_cat=plx, p_ref=p_eval, e_ref=e_eval, m2_ref=m2_eval,
    )

    # Gate 5: Multi-wavelength 5-template SPHEREx + Gaia + 2MASS + AllWISE SED veto
    if not sed_sub.empty:
        lam = sed_sub["lambda_um"].to_numpy(dtype=np.float64)
        flx = sed_sub["flux_mjy"].to_numpy(dtype=np.float64)
        ferr = sed_sub["flux_err_mjy"].to_numpy(dtype=np.float64)
        ir_phys = compute_ir_veto_physics(
            sed_sub,
            m2_msun=m2_eval,
            m1_msun=m1,
            parallax_mas=max(0.02, plx + plx_zp_offset_mas) if np.isfinite(plx) else 1.0,
            parallax_err_mas=plx_err,
            bp_rp=bp_rp,
            g_mag=gmag,
        )
        ir_legacy = compute_delta_bic_ir(lam, flx, ferr, m2_msun=m2_eval, parallax_mas=plx, bp_rp=bp_rp)
        max_edge = float(sed_sub["edge_excess_ratio"].max()) if "edge_excess_ratio" in sed_sub.columns else 0.0
        ir_audit = {
            **ir_legacy,
            "delta_bic_ir_physics": float(ir_phys["delta_bic_ir"]),
            "sed_status": str(ir_phys["sed_status"]),
            "is_giant_primary": bool(ir_phys["is_giant_primary"]),
            "companion_ir_flux_frac": float(ir_phys["companion_ir_flux_frac"]),
            "best_h1_template": str(ir_phys.get("best_h1_template", "")),
            "max_edge_excess_ratio": max_edge,
        }
        # Keep backward-compatible ir_pass using physics Delta BIC > 10 OR legacy > 10 while recording sed_status
        ir_pass = bool(ir_phys["sed_status"] == "DARK_CONFIRMED" or ir_legacy.get("delta_bic_ir", 0.0) > 10.0)
        sed_refuted = bool(ir_phys["sed_status"] == "REFUTED_LUMINOUS_EXCESS")
    else:
        ir_audit = {
            "delta_bic_ir": 0.0,
            "delta_bic_ir_physics": 0.0,
            "sed_status": "SED_UNCONSTRAINED",
            "is_giant_primary": False,
            "companion_ir_flux_frac": 0.0,
            "max_edge_excess_ratio": 0.0,
        }
        max_edge = 0.0
        ir_pass = False
        sed_refuted = False
    ir_audit["ir_pass"] = ir_pass

    # Gate 6 & Gate 7: Live Gaia neighbor controls, 15" blend cone, and multi-archive cross-match
    if fetch_live_controls:
        from nihan_mass_lab.archive_client import (
            crossmatch_all_archives,
            evaluate_novelty_gate,
            query_arxiv_literature,
            query_skydex_findings,
        )

        controls = run_neighbor_control_audit(
            sid, ra, dec, gmag, p_eval, dchi2_vs_scan, n_controls=15, bp_rp=bp_rp
        )
        blend_cone = run_gaia_blend_cone(sid, ra, dec, gmag, radius_arcsec=15.0)
        archives = crossmatch_all_archives(sid, ra, dec, radius_arcsec=10.0)
        skydex_check = query_skydex_findings(keywords=[str(sid), str(row.get("name", ""))])
        coord_arxiv = query_arxiv_literature(f'all:"{ra:.2f}" AND all:"{dec:.2f}"', max_results=3)
        novelty = evaluate_novelty_gate(
            channel=str(row.get("channel", "")),
            archives=archives,
            skydex_check=skydex_check,
            cat_solution_type=str(row.get("cat_solution_type", "")),
            bh_catalog_entry=bh_catalog_entry,
        )
    else:
        controls = {"status": "skipped", "controls_pass": None}
        blend_cone = {"status": "skipped", "bright_blend_6arcsec": None}
        archives = {"status": "skipped"}
        skydex_check = {"status": "skipped"}
        coord_arxiv = {"status": "skipped"}
        novelty = {"novelty_status": "SKIPPED", "gate7_clean_of_impostors": True}

    mcmc_pass = bool(
        mcmc.get("ok")
        and (mcmc["prob_m2_gt_1_2"] >= 0.90)
        and (mcmc["m2_msun"]["p05"] >= 1.2 or mcmc["m2_msun"]["p16"] >= 1.2)
    )
    mcmc_strict_p05_ns = bool(mcmc.get("ok") and mcmc["m2_msun"]["p05"] >= 1.2 and mcmc.get("converged_rhat_lt_1_05", False))
    mcmc_strict_p05_bh = bool(mcmc.get("ok") and mcmc["m2_msun"]["p05"] >= 3.0 and mcmc.get("converged_rhat_lt_1_05", False))
    rv_ok = bool(rv_audit.get("rv_pass", True))
    phot_ok = bool(phot_audit.get("phot_pass", True))
    boot_ok = bool(boot_audit.get("boot_pass", True) and boot_audit.get("splithalf_pass", True))
    loto_ok = bool(loto.get("loto_pass", False))
    blend_ok = not bool(blend_cone.get("bright_blend_6arcsec") is True) and (max_edge < 0.35)
    ctrl_ok = controls.get("controls_pass") is not False
    nov_ok = bool(novelty.get("gate7_clean_of_impostors", True))

    overall_pass = bool(
        mcmc_pass and rv_ok and phot_ok and loto_ok and (not sed_refuted) and ir_pass and blend_ok and ctrl_ok and nov_ok
    )

    return {
        "bench_id": str(row["bench_id"]),
        "source_id": sid,
        "channel": str(row.get("channel", "")),
        "mcmc": mcmc,
        "rv_audit": rv_audit,
        "phot_audit": phot_audit,
        "boot_audit": boot_audit,
        "ir_audit": ir_audit,
        "loto": loto,
        "neighbor_controls": controls,
        "gaia_blend_cone": blend_cone,
        "archives": archives,
        "skydex": skydex_check,
        "arxiv_coords": coord_arxiv,
        "novelty": novelty,
        "gates": {
            "gate1_mcmc_pass": mcmc_pass,
            "gate1_strict_p05_ns": mcmc_strict_p05_ns,
            "gate1_strict_p05_bh": mcmc_strict_p05_bh,
            "gate2_rv_pass": rv_ok,
            "gate3_phot_pass": phot_ok,
            "gate4_boot_pass": boot_ok,
            "gate4_loto_pass": loto_ok,
            "gate5_ir_dark_confirmed": bool(ir_audit.get("sed_status") == "DARK_CONFIRMED"),
            "gate5_not_luminous_excess": not sed_refuted,
            "gate6_blend_ok": blend_ok,
            "gate6_controls_ok": ctrl_ok,
            "gate7_clean_of_impostors": nov_ok,
            # Legacy keys preserved for backward compatibility
            "mcmc_pass": mcmc_pass,
            "ir_pass_delta_bic_gt_10": ir_pass,
            "loto_pass": loto_ok,
            "blend_ok": blend_ok,
            "controls_ok": ctrl_ok,
            "overall_survivor": overall_pass,
        },
    }
