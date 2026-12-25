"""Keplerian Thiele-Innes QR periodogram, scan-angle harmonic null test, and Campbell MCMC solver."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

# Solar mass to AU^3 / yr^2 (4 * pi^2 = 39.4784176...)
DAYS_PER_YEAR = 365.25


def solve_kepler_e(mean_anom: np.ndarray, ecc: float, n_iter: int = 8) -> np.ndarray:
    """Vectorized Newton-Raphson solver for Kepler's equation E - e sin(E) = M."""
    m = np.mod(mean_anom, 2.0 * np.pi)
    e_anom = m + ecc * np.sin(m) + 0.5 * (ecc**2) * np.sin(2.0 * m)
    for _ in range(n_iter):
        f = e_anom - ecc * np.sin(e_anom) - m
        fp = 1.0 - ecc * np.cos(e_anom)
        e_anom = e_anom - f / np.maximum(fp, 1e-8)
    return e_anom


def thiele_innes_to_campbell(A: float, B: float, F: float, G: float) -> Tuple[float, float, float, float]:
    """Convert Thiele-Innes (A, B, F, G) [mas] to Campbell (a0_mas, inc_rad, omega_rad, Omega_rad)."""
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    disc = math.sqrt(max(0.0, u * u - v * v))
    a0 = math.sqrt(max(0.0, u + disc))
    if a0 <= 1e-12:
        return 0.0, 0.5 * math.pi, 0.0, 0.0
    cos_i = np.clip(v / (a0 * a0), -1.0, 1.0)
    inc = math.acos(cos_i)
    wpO = math.atan2(B - F, A + G)
    wmO = math.atan2(-B - F, A - G)
    omega = 0.5 * (wpO + wmO)
    Omega = 0.5 * (wpO - wmO)
    return float(a0), float(inc), float(omega), float(Omega)


def campbell_to_thiele_innes(a0: float, inc: float, omega: float, Omega: float) -> Tuple[float, float, float, float]:
    """Convert Campbell (a0, inc, omega, Omega) to Thiele-Innes (A, B, F, G)."""
    cw, sw = math.cos(omega), math.sin(omega)
    cO, sO = math.cos(Omega), math.sin(Omega)
    ci = math.cos(inc)
    A = a0 * (cw * cO - sw * sO * ci)
    B = a0 * (cw * sO + sw * cO * ci)
    F = a0 * (-sw * cO - cw * sO * ci)
    G = a0 * (-sw * sO + cw * cO * ci)
    return float(A), float(B), float(F), float(G)


def solve_m2_from_mass_function(f_m: float, m1: float) -> float:
    """Solve M2^3 / (M1 + M2)^2 = f_m via damped Newton-Raphson."""
    if not np.isfinite(f_m) or f_m <= 0 or not np.isfinite(m1) or m1 <= 0:
        return 0.0
    m2 = max(f_m, 0.5)
    for _ in range(40):
        denom = m1 + m2
        g = (m2**3) / (denom * denom) - f_m
        gp = (3.0 * m2 * m2 * denom - 2.0 * (m2**3)) / (denom**3)
        step = g / max(gp, 1e-12)
        m2 = max(1e-4, m2 - 0.8 * step)
        if abs(step) < 1e-7:
            break
    return float(m2)


def fit_single_star_and_scanangle(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    sigma_jit: float = 0.05,
) -> Dict[str, float]:
    """Fit 5-param single-star model and 9-param single-star + cos/sin(2psi, 3psi) harmonic model."""
    w = 1.0 / np.sqrt(err_mas**2 + sigma_jit**2)
    t_yr = t_days / DAYS_PER_YEAR
    s_psi = np.sin(psi_rad)
    c_psi = np.cos(psi_rad)

    X5 = np.column_stack([s_psi, c_psi, pif_al, t_yr * s_psi, t_yr * c_psi])
    Xw5 = X5 * w[:, None]
    yw = al_mas * w
    beta5, *_ = np.linalg.lstsq(Xw5, yw, rcond=None)
    chi2_5 = float(np.sum((yw - Xw5 @ beta5) ** 2))

    X9_scan = np.column_stack(
        [
            X5,
            np.cos(2.0 * psi_rad),
            np.sin(2.0 * psi_rad),
            np.cos(3.0 * psi_rad),
            np.sin(3.0 * psi_rad),
        ]
    )
    Xw9 = X9_scan * w[:, None]
    beta9, *_ = np.linalg.lstsq(Xw9, yw, rcond=None)
    chi2_scan = float(np.sum((yw - Xw9 @ beta9) ** 2))
    dof5 = max(1, len(al_mas) - 5)
    return {
        "chi2_5": chi2_5,
        "chi2_scan": chi2_scan,
        "red_chi2_5": chi2_5 / dof5,
        "delta_chi2_scan": max(0.0, chi2_5 - chi2_scan),
        "parallax_5p": float(beta5[2]),
    }


def solve_linear_thiele_innes(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    period_d: float,
    ecc: float,
    tp_days: float,
    sigma_jit: float = 0.05,
) -> Tuple[float, np.ndarray]:
    """Solve 9 linear parameters (5 astrometric + A, B, F, G) via QR decomposition."""
    mean_anom = 2.0 * np.pi * (t_days - tp_days) / period_d
    e_anom = solve_kepler_e(mean_anom, ecc)
    x = np.cos(e_anom) - ecc
    y = math.sqrt(max(1e-8, 1.0 - ecc * ecc)) * np.sin(e_anom)

    t_yr = t_days / DAYS_PER_YEAR
    s_psi = np.sin(psi_rad)
    c_psi = np.cos(psi_rad)
    w = 1.0 / np.sqrt(err_mas**2 + sigma_jit**2)

    X = np.column_stack(
        [
            s_psi,
            c_psi,
            pif_al,
            t_yr * s_psi,
            t_yr * c_psi,
            x * c_psi,  # A
            x * s_psi,  # B
            y * c_psi,  # F
            y * s_psi,  # G
        ]
    )
    Xw = X * w[:, None]
    yw = al_mas * w
    Q, R = np.linalg.qr(Xw, mode="reduced")
    qty = Q.T @ yw
    try:
        beta = np.linalg.solve(R, qty)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    chi2 = float(np.sum(resid * resid))
    return chi2, beta


def scan_period_ecc_grid(
    t_days: np.ndarray,
    psi_rad: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    err_mas: np.ndarray,
    m1_msun: float = 1.0,
    period_grid: Optional[np.ndarray] = None,
    ecc_grid: Optional[np.ndarray] = None,
    sigma_jit: float = 0.05,
) -> Dict[str, Any]:
    """Run a 2D (P, e) Thiele-Innes QR periodogram + nonlinear local refinement."""
    if len(al_mas) < 15:
        return {"ok": False, "reason": "insufficient_points"}

    null_stats = fit_single_star_and_scanangle(t_days, psi_rad, pif_al, al_mas, err_mas, sigma_jit=sigma_jit)
    baseline_span = max(100.0, float(t_days.max() - t_days.min()))

    if period_grid is None:
        period_grid = np.geomspace(40.0, min(4500.0, 2.2 * baseline_span), 48)
    if ecc_grid is None:
        ecc_grid = np.array([0.05, 0.25, 0.45, 0.65, 0.80, 0.90])

    best_chi2 = np.inf
    best_params = (500.0, 0.3, 0.0)
    best_beta = np.zeros(9)

    for P in period_grid:
        tp_trials = np.linspace(-0.5 * P, 0.5 * P, 6, endpoint=False)
        for e in ecc_grid:
            for tp in tp_trials:
                chi2, beta = solve_linear_thiele_innes(
                    t_days, psi_rad, pif_al, al_mas, err_mas, float(P), float(e), float(tp), sigma_jit=sigma_jit
                )
                if chi2 < best_chi2:
                    best_chi2 = chi2
                    best_params = (float(P), float(e), float(tp))
                    best_beta = beta

    # Local refinement over (logP, logit_e, tp)
    P0, e0, tp0 = best_params
    w = 1.0 / np.sqrt(err_mas**2 + sigma_jit**2)
    t_yr = t_days / DAYS_PER_YEAR
    s_psi = np.sin(psi_rad)
    c_psi = np.cos(psi_rad)

    def _resid_vec(theta: np.ndarray) -> np.ndarray:
        P_t = float(np.exp(np.clip(theta[0], math.log(20.0), math.log(6000.0))))
        e_t = float(1.0 / (1.0 + math.exp(-np.clip(theta[1], -5.0, 3.0)))) * 0.96
        tp_t = float(theta[2])
        _, b_t = solve_linear_thiele_innes(
            t_days, psi_rad, pif_al, al_mas, err_mas, P_t, e_t, tp_t, sigma_jit=sigma_jit
        )
        mean_anom = 2.0 * np.pi * (t_days - tp_t) / P_t
        e_anom = solve_kepler_e(mean_anom, e_t)
        x = np.cos(e_anom) - e_t
        y = math.sqrt(max(1e-8, 1.0 - e_t * e_t)) * np.sin(e_anom)
        X = np.column_stack(
            [s_psi, c_psi, pif_al, t_yr * s_psi, t_yr * c_psi, x * c_psi, x * s_psi, y * c_psi, y * s_psi]
        )
        return (al_mas - X @ b_t) * w

    e_clip = np.clip(e0 / 0.96, 1e-3, 1.0 - 1e-3)
    theta0 = np.array([math.log(P0), math.log(e_clip / (1.0 - e_clip)), tp0])
    try:
        res = least_squares(_resid_vec, theta0, max_nfev=40, xtol=1e-4, ftol=1e-4)
        P_hat = float(np.exp(np.clip(res.x[0], math.log(20.0), math.log(6000.0))))
        e_hat = float(1.0 / (1.0 + math.exp(-np.clip(res.x[1], -5.0, 3.0)))) * 0.96
        tp_hat = float(res.x[2])
        chi2_hat, beta_hat = solve_linear_thiele_innes(
            t_days, psi_rad, pif_al, al_mas, err_mas, P_hat, e_hat, tp_hat, sigma_jit=sigma_jit
        )
        if chi2_hat < best_chi2:
            best_chi2 = chi2_hat
            P0, e0, tp0 = P_hat, e_hat, tp_hat
            best_beta = beta_hat
    except Exception:
        pass

    plx_hat = max(1e-3, float(best_beta[2]))
    a0_mas, inc_rad, omega_rad, Omega_rad = thiele_innes_to_campbell(
        best_beta[5], best_beta[6], best_beta[7], best_beta[8]
    )
    p_yr = P0 / DAYS_PER_YEAR
    f_m = ((a0_mas / plx_hat) ** 3) / max(1e-6, p_yr * p_yr)
    m2_hat = solve_m2_from_mass_function(f_m, max(0.3, m1_msun))
    dof_12 = max(1, len(al_mas) - 12)

    return {
        "ok": True,
        "period_d": float(P0),
        "ecc": float(e0),
        "tp_days": float(tp0),
        "a0_mas": float(a0_mas),
        "inc_deg": float(math.degrees(inc_rad)),
        "parallax_mas": float(best_beta[2]),
        "f_m_msun": float(f_m),
        "m2_msun": float(m2_hat),
        "chi2_5": null_stats["chi2_5"],
        "chi2_scan": null_stats["chi2_scan"],
        "chi2_orb": float(best_chi2),
        "red_chi2_orb": float(best_chi2 / dof_12),
        "delta_chi2_vs_5p": float(max(0.0, null_stats["chi2_5"] - best_chi2)),
        "delta_chi2_vs_scan": float(max(0.0, null_stats["chi2_scan"] - best_chi2)),
        "delta_chi2_scan": null_stats["delta_chi2_scan"],
    }
