"""SPHEREx DR1 + 2MASS + AllWISE + Gaia composite dark-companion IR excess veto (Delta BIC_IR)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

# Standard Vega/AB zero-point flux densities (mJy) for optical-IR filters
ZP_MJY = {
    "G": 3.229e6,
    "BP": 3.552e6,
    "RP": 2.555e6,
    "J": 1.594e6,
    "H": 1.024e6,
    "Ks": 6.667e5,
    "W1": 3.095e5,
    "W2": 1.718e5,
}
LAMBDA_UM = {
    "G": 0.6218,
    "BP": 0.5110,
    "RP": 0.7769,
    "J": 1.235,
    "H": 1.662,
    "Ks": 2.159,
    "W1": 3.353,
    "W2": 4.603,
}

# Physical constants for Planck B_lambda / B_nu
H_CGS = 6.62607015e-27
C_CGS = 2.99792458e10
K_CGS = 1.380649e-16
R_SUN_PC = 6.957e10 / 3.085677581e18


def mag_to_mjy(mag: float, band: str, mag_err: float = 0.03) -> Tuple[float, float]:
    """Convert apparent Vega magnitude to flux density in mJy and uncertainty."""
    zp = ZP_MJY[band]
    flux = zp * (10.0 ** (-0.4 * mag))
    err = flux * 0.4 * math.log(10.0) * max(0.015, mag_err)
    return float(flux), float(err)


def planck_mjy(lam_um: np.ndarray, teff_k: float, radius_rsun: float, dist_pc: float, av_mag: float = 0.0) -> np.ndarray:
    """Compute extincted blackbody flux density in mJy at distance dist_pc."""
    lam_cm = np.asarray(lam_um, dtype=np.float64) * 1e-4
    x = np.clip((H_CGS * C_CGS) / (lam_cm * K_CGS * max(1200.0, teff_k)), 1e-3, 100.0)
    b_nu = (2.0 * H_CGS * C_CGS) / (lam_cm**3) / np.expm1(x) * (lam_cm**2 / C_CGS)
    # 1 erg/s/cm^2/Hz = 1e26 mJy
    theta_rad = (radius_rsun * R_SUN_PC) / max(1.0, dist_pc)
    flux_mjy = np.pi * (theta_rad**2) * b_nu * 1e26
    # Simple R_V=3.1 near-IR/optical Cardelli-like power-law extinction A_lambda / A_V ~ (0.55 / lam)^1.6
    if av_mag > 0:
        a_lam = av_mag * np.minimum(1.5, (0.55 / np.maximum(lam_um, 0.3)) ** 1.55)
        flux_mjy = flux_mjy * (10.0 ** (-0.4 * a_lam))
    return flux_mjy


def ms_mass_to_teff_radius(mass_msun: float) -> Tuple[float, float]:
    """Main-sequence empirical mass-Teff and mass-radius scaling (0.08..5 Msun)."""
    m = float(np.clip(mass_msun, 0.08, 5.0))
    if m < 0.43:
        lum = 0.23 * (m**2.3)
        rad = m**0.80
    elif m < 2.0:
        lum = m**4.0
        rad = m**0.80
    else:
        lum = 1.4 * (m**3.5)
        rad = 1.15 * (m**0.60)
    teff = 5772.0 * ((lum / max(1e-6, rad * rad)) ** 0.25)
    return float(np.clip(teff, 2400.0, 14000.0)), float(rad)


def compute_delta_bic_ir(
    lam_um: np.ndarray,
    flux_mjy: np.ndarray,
    flux_err_mjy: np.ndarray,
    m2_msun: float,
    parallax_mas: float,
    bp_rp: float = 1.0,
) -> Dict[str, float]:
    """Compare H0 (single luminous star + dark companion) vs H1 (luminous MS or twin inner binary)."""
    valid = (
        np.isfinite(lam_um)
        & np.isfinite(flux_mjy)
        & np.isfinite(flux_err_mjy)
        & (flux_mjy > 0)
        & (flux_err_mjy > 0)
    )
    if np.sum(valid) < 5:
        return {"delta_bic_ir": 0.0, "teff1_k": 5500.0, "av_mag": 0.0, "ir_excess_chi2": 0.0}

    lam = lam_um[valid]
    f_obs = flux_mjy[valid]
    # Add 4% absolute calibration floor across Gaia/2MASS/SPHEREx/WISE
    f_err = np.sqrt(flux_err_mjy[valid] ** 2 + (0.04 * f_obs) ** 2)
    n_obs = len(lam)
    dist_pc = 1000.0 / max(0.05, float(parallax_mas))
    teff_init = float(np.clip(8500.0 - 2800.0 * np.clip(bp_rp, 0.2, 2.5), 3200.0, 9000.0))

    # H0: fit (Teff1, log10_R1, Av)
    def _loss_h0(theta):
        t1, log_r1, av = theta
        f_mod = planck_mjy(lam, t1, 10.0**log_r1, dist_pc, av_mag=max(0.0, av))
        return float(np.sum(((f_obs - f_mod) / f_err) ** 2))

    res0 = minimize(
        _loss_h0,
        x0=np.array([teff_init, 0.0, 0.2]),
        bounds=[(2800.0, 11000.0), (-0.8, 1.8), (0.0, 3.5)],
        method="L-BFGS-B",
    )
    chi2_h0 = float(res0.fun)
    bic_h0 = chi2_h0 + 3.0 * math.log(n_obs)

    # H1a: single MS secondary of dynamical mass m2; H1b: twin inner binary m2/2 + m2/2
    teff_s, rad_s = ms_mass_to_teff_radius(m2_msun)
    teff_t, rad_t = ms_mass_to_teff_radius(0.5 * m2_msun)

    def _fit_h1(t2: float, r2: float, mult: float) -> float:
        f2_base = mult * planck_mjy(lam, t2, r2, dist_pc, av_mag=0.0)

        def _loss(theta):
            t1, log_r1, av = theta
            atten = 10.0 ** (-0.4 * max(0.0, av) * np.minimum(1.5, (0.55 / np.maximum(lam, 0.3)) ** 1.55))
            f_mod = planck_mjy(lam, t1, 10.0**log_r1, dist_pc, av_mag=max(0.0, av)) + f2_base * atten
            return float(np.sum(((f_obs - f_mod) / f_err) ** 2))

        r = minimize(
            _loss,
            x0=res0.x,
            bounds=[(2800.0, 11000.0), (-0.8, 1.8), (0.0, 3.5)],
            method="L-BFGS-B",
        )
        return float(r.fun) + 3.0 * math.log(n_obs)

    bic_h1_single = _fit_h1(teff_s, rad_s, 1.0)
    bic_h1_twin = _fit_h1(teff_t, rad_t, 2.0)
    delta_bic = min(bic_h1_single, bic_h1_twin) - bic_h0

    # Pure IR excess (> 1.4 um) relative to H0
    ir_mask = lam > 1.4
    if np.any(ir_mask):
        f_h0 = planck_mjy(lam, float(res0.x[0]), 10.0 ** float(res0.x[1]), dist_pc, av_mag=float(res0.x[2]))
        ir_chi2 = float(np.mean(((f_obs[ir_mask] - f_h0[ir_mask]) / f_err[ir_mask]) ** 2))
    else:
        ir_chi2 = 0.0

    return {
        "delta_bic_ir": float(delta_bic),
        "bic_h0": float(bic_h0),
        "bic_h1_single": float(bic_h1_single),
        "bic_h1_twin": float(bic_h1_twin),
        "teff1_k": float(res0.x[0]),
        "av_mag": float(res0.x[2]),
        "ir_excess_chi2": float(ir_chi2),
    }
