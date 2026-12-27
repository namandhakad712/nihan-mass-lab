"""Gate 5B: Quantitative UV + Optical + IR Dark-Companion Veto (GALEX / Swift-UVOT / u-band / SPHEREx).

Separates hidden hot main-sequence B/A/F companions (and inner binaries) orbiting cool evolved
red giants from genuinely dark compact objects (dormant black holes and heavy neutron stars)
using Cardelli-Clayton-Mathis (1989, R_V=3.1) UV-to-IR extinction and conservative SFD dust bounds.
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from nihan_mass_lab.physics_solver import (
    C_CGS,
    H_CGS,
    K_CGS,
    R_SUN_PC,
    classify_primary_cmd,
    ms_mass_to_teff_radius,
)

VIZIER_CFA_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
IRSA_DUST_URL = "https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"

# AB zero-point flux density in mJy (3631 Jy = 3.631e6 mJy)
ZP_AB_MJY = 3.631e6

# Effective wavelengths (um) for UV & blue bands
UV_BAND_LAMBDA_UM = {
    "GALEX_FUV": 0.1528,
    "GALEX_NUV": 0.2271,
    "UVOT_UVW2": 0.2030,
    "UVOT_UVM2": 0.2231,
    "UVOT_UVW1": 0.2634,
    "UVOT_U": 0.3465,
    "SMSS_u": 0.3500,
    "SMSS_v": 0.3840,
    "SMSS_g": 0.5100,
    "SDSS_u": 0.3543,
    "SDSS_g": 0.4770,
}


def ab_mag_to_mjy(mag_ab: float, mag_err: float = 0.08) -> Tuple[float, float]:
    """Convert AB magnitude to flux density in mJy and uncertainty."""
    flux = ZP_AB_MJY * (10.0 ** (-0.4 * float(mag_ab)))
    err = flux * 0.4 * math.log(10.0) * max(0.02, float(mag_err))
    return float(flux), float(err)


def ccm89_a_lambda_over_av(lam_um: np.ndarray, r_v: float = 3.1) -> np.ndarray:
    """Cardelli, Clayton & Mathis (1989) R_V=3.1 extinction curve A(lambda)/A_V from 0.12 to 5.0 um.

    Produces A_FUV / E(B-V) ~ 8.1-8.3 (0.153 um) and captures the 2175 A bump in NUV (0.227 um).
    """
    lam = np.asarray(lam_um, dtype=np.float64)
    x = 1.0 / np.maximum(lam, 0.12)  # inverse wavelength in um^-1
    a = np.zeros_like(x)
    b = np.zeros_like(x)

    # Infrared: 0.3 <= x < 1.1 (extend smoothly to x < 0.3 -> 5 um)
    m_ir = x < 1.1
    if np.any(m_ir):
        xi = np.maximum(x[m_ir], 0.15)
        a[m_ir] = 0.574 * (xi ** 1.61)
        b[m_ir] = -0.527 * (xi ** 1.61)

    # Optical / NIR: 1.1 <= x < 3.3
    m_opt = (x >= 1.1) & (x < 3.3)
    if np.any(m_opt):
        y = x[m_opt] - 1.82
        a[m_opt] = (
            1.0
            + 0.17699 * y
            - 0.50447 * (y ** 2)
            - 0.02427 * (y ** 3)
            + 0.72085 * (y ** 4)
            + 0.01979 * (y ** 5)
            - 0.77530 * (y ** 6)
            + 0.32999 * (y ** 7)
        )
        b[m_opt] = (
            1.41338 * y
            + 2.28305 * (y ** 2)
            + 1.07233 * (y ** 3)
            - 5.38434 * (y ** 4)
            - 0.62251 * (y ** 5)
            + 5.30260 * (y ** 6)
            - 2.09002 * (y ** 7)
        )

    # Ultraviolet: 3.3 <= x <= 8.5 (includes 2175 A bump at x0 = 4.6 um^-1)
    m_uv = x >= 3.3
    if np.any(m_uv):
        xu = np.minimum(x[m_uv], 8.5)
        fa = np.zeros_like(xu)
        fb = np.zeros_like(xu)
        m_fuv = xu >= 5.9
        if np.any(m_fuv):
            dx = xu[m_fuv] - 5.9
            fa[m_fuv] = -0.04473 * (dx ** 2) - 0.009779 * (dx ** 3)
            fb[m_fuv] = 0.2130 * (dx ** 2) + 0.1207 * (dx ** 3)
        a[m_uv] = 1.752 - 0.316 * xu - 0.104 / ((xu - 4.67) ** 2 + 0.341) + fa
        b[m_uv] = -3.090 + 1.825 * xu + 1.206 / ((xu - 4.62) ** 2 + 0.263) + fb

    ratio = a + b / float(r_v)
    return np.maximum(0.01, ratio)


def uv_optical_ir_photosphere_mjy(
    lam_um: np.ndarray,
    teff_k: float,
    radius_rsun: float,
    dist_pc: float,
    av_mag: float = 0.0,
    apply_cool_uv_blanketing: bool = True,
) -> np.ndarray:
    """CCM89-extincted photospheric flux density (mJy) from FUV (0.15 um) to MIR (5.0 um).

    Includes the H-minus 1.64 um bump for cool/solar stars and empirical UV metal line
    blanketing below 0.38 um for cool stars (Teff < 6500 K).
    """
    lam = np.asarray(lam_um, dtype=np.float64)
    lam_cm = lam * 1e-4
    x = np.clip((H_CGS * C_CGS) / (lam_cm * K_CGS * max(1800.0, float(teff_k))), 1e-3, 180.0)
    b_nu = (2.0 * H_CGS * C_CGS) / (lam_cm ** 3) / np.expm1(x)
    theta_rad = (float(radius_rsun) * R_SUN_PC) / max(1.0, float(dist_pc))
    flux = np.pi * (theta_rad ** 2) * b_nu * 1e26

    # H-minus opacity minimum bump near 1.64 um for cool/solar stars
    if teff_k < 6800.0:
        amp = 0.14 * np.clip((6800.0 - teff_k) / 2800.0, 0.0, 1.0)
        flux = flux * (1.0 + amp * np.exp(-0.5 * ((lam - 1.64) / 0.28) ** 2))

    # Cool-star UV metal line blanketing (Fe/Mg II/Ca II absorption below 0.38 um)
    # Hot B/A/early-F stars (Teff >= 7200 K) and white dwarfs are unaffected.
    if apply_cool_uv_blanketing and teff_k < 6500.0:
        cool_frac = float(np.clip((6500.0 - teff_k) / 2200.0, 0.0, 1.0))
        uv_mask = lam < 0.38
        if np.any(uv_mask):
            # Smooth attenuation from 1.0 at 0.38 um down to ~0.15-0.35 at 0.22 um for K/G giants
            depth = np.clip((0.38 - lam[uv_mask]) / 0.18, 0.0, 1.0)
            atten_blanket = 10.0 ** (-0.65 * cool_frac * depth)
            flux = flux.copy()
            flux[uv_mask] *= atten_blanket

    if av_mag > 0.0:
        a_lam = float(av_mag) * ccm89_a_lambda_over_av(lam, r_v=3.1)
        flux = flux * (10.0 ** (-0.4 * a_lam))
    return flux


def ms_mass_to_teff_radius_extended(mass_msun: float) -> Tuple[float, float]:
    """Empirical MS mass-Teff-radius relation extended cleanly up to 15 Msun (B/A/F/G/K/M stars)."""
    m = float(np.clip(mass_msun, 0.08, 15.0))
    if m <= 6.0:
        return ms_mass_to_teff_radius(m)
    # B-type main sequence (6..15 Msun): L ~ 1.4 M^3.5, R ~ 1.15 M^0.60
    lum = 1.4 * (m ** 3.5)
    rad = 1.15 * (m ** 0.60)
    teff = 5772.0 * ((lum / max(1e-6, rad * rad)) ** 0.25)
    return float(np.clip(teff, 2400.0, 30000.0)), float(rad)


def _censored_chi2(
    f_mod: np.ndarray,
    f_obs: np.ndarray,
    f_err: np.ndarray,
    is_ul: np.ndarray,
) -> float:
    """Exact Gaussian chi2 for detections + one-sided Tobit upper-limit penalty for non-detections."""
    det = ~is_ul
    c2 = 0.0
    if np.any(det):
        c2 += float(np.sum(((f_obs[det] - f_mod[det]) / f_err[det]) ** 2))
    if np.any(is_ul):
        # f_obs[is_ul] is 3-sigma upper limit; f_err[is_ul] is 1-sigma flux noise (f_ul / 3)
        excess = np.maximum(0.0, f_mod[is_ul] - f_obs[is_ul])
        c2 += float(np.sum((excess / np.maximum(1e-12, f_err[is_ul])) ** 2))
    return float(c2)


def compute_uv_ir_veto(
    sed_df: pd.DataFrame,
    m2_msun: float,
    m1_msun: float,
    parallax_mas: float,
    parallax_err_mas: float = 0.08,
    bp_rp: float = 1.0,
    g_mag: float = 14.0,
    ag_gspphot: Optional[float] = None,
    av_sfd_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Gate 5B: Joint UV + Optical + IR dark-companion veto with conservative extinction bounds.

    Parameters
    ----------
    sed_df : DataFrame with columns ['lambda_um', 'flux_mjy', 'flux_err_mjy'] and optional
        ['source', 'band', 'edge_excess_ratio', 'is_upper_limit'].
        Rows with is_upper_limit=True represent 3-sigma flux upper limits (with flux_err_mjy = flux_ul / 3).
    ag_gspphot : Gaia DR3/DR4 G-band extinction if available (A_V ~ A_G / 0.84).
    av_sfd_max : Conservative Galactic total line-of-sight A_V from SFD/SandF dust map.

    Hard Scientific Rule for Red Giants
    -----------------------------------
    Evaluates Delta BIC_{UV+IR} at BOTH nominal A_V and conservative high extinction
    A_{V,cons} = min(A_{V,SFD}, A_{V,nom} + 0.5 mag) across parallax +/- 1 sigma.
    Promotes a giant to DARK_UV_IR_CONFIRMED ONLY if Delta BIC_{UV+IR} > +10 survives
    even at the conservative high-extinction bound AND UV data actively constrain H1.
    """
    if sed_df is None or sed_df.empty or not (np.isfinite(parallax_mas) and parallax_mas > 0.05):
        return {
            "uv_ir_status": "UV_UNCONSTRAINED",
            "delta_bic_uv_ir_nominal": 0.0,
            "delta_bic_uv_ir_conservative": 0.0,
            "uv_excess_sigma": 0.0,
            "has_uv_constraint": False,
            "n_uv_detections": 0,
            "n_uv_upper_limits": 0,
            "uv_bands_used": [],
        }

    lam_all = sed_df["lambda_um"].to_numpy(dtype=np.float64)
    f_all = sed_df["flux_mjy"].to_numpy(dtype=np.float64)
    e_all = sed_df["flux_err_mjy"].to_numpy(dtype=np.float64)
    edge_all = (
        sed_df["edge_excess_ratio"].to_numpy(dtype=np.float64)
        if "edge_excess_ratio" in sed_df.columns
        else np.zeros_like(lam_all)
    )
    ul_all = (
        sed_df["is_upper_limit"].fillna(False).to_numpy(dtype=bool)
        if "is_upper_limit" in sed_df.columns
        else np.zeros(len(lam_all), dtype=bool)
    )
    band_all = (
        sed_df["band"].astype(str).to_numpy()
        if "band" in sed_df.columns
        else np.array([f"lam_{x:.3f}" for x in lam_all])
    )

    valid = np.isfinite(lam_all) & np.isfinite(f_all) & np.isfinite(e_all) & (f_all > 0.0) & (e_all > 0.0)
    if np.sum(valid & (~ul_all)) < 4:
        return {
            "uv_ir_status": "UV_UNCONSTRAINED",
            "delta_bic_uv_ir_nominal": 0.0,
            "delta_bic_uv_ir_conservative": 0.0,
            "uv_excess_sigma": 0.0,
            "has_uv_constraint": False,
            "n_uv_detections": 0,
            "n_uv_upper_limits": 0,
            "uv_bands_used": [],
        }

    lam = lam_all[valid]
    f_obs = f_all[valid]
    e_raw = e_all[valid]
    is_ul = ul_all[valid]
    bands = band_all[valid]
    edge_v = np.where(np.isfinite(edge_all[valid]), edge_all[valid], 0.0)

    cmd = classify_primary_cmd(g_mag, bp_rp, parallax_mas)
    r_lo, r_hi = cmd["r1_bounds"]
    teff_init = float(np.clip(8400.0 - 2700.0 * np.clip(bp_rp if np.isfinite(bp_rp) else 1.0, 0.2, 2.6), 3100.0, 9200.0))
    dist_nom = 1000.0 / float(parallax_mas)

    sys_floor = 0.07 if (cmd["is_giant"] and teff_init < 4700.0) else 0.045
    # Add higher calibration floor (12%) on UV detections for model atmosphere robustness
    band_floor = np.where(lam < 0.40, 0.12, sys_floor)
    f_err = np.where(is_ul, np.maximum(e_raw, f_obs / 3.0), np.sqrt(e_raw ** 2 + (band_floor * f_obs) ** 2))
    f_err = f_err * np.where((~is_ul) & (edge_v > 0.5), 2.5, 1.0)

    uv_mask = lam < 0.40
    n_uv_det = int(np.sum(uv_mask & (~is_ul)))
    n_uv_ul = int(np.sum(uv_mask & is_ul))
    uv_bands_used = [str(b) for b in bands[uv_mask]]
    has_uv_data = (n_uv_det + n_uv_ul) > 0

    # Derive A_V bounds from Gaia ag_gspphot and SFD total line-of-sight dust
    av_sfd_cap = float(av_sfd_max) if (av_sfd_max is not None and np.isfinite(av_sfd_max) and av_sfd_max >= 0.0) else 4.0
    av_sfd_cap = float(np.clip(av_sfd_cap, 0.05, 8.0))
    av_gaia_est = (float(ag_gspphot) / 0.84) if (ag_gspphot is not None and np.isfinite(ag_gspphot) and ag_gspphot >= 0.0) else None
    av_upper_fit = min(4.0, max(0.35, av_sfd_cap * 1.15))

    # Fit H0 (single primary photosphere + dark companion) primarily on optical+IR detections,
    # while checking UV compatibility. Fitting H0 on optical+IR first avoids pulling Teff1 artificially
    # upward to chase a hot B/A companion's UV excess!
    opt_ir_det = (~is_ul) & (lam >= 0.40)
    if np.sum(opt_ir_det) < 4:
        opt_ir_det = ~is_ul

    def _fit_h0_optical_ir(dist_pc: float, av_fixed: Optional[float] = None) -> Tuple[float, float, float, float]:
        best_c2 = np.inf
        best_p = (teff_init, 1.0, av_fixed if av_fixed is not None else 0.15)
        iv_oi = 1.0 / (f_err[opt_ir_det] ** 2)
        lam_oi = lam[opt_ir_det]
        f_oi = f_obs[opt_ir_det]

        for t_start in (teff_init, max(3200.0, teff_init - 800.0), min(9000.0, teff_init + 800.0)):
            if av_fixed is not None:
                def _loss_1d(th):
                    t1 = float(th[0])
                    u = uv_optical_ir_photosphere_mjy(lam_oi, t1, 1.0, dist_pc, av_mag=av_fixed)
                    r2 = float(np.clip(np.sum(u * f_oi * iv_oi) / max(1e-30, float(np.sum(u * u * iv_oi))), r_lo * r_lo, r_hi * r_hi))
                    f_full = r2 * uv_optical_ir_photosphere_mjy(lam, t1, 1.0, dist_pc, av_mag=av_fixed)
                    return _censored_chi2(f_full, f_obs, f_err, is_ul)

                res = minimize(_loss_1d, x0=np.array([t_start]), bounds=[(2800.0, 11500.0)], method="L-BFGS-B")
                if float(res.fun) < best_c2:
                    t1 = float(res.x[0])
                    u = uv_optical_ir_photosphere_mjy(lam_oi, t1, 1.0, dist_pc, av_mag=av_fixed)
                    r2 = float(np.clip(np.sum(u * f_oi * iv_oi) / max(1e-30, float(np.sum(u * u * iv_oi))), r_lo * r_lo, r_hi * r_hi))
                    best_c2 = float(res.fun)
                    best_p = (t1, math.sqrt(r2), float(av_fixed))
            else:
                av_init = float(np.clip(av_gaia_est if av_gaia_est is not None else 0.15, 0.0, av_upper_fit))

                def _loss_2d(th):
                    t1, av = float(th[0]), float(th[1])
                    u = uv_optical_ir_photosphere_mjy(lam_oi, t1, 1.0, dist_pc, av_mag=max(0.0, av))
                    r2 = float(np.clip(np.sum(u * f_oi * iv_oi) / max(1e-30, float(np.sum(u * u * iv_oi))), r_lo * r_lo, r_hi * r_hi))
                    # Fit primary parameters on optical+IR + weak prior toward Gaia A_V if available
                    resid_oi = (f_oi - r2 * u) / f_err[opt_ir_det]
                    c2_oi = float(np.sum(resid_oi * resid_oi))
                    if av_gaia_est is not None:
                        c2_oi += ((av - av_gaia_est) / 0.25) ** 2
                    return c2_oi

                res = minimize(
                    _loss_2d,
                    x0=np.array([t_start, av_init]),
                    bounds=[(2800.0, 11500.0), (0.0, av_upper_fit)],
                    method="L-BFGS-B",
                )
                t1, av = float(res.x[0]), float(res.x[1])
                u = uv_optical_ir_photosphere_mjy(lam_oi, t1, 1.0, dist_pc, av_mag=av)
                r2 = float(np.clip(np.sum(u * f_oi * iv_oi) / max(1e-30, float(np.sum(u * u * iv_oi))), r_lo * r_lo, r_hi * r_hi))
                f_full = r2 * uv_optical_ir_photosphere_mjy(lam, t1, 1.0, dist_pc, av_mag=av)
                c2_full = _censored_chi2(f_full, f_obs, f_err, is_ul)
                if c2_full < best_c2:
                    best_c2 = c2_full
                    best_p = (t1, math.sqrt(r2), av)
        return best_c2, best_p[0], best_p[1], best_p[2]

    chi2_h0_nom, t1_nom, r1_nom, av_nom = _fit_h0_optical_ir(dist_nom, av_fixed=None)
    # Conservative upper extinction bound for testing whether H1 could hide behind heavier dust
    av_cons = float(min(av_sfd_cap, max(av_nom, av_gaia_est or 0.0) + 0.50))
    # For UV detections, compute observed UV excess significance above H0 (single primary)
    f_h0_nom = uv_optical_ir_photosphere_mjy(lam, t1_nom, r1_nom, dist_nom, av_mag=av_nom)
    uv_det_mask = uv_mask & (~is_ul)
    if np.any(uv_det_mask):
        uv_excess_vals = (f_obs[uv_det_mask] - f_h0_nom[uv_det_mask]) / f_err[uv_det_mask]
        uv_excess_sigma = float(np.max(uv_excess_vals))
        uv_ratio_max = float(np.max(f_obs[uv_det_mask] / np.maximum(1e-12, f_h0_nom[uv_det_mask])))
    else:
        uv_excess_sigma = 0.0
        uv_ratio_max = 1.0

    # Companion templates for dynamical mass M2
    m2_c = float(np.clip(m2_msun, 0.4, 25.0))
    t_s, r_s = ms_mass_to_teff_radius_extended(m2_c)
    t_t, r_t = ms_mass_to_teff_radius_extended(0.5 * m2_c)
    t_u1, r_u1 = ms_mass_to_teff_radius_extended(0.7 * m2_c)
    t_u2, r_u2 = ms_mass_to_teff_radius_extended(0.3 * m2_c)
    t_tr, r_tr = ms_mass_to_teff_radius_extended(m2_c / 3.0)
    # ONe / CO WD radius scaling: ~0.0055 Rsun at 1.22 Msun, ~0.008 Rsun at 0.9 Msun
    r_wd = 0.0055 if m2_c >= 1.1 else 0.0080

    def _comp_flux(dist_pc: float, av: float, template: str) -> np.ndarray:
        if template == "single_ms":
            return uv_optical_ir_photosphere_mjy(lam, t_s, r_s, dist_pc, av_mag=av)
        if template == "twin_ms":
            return 2.0 * uv_optical_ir_photosphere_mjy(lam, t_t, r_t, dist_pc, av_mag=av)
        if template == "unequal_bin":
            return (
                uv_optical_ir_photosphere_mjy(lam, t_u1, r_u1, dist_pc, av_mag=av)
                + uv_optical_ir_photosphere_mjy(lam, t_u2, r_u2, dist_pc, av_mag=av)
            )
        if template == "triple_ms":
            return 3.0 * uv_optical_ir_photosphere_mjy(lam, t_tr, r_tr, dist_pc, av_mag=av)
        if template == "hot_wd_15k":
            return uv_optical_ir_photosphere_mjy(lam, 15000.0, r_wd, dist_pc, av_mag=av, apply_cool_uv_blanketing=False)
        if template == "hot_wd_20k":
            return uv_optical_ir_photosphere_mjy(lam, 20000.0, r_wd, dist_pc, av_mag=av, apply_cool_uv_blanketing=False)
        return np.zeros_like(lam)

    def _eval_templates_at_av(dist_pc: float, av_val: float, tmpls: List[str]) -> Tuple[float, Dict[str, float], str]:
        c2_h0_at_av, t1_av, _, _ = _fit_h0_optical_ir(dist_pc, av_fixed=av_val)
        c2_by_tmpl: Dict[str, float] = {}
        best_c2_h1 = np.inf
        best_name = tmpls[0]
        det_mask = ~is_ul
        for tmpl in tmpls:
            f2 = _comp_flux(dist_pc, av_val, tmpl)

            def _loss_h1(th):
                t1 = float(th[0])
                u = uv_optical_ir_photosphere_mjy(lam, t1, 1.0, dist_pc, av_mag=av_val)
                iv = 1.0 / (f_err[det_mask] ** 2)
                y_sub = np.maximum(0.0, f_obs[det_mask] - f2[det_mask])
                r2 = float(np.clip(np.sum(u[det_mask] * y_sub * iv) / max(1e-30, float(np.sum(u[det_mask] ** 2 * iv))), r_lo * r_lo, r_hi * r_hi))
                return _censored_chi2(r2 * u + f2, f_obs, f_err, is_ul)

            res1 = minimize(_loss_h1, x0=np.array([t1_av]), bounds=[(2800.0, 11500.0)], method="L-BFGS-B")
            c2_1 = float(res1.fun)
            c2_by_tmpl[tmpl] = c2_1
            if c2_1 < best_c2_h1:
                best_c2_h1 = c2_1
                best_name = tmpl
        return float(best_c2_h1 - c2_h0_at_av), {k: float(v - c2_h0_at_av) for k, v in c2_by_tmpl.items()}, best_name

    # Dynamical luminous MS/multiple templates
    dyn_templates = ["single_ms", "twin_ms", "unequal_bin", "triple_ms"]

    # 1. Nominal A_V evaluation
    dbic_nom, dbic_by_tmpl_nom, best_tmpl_nom = _eval_templates_at_av(dist_nom, av_nom, dyn_templates)

    # 2. Conservative high-extinction + parallax +/- 1 sigma evaluation (take minimum Delta BIC!)
    sig_p = float(parallax_err_mas) if (np.isfinite(parallax_err_mas) and parallax_err_mas > 0.0) else 0.08
    plx_grid = [float(parallax_mas)]
    if sig_p > 0.01 * parallax_mas:
        plx_grid.append(max(0.05, float(parallax_mas) - min(sig_p, 0.30 * float(parallax_mas))))
        plx_grid.append(float(parallax_mas) + min(sig_p, 0.30 * float(parallax_mas)))

    dbic_cons_vals = []
    best_tmpl_cons = best_tmpl_nom
    min_dbic_cons = np.inf
    for plx_g in plx_grid:
        d_g = 1000.0 / plx_g
        for av_g in (av_nom, av_cons):
            db_g, _, tn_g = _eval_templates_at_av(d_g, av_g, dyn_templates)
            dbic_cons_vals.append(db_g)
            if db_g < min_dbic_cons:
                min_dbic_cons = db_g
                best_tmpl_cons = tn_g

    # 3. Separate hot ONe WD diagnostics (15 kK and 20 kK) at conservative A_V
    _, wd_dbic_nom, _ = _eval_templates_at_av(dist_nom, av_nom, ["hot_wd_15k", "hot_wd_20k"])
    _, wd_dbic_cons, _ = _eval_templates_at_av(dist_nom, av_cons, ["hot_wd_15k", "hot_wd_20k"])

    # Compute predicted UV flux ratio of the faintest dynamical companion vs primary in UV
    if np.any(uv_mask):
        f_comp_uv = np.minimum(
            _comp_flux(dist_nom, av_cons, "single_ms")[uv_mask],
            _comp_flux(dist_nom, av_cons, "triple_ms")[uv_mask],
        )
        uv_comp_to_obs = float(np.max(f_comp_uv / np.maximum(1e-12, f_obs[uv_mask])))
    else:
        uv_comp_to_obs = 0.0

    # Pure IR excess check (> 1.4 um detections)
    ir_det = (~is_ul) & (lam > 1.4)
    ir_chi2_red = (
        float(np.mean(((f_obs[ir_det] - f_h0_nom[ir_det]) / f_err[ir_det]) ** 2))
        if np.any(ir_det)
        else 0.0
    )

    # Classification strictly obeying the Wave 2 Hard Scientific Rule
    if has_uv_data and (uv_excess_sigma >= 5.0) and (dbic_nom < -10.0):
        status = "REFUTED_HOT_UV_COMPANION"
    elif has_uv_data and (uv_excess_sigma >= 5.0):
        status = "UV_EXCESS_FLAGGED"
    elif (dbic_nom < -10.0) and (min_dbic_cons < -10.0) and (ir_chi2_red > 2.0):
        status = "REFUTED_LUMINOUS_IR_EXCESS"
    elif (dbic_nom > 10.0) and (min_dbic_cons > 10.0) and (has_uv_data or not cmd["is_giant"]):
        status = "DARK_UV_IR_CONFIRMED"
    else:
        status = "UV_UNCONSTRAINED"

    return {
        "uv_ir_status": status,
        "delta_bic_uv_ir_nominal": float(dbic_nom),
        "delta_bic_uv_ir_conservative": float(min_dbic_cons),
        "delta_bic_by_template_nominal": dbic_by_tmpl_nom,
        "best_h1_template_nominal": best_tmpl_nom,
        "best_h1_template_conservative": best_tmpl_cons,
        "hot_wd_15k_delta_bic_nominal": float(wd_dbic_nom.get("hot_wd_15k", 0.0)),
        "hot_wd_15k_delta_bic_conservative": float(wd_dbic_cons.get("hot_wd_15k", 0.0)),
        "hot_wd_20k_delta_bic_nominal": float(wd_dbic_nom.get("hot_wd_20k", 0.0)),
        "hot_wd_20k_delta_bic_conservative": float(wd_dbic_cons.get("hot_wd_20k", 0.0)),
        "uv_excess_sigma": float(uv_excess_sigma),
        "uv_obs_to_h0_ratio_max": float(uv_ratio_max),
        "uv_comp_to_obs_ratio_cons": float(uv_comp_to_obs),
        "teff1_k": float(t1_nom),
        "r1_rsun": float(r1_nom),
        "av_nom_mag": float(av_nom),
        "av_cons_mag": float(av_cons),
        "av_sfd_cap_mag": float(av_sfd_cap),
        "is_giant_primary": bool(cmd["is_giant"]),
        "has_uv_constraint": bool(has_uv_data),
        "n_uv_detections": n_uv_det,
        "n_uv_upper_limits": n_uv_ul,
        "uv_bands_used": uv_bands_used,
    }


# ---------------------------------------------------------------------------
# Live Multi-Archive UV, Blue-Optical, Dust, and X-Ray Query Clients
# ---------------------------------------------------------------------------

def _vizier_cfa_cone(
    source_cat: str,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 6.0,
    max_rows: int = 5,
    timeout: int = 15,
) -> Dict[str, Any]:
    """Query VizieR CfA asu-tsv endpoint cleanly with outage detection."""
    params = urllib.parse.urlencode(
        {
            "-source": source_cat,
            "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out.max": str(max_rows),
            "-out.form": "Tab-Separated-Values",
            "-out.add": "_r",
        }
    )
    url = f"{VIZIER_CFA_URL}?{params}"
    last_err = ""
    for att in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if "STDB_ERR" in txt or "not currently reachable" in txt or "Postgres connect error" in txt:
                last_err = "vizier_cfa_db_unreachable"
                time.sleep(0.5 * (att + 1))
                continue
            lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]
            # Header is first non-comment line, units second, dashed separator third
            if len(lines) < 4:
                return {"status": "ok", "matches": []}
            headers = [h.strip() for h in lines[0].split("\t")]
            # Find separator line (e.g. "----\t----")
            start_idx = 2
            for idx_l in range(1, min(5, len(lines))):
                if lines[idx_l].startswith("---"):
                    start_idx = idx_l + 1
                    break
            rows = []
            for ln in lines[start_idx:]:
                cols = [c.strip() for c in ln.split("\t")]
                if len(cols) == len(headers):
                    rows.append(dict(zip(headers, cols)))
            return {"status": "ok", "matches": rows}
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.6 * (att + 1))
    return {"status": "unavailable", "matches": [], "error": last_err}


def _safe_float(val: Any) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def fetch_sfd_extinction(ra_deg: float, dec_deg: float, timeout: int = 15) -> Dict[str, Any]:
    """Query NASA/IPAC IRSA Dust Extinction Service for exact SandF & SFD Galactic E(B-V) and A_V."""
    params = urllib.parse.urlencode({"locstr": f"{ra_deg:.6f} {dec_deg:+.6f} equ j2000"})
    url = f"{IRSA_DUST_URL}?{params}"
    for att in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
                xml_bytes = r.read()
            root = ET.fromstring(xml_bytes)
            ebv_sandf = float("nan")
            ebv_sfd = float("nan")
            for elem in root.iter():
                tag = elem.tag.split("}")[-1].lower()
                if tag == "meanvaluesandf" and elem.text:
                    ebv_sandf = _safe_float(elem.text.strip().split()[0])
                elif tag == "meanvaluesfd" and elem.text:
                    ebv_sfd = _safe_float(elem.text.strip().split()[0])
            ebv = ebv_sandf if math.isfinite(ebv_sandf) else ebv_sfd
            if math.isfinite(ebv):
                return {
                    "status": "ok",
                    "ebv_sandf": ebv_sandf,
                    "ebv_sfd": ebv_sfd,
                    "av_sfd_max": float(3.1 * ebv),
                }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.6 * (att + 1))
    # Fallback: conservative Galactic-latitude bound from standard cosecant law
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    # ICRS -> Galactic latitude sin(b)
    sin_b = (
        math.sin(dec_r) * math.sin(math.radians(27.12825))
        + math.cos(dec_r) * math.cos(math.radians(27.12825)) * math.cos(ra_r - math.radians(192.85948))
    )
    b_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_b))))
    av_fallback = min(5.0, 0.18 / max(0.05, abs(math.sin(math.radians(b_deg)))))
    return {
        "status": "fallback_gal_lat",
        "gal_b_deg": b_deg,
        "av_sfd_max": float(av_fallback),
    }


def fetch_mast_galex_coverage(ra_deg: float, dec_deg: float, radius_deg: float = 0.02, timeout: int = 15) -> Dict[str, Any]:
    """Query MAST CAOM API for GALEX FUV/NUV tile coverage and exposure times at (ra, dec)."""
    payload = {
        "service": "Mast.Caom.Filtered.Position",
        "format": "json",
        "params": {
            "columns": "obs_id,filters,t_exptime,obs_collection",
            "filters": [{"paramName": "obs_collection", "values": ["GALEX"]}],
            "position": f"{ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.4f}",
        },
        "pagesize": 25,
        "page": 1,
    }
    data = urllib.parse.urlencode({"request": json.dumps(payload)}).encode("utf-8")
    for att in range(2):
        try:
            req = urllib.request.Request(MAST_INVOKE_URL, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                res = json.loads(r.read().decode("utf-8"))
            rows = res.get("data") or []
            fuv_exp = 0.0
            nuv_exp = 0.0
            for rw in rows:
                flt = str(rw.get("filters", "") or "").upper()
                texp = _safe_float(rw.get("t_exptime"))
                if not math.isfinite(texp) or texp <= 0:
                    continue
                if "FUV" in flt:
                    fuv_exp = max(fuv_exp, texp)
                if "NUV" in flt:
                    nuv_exp = max(nuv_exp, texp)
            return {
                "status": "ok",
                "in_galex_footprint": bool(fuv_exp > 0 or nuv_exp > 0),
                "fuv_max_exptime_s": float(fuv_exp),
                "nuv_max_exptime_s": float(nuv_exp),
                "n_tiles": int(len(rows)),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.5 * (att + 1))
    return {"status": "unavailable", "in_galex_footprint": None, "error": last_err}


def fetch_galex_uv_photometry(ra_deg: float, dec_deg: float, radius_arcsec: float = 6.0) -> Dict[str, Any]:
    """Query VizieR GALEX AIS & MIS (II/335) + MAST exposure coverage for detections or 3-sigma limits."""
    res_mis = _vizier_cfa_cone("II/335/galex_mis", ra_deg, dec_deg, radius_arcsec=radius_arcsec, max_rows=3)
    res_ais = _vizier_cfa_cone("II/335/galex_ais", ra_deg, dec_deg, radius_arcsec=radius_arcsec, max_rows=3)

    best_row = None
    survey_used = None
    for sname, res in (("MIS", res_mis), ("AIS", res_ais)):
        if res.get("status") == "ok" and res.get("matches"):
            best_row = res["matches"][0]
            survey_used = sname
            break

    out: Dict[str, Any] = {
        "status": "ok" if (res_ais.get("status") == "ok" or res_mis.get("status") == "ok") else "unavailable",
        "survey": survey_used,
        "fuv_mag_ab": None,
        "fuv_err": None,
        "nuv_mag_ab": None,
        "nuv_err": None,
        "fuv_ul_ab": None,
        "nuv_ul_ab": None,
        "fuv_exptime_s": 0.0,
        "nuv_exptime_s": 0.0,
        "sep_arcsec": None,
        "in_galex_footprint": False,
    }

    if best_row is not None:
        out["in_galex_footprint"] = True
        out["sep_arcsec"] = _safe_float(best_row.get("_r"))
        f_m = _safe_float(best_row.get("FUVmag"))
        f_e = _safe_float(best_row.get("e_FUVmag"))
        n_m = _safe_float(best_row.get("NUVmag"))
        n_e = _safe_float(best_row.get("e_NUVmag"))
        f_exp = _safe_float(best_row.get("Fafl"))  # fallback check below
        # VizieR II/335 uses Fexp / Nexp for exposure time
        f_exp = _safe_float(best_row.get("Fexp"))
        n_exp = _safe_float(best_row.get("Nexp"))
        if math.isfinite(f_exp) and f_exp > 0:
            out["fuv_exptime_s"] = f_exp
        if math.isfinite(n_exp) and n_exp > 0:
            out["nuv_exptime_s"] = n_exp
        if math.isfinite(f_m) and 8.0 < f_m < 26.0:
            out["fuv_mag_ab"] = f_m
            out["fuv_err"] = f_e if (math.isfinite(f_e) and f_e > 0) else 0.15
        if math.isfinite(n_m) and 8.0 < n_m < 26.0:
            out["nuv_mag_ab"] = n_m
            out["nuv_err"] = n_e if (math.isfinite(n_e) and n_e > 0) else 0.15

    # If either FUV or NUV is undetected, check MAST CAOM for real tile exposure to compute exact 3-sigma UL
    if out["fuv_mag_ab"] is None or out["nuv_mag_ab"] is None:
        cov = fetch_mast_galex_coverage(ra_deg, dec_deg)
        if cov.get("status") == "ok" and cov.get("in_galex_footprint"):
            out["in_galex_footprint"] = True
            out["fuv_exptime_s"] = max(out["fuv_exptime_s"], float(cov.get("fuv_max_exptime_s", 0.0)))
            out["nuv_exptime_s"] = max(out["nuv_exptime_s"], float(cov.get("nuv_max_exptime_s", 0.0)))

        # Standard Bianchi et al. (2017) GALEX depth scaling: AIS (~100s) 3-sigma ~ 19.9 FUV / 20.8 NUV,
        # scaling as +1.25 * log10(t_exp / 100s), conservatively capped at 22.8 / 23.2 AB
        if out["fuv_mag_ab"] is None and out["fuv_exptime_s"] >= 50.0:
            ul_fuv = min(22.8, 19.8 + 1.25 * math.log10(out["fuv_exptime_s"] / 100.0))
            out["fuv_ul_ab"] = float(ul_fuv)
        if out["nuv_mag_ab"] is None and out["nuv_exptime_s"] >= 50.0:
            ul_nuv = min(23.2, 20.7 + 1.25 * math.log10(out["nuv_exptime_s"] / 100.0))
            out["nuv_ul_ab"] = float(ul_nuv)

    return out


def fetch_swift_uvot_photometry(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    """Query VizieR Swift-UVOT Serendipitous Source Catalog (II/339/uvotssc1)."""
    res = _vizier_cfa_cone("II/339/uvotssc1", ra_deg, dec_deg, radius_arcsec=radius_arcsec, max_rows=3)
    out: Dict[str, Any] = {"status": res.get("status", "unavailable"), "bands": {}}
    if res.get("status") == "ok" and res.get("matches"):
        rw = res["matches"][0]
        for bkey, mcol, ecol in [
            ("UVOT_UVW2", "UVW2.AB", "e_UVW2"),
            ("UVOT_UVM2", "UVM2.AB", "e_UVM2"),
            ("UVOT_UVW1", "UVW1.AB", "e_UVW1"),
            ("UVOT_U", "U.AB", "e_U"),
        ]:
            mv = _safe_float(rw.get(mcol))
            if math.isfinite(mv) and 8.0 < mv < 25.0:
                ev = _safe_float(rw.get(ecol))
                out["bands"][bkey] = {"mag_ab": mv, "err": ev if (math.isfinite(ev) and ev > 0) else 0.12}
    return out


def fetch_blue_u_photometry(ra_deg: float, dec_deg: float, radius_arcsec: float = 4.0) -> Dict[str, Any]:
    """Query SkyMapper DR4 (II/379/smssdr4) and SDSS DR16 (V/154/sdss16) for u/v/g AB photometry."""
    out: Dict[str, Any] = {"status": "ok", "bands": {}}
    if dec_deg < 16.0:
        r_sm = _vizier_cfa_cone("II/379/smssdr4", ra_deg, dec_deg, radius_arcsec=radius_arcsec, max_rows=2)
        if r_sm.get("status") == "ok" and r_sm.get("matches"):
            rw = r_sm["matches"][0]
            for bkey, mcol, ecol in [
                ("SMSS_u", "uPSF", "e_uPSF"),
                ("SMSS_v", "vPSF", "e_vPSF"),
                ("SMSS_g", "gPSF", "e_gPSF"),
            ]:
                mv = _safe_float(rw.get(mcol))
                if math.isfinite(mv) and 7.0 < mv < 23.0:
                    ev = _safe_float(rw.get(ecol))
                    out["bands"][bkey] = {"mag_ab": mv, "err": ev if (math.isfinite(ev) and ev > 0) else 0.06}
    if dec_deg > -25.0:
        r_sd = _vizier_cfa_cone("V/154/sdss16", ra_deg, dec_deg, radius_arcsec=radius_arcsec, max_rows=2)
        if r_sd.get("status") == "ok" and r_sd.get("matches"):
            rw = r_sd["matches"][0]
            for bkey, mcol, ecol in [("SDSS_u", "umag", "e_umag"), ("SDSS_g", "gmag", "e_gmag")]:
                mv = _safe_float(rw.get(mcol))
                if math.isfinite(mv) and 8.0 < mv < 24.0:
                    ev = _safe_float(rw.get(ecol))
                    out["bands"][bkey] = {"mag_ab": mv, "err": ev if (math.isfinite(ev) and ev > 0) else 0.05}
    return out


def fetch_xray_counterparts(ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0) -> Dict[str, Any]:
    """Query eROSITA eRASS1-DE (J/A+A/682/A34/erass1-m), 4XMM-DR13 (IX/69/xmm4d13s), and Chandra CSC2.1 (IX/70/csc21)."""
    out: Dict[str, Any] = {"status": "ok", "hits": [], "catalogs_checked": []}
    for cname, cat_id in [
        ("eRASS1-DE", "J/A+A/682/A34/erass1-m"),
        ("4XMM-DR13", "IX/69/xmm4d13s"),
        ("CSC2.1", "IX/70/csc21"),
    ]:
        res = _vizier_cfa_cone(cat_id, ra_deg, dec_deg, radius_arcsec=radius_arcsec, max_rows=3)
        if res.get("status") == "ok":
            out["catalogs_checked"].append(cname)
            for m in res.get("matches", []):
                m_rec = {"catalog": cname, "sep_arcsec": _safe_float(m.get("_r"))}
                for k in ("IAUNAME", "4XMM", "2CXO", "Flux1", "Flux8", "Fml1", "ML1"):
                    if k in m and m[k]:
                        m_rec[k] = m[k]
                out["hits"].append(m_rec)
    out["xray_detected"] = len(out["hits"]) > 0
    return out


def build_uv_sed_rows(
    galex: Dict[str, Any],
    uvot: Optional[Dict[str, Any]] = None,
    blue_u: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Convert fetched UV/blue archive dicts into standardized SED DataFrame rows (detections & 3-sigma ULs)."""
    rows: List[Dict[str, Any]] = []
    if isinstance(galex, dict):
        if galex.get("fuv_mag_ab") is not None:
            flx, err = ab_mag_to_mjy(galex["fuv_mag_ab"], galex.get("fuv_err") or 0.15)
            rows.append({
                "source": "GALEX", "band": "GALEX_FUV", "lambda_um": UV_BAND_LAMBDA_UM["GALEX_FUV"],
                "flux_mjy": flx, "flux_err_mjy": err, "edge_excess_ratio": 0.0, "is_upper_limit": False,
            })
        elif galex.get("fuv_ul_ab") is not None:
            flx_ul, _ = ab_mag_to_mjy(galex["fuv_ul_ab"], 0.10)
            rows.append({
                "source": "GALEX_UL", "band": "GALEX_FUV", "lambda_um": UV_BAND_LAMBDA_UM["GALEX_FUV"],
                "flux_mjy": flx_ul, "flux_err_mjy": flx_ul / 3.0, "edge_excess_ratio": 0.0, "is_upper_limit": True,
            })

        if galex.get("nuv_mag_ab") is not None:
            flx, err = ab_mag_to_mjy(galex["nuv_mag_ab"], galex.get("nuv_err") or 0.15)
            rows.append({
                "source": "GALEX", "band": "GALEX_NUV", "lambda_um": UV_BAND_LAMBDA_UM["GALEX_NUV"],
                "flux_mjy": flx, "flux_err_mjy": err, "edge_excess_ratio": 0.0, "is_upper_limit": False,
            })
        elif galex.get("nuv_ul_ab") is not None:
            flx_ul, _ = ab_mag_to_mjy(galex["nuv_ul_ab"], 0.10)
            rows.append({
                "source": "GALEX_UL", "band": "GALEX_NUV", "lambda_um": UV_BAND_LAMBDA_UM["GALEX_NUV"],
                "flux_mjy": flx_ul, "flux_err_mjy": flx_ul / 3.0, "edge_excess_ratio": 0.0, "is_upper_limit": True,
            })

    if isinstance(uvot, dict):
        for bkey, rec in (uvot.get("bands") or {}).items():
            if bkey in UV_BAND_LAMBDA_UM:
                flx, err = ab_mag_to_mjy(rec["mag_ab"], rec.get("err", 0.12))
                rows.append({
                    "source": "Swift-UVOT", "band": bkey, "lambda_um": UV_BAND_LAMBDA_UM[bkey],
                    "flux_mjy": flx, "flux_err_mjy": err, "edge_excess_ratio": 0.0, "is_upper_limit": False,
                })

    if isinstance(blue_u, dict):
        for bkey, rec in (blue_u.get("bands") or {}).items():
            if bkey in UV_BAND_LAMBDA_UM and bkey.endswith(("_u", "_v")):
                flx, err = ab_mag_to_mjy(rec["mag_ab"], rec.get("err", 0.06))
                rows.append({
                    "source": "BlueOptical", "band": bkey, "lambda_um": UV_BAND_LAMBDA_UM[bkey],
                    "flux_mjy": flx, "flux_err_mjy": err, "edge_excess_ratio": 0.0, "is_upper_limit": False,
                })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["source", "band", "lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio", "is_upper_limit"]
    )
