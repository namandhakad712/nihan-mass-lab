"""Unit tests for Wave 2 scientific upgrades:
1. Gate 5B UV+Optical+IR dark-companion veto (CCM89 UV extinction, hot B/A companion rejection
   around cool red giants, conservative high-A_V dark confirmation, high-extinction unconstrained gate).
2. True Joint Astrometry + RVS Campbell MCMC + +/-7% M1 systematic propagation + Super-Chandrasekhar flag.
3. Resilient ZTF CSV light-curve parser & known-literature deduplication.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from nihan_mass_lab.archive_client import (
    check_known_literature_catalogs,
    parse_ztf_csv_lightcurve,
)
from nihan_mass_lab.critic import _rv_curve_kms, run_campbell_mcmc
from nihan_mass_lab.orbit_solver import DAYS_PER_YEAR, campbell_to_thiele_innes, solve_kepler_e
from nihan_mass_lab.uv_veto import (
    UV_BAND_LAMBDA_UM,
    ab_mag_to_mjy,
    build_uv_sed_rows,
    ccm89_a_lambda_over_av,
    compute_uv_ir_veto,
    ms_mass_to_teff_radius_extended,
    uv_optical_ir_photosphere_mjy,
)


def test_ccm89_uv_extinction_fuv_nuv_bump():
    """Verify CCM89 R_V=3.1 produces physically accurate FUV/NUV/optical/IR extinction ratios."""
    lam = np.array([0.1528, 0.2271, 0.3543, 0.5500, 1.235, 2.159, 4.603])
    a_over_av = ccm89_a_lambda_over_av(lam, r_v=3.1)
    # A_FUV / E(B-V) = 3.1 * A_FUV/A_V ~ 8.1-8.3
    assert 7.8 <= 3.1 * a_over_av[0] <= 8.6
    # 2175 A bump makes NUV extinction strong (A_NUV / E(B-V) ~ 8.0-9.5)
    assert 7.8 <= 3.1 * a_over_av[1] <= 9.6
    # V-band normalized to ~1.0; IR monotonically drops
    assert abs(a_over_av[3] - 1.0) < 0.03
    assert a_over_av[4] < 0.35
    assert a_over_av[6] < 0.08


def _make_giant_sed(
    teff_giant: float,
    r_giant: float,
    dist_pc: float,
    av_true: float,
    comp_mass_luminous: float | None = None,
    galex_ul_ab: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Build synthetic optical+IR+UV SED for a cool red giant with optional hot MS companion or GALEX ULs."""
    lam_opt_ir = np.array([0.511, 0.622, 0.777, 1.235, 1.662, 2.159, 3.353, 4.603])
    bands_opt_ir = ["BP", "G", "RP", "J", "H", "Ks", "W1", "W2"]

    f_g = uv_optical_ir_photosphere_mjy(lam_opt_ir, teff_giant, r_giant, dist_pc, av_mag=av_true)
    if comp_mass_luminous is not None:
        t2, r2 = ms_mass_to_teff_radius_extended(comp_mass_luminous)
        f_g = f_g + uv_optical_ir_photosphere_mjy(lam_opt_ir, t2, r2, dist_pc, av_mag=av_true)

    rows = []
    for b, l, f in zip(bands_opt_ir, lam_opt_ir, f_g):
        rows.append({
            "source": "OptIR",
            "band": b,
            "lambda_um": float(l),
            "flux_mjy": float(f),
            "flux_err_mjy": float(0.03 * f),
            "edge_excess_ratio": 0.0,
            "is_upper_limit": False,
        })

    if galex_ul_ab is not None:
        fuv_ul, nuv_ul = galex_ul_ab
        for b, m_ul in (("GALEX_FUV", fuv_ul), ("GALEX_NUV", nuv_ul)):
            flx_ul, _ = ab_mag_to_mjy(m_ul, 0.10)
            rows.append({
                "source": "GALEX_UL",
                "band": b,
                "lambda_um": UV_BAND_LAMBDA_UM[b],
                "flux_mjy": flx_ul,
                "flux_err_mjy": flx_ul / 3.0,
                "edge_excess_ratio": 0.0,
                "is_upper_limit": True,
            })
    else:
        for b in ("GALEX_FUV", "GALEX_NUV", "SMSS_u"):
            lu = np.array([UV_BAND_LAMBDA_UM[b]])
            fu = float(uv_optical_ir_photosphere_mjy(lu, teff_giant, r_giant, dist_pc, av_mag=av_true)[0])
            if comp_mass_luminous is not None:
                t2, r2 = ms_mass_to_teff_radius_extended(comp_mass_luminous)
                fu += float(uv_optical_ir_photosphere_mjy(lu, t2, r2, dist_pc, av_mag=av_true)[0])
            rows.append({
                "source": "UV",
                "band": b,
                "lambda_um": float(lu[0]),
                "flux_mjy": fu,
                "flux_err_mjy": float(0.08 * fu),
                "edge_excess_ratio": 0.0,
                "is_upper_limit": False,
            })
    return pd.DataFrame(rows)


def test_uv_veto_refutes_hot_ba_companion_around_cool_giant():
    """A 3.5 Msun B/A MS companion orbiting a 4500 K red giant at 800 pc must be REFUTED_HOT_UV_COMPANION."""
    sed = _make_giant_sed(
        teff_giant=4500.0,
        r_giant=10.0,
        dist_pc=800.0,
        av_true=0.3,
        comp_mass_luminous=3.5,
    )
    res = compute_uv_ir_veto(
        sed,
        m2_msun=3.5,
        m1_msun=1.5,
        parallax_mas=1000.0 / 800.0,
        parallax_err_mas=0.03,
        bp_rp=1.45,
        g_mag=10.5,
        ag_gspphot=0.25,
        av_sfd_max=0.6,
    )
    assert res["uv_ir_status"] == "REFUTED_HOT_UV_COMPANION"
    assert res["uv_excess_sigma"] > 5.0
    assert res["delta_bic_uv_ir_nominal"] < -10.0


def test_uv_veto_confirms_dark_bh_around_cool_giant_under_conservative_av():
    """A truly dark 4.5 Msun BH orbiting a 4500 K red giant with deep GALEX ULs must be DARK_UV_IR_CONFIRMED."""
    sed = _make_giant_sed(
        teff_giant=4500.0,
        r_giant=10.0,
        dist_pc=800.0,
        av_true=0.2,
        comp_mass_luminous=None,
        galex_ul_ab=(20.5, 21.2),
    )
    res = compute_uv_ir_veto(
        sed,
        m2_msun=4.5,
        m1_msun=1.5,
        parallax_mas=1000.0 / 800.0,
        parallax_err_mas=0.03,
        bp_rp=1.45,
        g_mag=10.5,
        ag_gspphot=0.17,
        av_sfd_max=0.8,
    )
    assert res["uv_ir_status"] == "DARK_UV_IR_CONFIRMED"
    assert res["delta_bic_uv_ir_nominal"] > 10.0
    assert res["delta_bic_uv_ir_conservative"] > 10.0
    assert res["av_cons_mag"] >= res["av_nom_mag"] + 0.45


def test_uv_veto_honestly_unconstrained_under_heavy_galactic_dust():
    """Heavy dust extinction (A_V ~ 3.5) wipes out UV contrast -> must remain UV_UNCONSTRAINED, never false dark."""
    sed = _make_giant_sed(
        teff_giant=4500.0,
        r_giant=12.0,
        dist_pc=1500.0,
        av_true=3.2,
        comp_mass_luminous=None,
        galex_ul_ab=(19.8, 20.6),
    )
    res = compute_uv_ir_veto(
        sed,
        m2_msun=3.2,
        m1_msun=1.8,
        parallax_mas=1000.0 / 1500.0,
        parallax_err_mas=0.03,
        bp_rp=2.2,
        g_mag=13.0,
        ag_gspphot=2.7,
        av_sfd_max=4.2,
    )
    assert res["uv_ir_status"] == "UV_UNCONSTRAINED"


def test_joint_astro_rv_mcmc_and_super_chandrasekhar_systematics():
    """Joint Astro+RV MCMC converges tightly, propagates +/-7% M1 systematics, and flags Super-Chandrasekhar."""
    rng = np.random.default_rng(2026)
    n_tr = 55
    t_days = np.sort(rng.uniform(-900.0, 900.0, n_tr))
    psi = rng.uniform(0.0, 2.0 * np.pi, n_tr)
    pif = np.cos(2.0 * np.pi * t_days / DAYS_PER_YEAR + 0.3)

    # True 2.2 Msun heavy NS orbiting 0.9 Msun primary at 400 pc (plx = 2.5 mas), P = 620 d, e = 0.35
    m1_true = 0.90
    m2_true = 2.20
    plx_true = 2.50
    P_true = 620.0
    e_true = 0.35
    p_yr = P_true / DAYS_PER_YEAR
    a_tot_au = ((m1_true + m2_true) * p_yr * p_yr) ** (1.0 / 3.0)
    a1_au = a_tot_au * (m2_true / (m1_true + m2_true))
    a0_mas = a1_au * plx_true
    inc_rad = math.radians(62.0)
    omega_rad = math.radians(40.0)
    Omega_rad = math.radians(115.0)
    A, B, F, G = campbell_to_thiele_innes(a0_mas, inc_rad, omega_rad, Omega_rad)

    t_mean = float(np.mean(t_days))
    m_anom = 2.0 * np.pi * (t_days - t_mean) / P_true + 0.4
    e_anom = solve_kepler_e(m_anom, e_true, n_iter=8)
    x_orb = np.cos(e_anom) - e_true
    y_orb = math.sqrt(1.0 - e_true * e_true) * np.sin(e_anom)
    al_true = plx_true * pif + (A * x_orb + F * y_orb) * np.cos(psi) + (B * x_orb + G * y_orb) * np.sin(psi)
    err = np.full(n_tr, 0.06)
    al_obs = al_true + rng.normal(0.0, 0.06, n_tr)

    k1_true = 10879.064 * a1_au * math.sin(inc_rad) / (P_true * math.sqrt(1.0 - e_true * e_true))
    rv_t = np.linspace(-800.0, 800.0, 14)
    rv_v = 12.5 + _rv_curve_kms(rv_t, t_mean, P_true, e_true, 0.4, k1_true, omega_rad) + rng.normal(0.0, 0.6, len(rv_t))
    rv_e = np.full(len(rv_t), 0.6)

    res = run_campbell_mcmc(
        t_days, psi, pif, al_obs, err,
        m1_msun=m1_true,
        parallax_cat=plx_true,
        parallax_err_cat=0.03,
        p_init=P_true * 1.01,
        e_init=e_true,
        m0_init=0.4,
        n_chains=4,
        n_steps=800,
        burn_in=250,
        seed=7,
        rv_k1_obs=k1_true,
        rv_k1_err=0.5,
        rv_period_obs=P_true,
        rv_period_err=4.0,
        rv_epochs={"t_days": rv_t, "rv_kms": rv_v, "rv_err_kms": rv_e},
        m1_sys_frac=0.07,
    )
    assert res["ok"] is True
    assert res["joint_rv_active"] is True
    assert res["rv_epochs_used"] == 14
    assert res["rhat_max"] < 1.05
    assert abs(res["m2_msun"]["median"] - m2_true) < 0.15
    assert res["m2_sys_minus_msun"] > 0.02
    assert res["m2_sys_plus_msun"] > 0.02
    assert res["m2_p05_combined"] > 1.40
    assert res["is_super_chandrasekhar"] is True


def test_ztf_parser_and_known_literature_catalogs():
    csv_txt = (
        "oid,mjd,mag,magerr,catflags,filtercode\n"
        "1,58500.1,15.20,0.02,0,zr\n"
        "1,58505.2,15.22,0.02,0,zr\n"
        "1,58510.3,15.19,0.02,32768,zr\n"
        "1,58515.4,15.21,0.02,0,zr\n"
    )
    parsed = parse_ztf_csv_lightcurve(csv_txt)
    assert parsed["status"] == "ok"
    assert parsed["source"] == "ZTF_zr"
    assert parsed["n_epochs_g"] == 3
    assert check_known_literature_catalogs(2232326539342829056) is not None
    assert check_known_literature_catalogs(999999999999999999) is None

    # Verify build_uv_sed_rows handles both detections and 3-sigma upper limits
    df_uv = build_uv_sed_rows({"fuv_ul_ab": 20.2, "nuv_mag_ab": 20.95, "nuv_err": 0.21})
    assert len(df_uv) == 2
    assert bool(df_uv.loc[df_uv["band"] == "GALEX_FUV", "is_upper_limit"].iloc[0]) is True
    assert bool(df_uv.loc[df_uv["band"] == "GALEX_NUV", "is_upper_limit"].iloc[0]) is False


def test_evaluate_rv_gate_faint_star_photon_noise_and_outlier_guards():
    """Wave 2B Catch #1/#4: Faint stars without proven rv_chisq_pvalue/GoF must NOT be RV_CONFIRMED_WOBBLE."""
    from nihan_mass_lab.critic import evaluate_rv_gate

    mcmc_stub = {
        "ok": True,
        "K1_pred_kms": {"p05": 25.0, "p16": 28.0, "median": 35.0, "p84": 42.0, "p95": 48.0},
        "period_d": {"median": 67.45},
        "ecc": {"median": 0.20},
    }
    # 1. Faint star (Hero 2-like: G=15.23, NaN rv_gof & NaN rv_chisq_pvalue) -> RV_PHOTON_NOISE_UNCONSTRAINED
    r_faint = evaluate_rv_gate(
        mcmc_stub,
        radial_velocity=-20.8,
        radial_velocity_error=4.73,
        rv_nb_transits=49,
        rv_renormalised_gof=np.nan,
        rv_chisq_pvalue=np.nan,
        phot_g_mean_mag=15.23,
    )
    assert r_faint["rv_verdict"] == "RV_PHOTON_NOISE_UNCONSTRAINED"
    assert r_faint["rv_pass"] is True

    # 2. Low-S/N CCF outlier-corrupted star (Hero 1-like: 20/34 robust transits, std_rob=68.1 km/s)
    r_out = evaluate_rv_gate(
        mcmc_stub,
        radial_velocity=10.7,
        radial_velocity_error=3.25,
        rv_nb_transits=34,
        rv_renormalised_gof=np.nan,
        rv_chisq_pvalue=0.0,
        phot_g_mean_mag=14.57,
        rv_nb_stat_transits=34,
        rv_nb_stat_transits_robust=20,
        rv_std_dev_robust=68.1,
    )
    assert r_out["rv_verdict"] == "RV_LOW_SNR_OUTLIER_CORRUPTED"
    assert r_out["rv_pass"] is True

    # 3. Clean statistically significant RVS wobble (G=13.3, 36/37 robust transits, pval=0.0)
    r_conf = evaluate_rv_gate(
        mcmc_stub,
        radial_velocity=112.6,
        radial_velocity_error=2.53,
        rv_nb_transits=37,
        rv_renormalised_gof=np.nan,
        rv_chisq_pvalue=0.0,
        phot_g_mean_mag=13.31,
        rv_nb_stat_transits=37,
        rv_nb_stat_transits_robust=36,
        rv_std_dev_robust=35.1,
    )
    assert r_conf["rv_verdict"] == "RV_CONFIRMED_WOBBLE"
    assert r_conf["rv_pass"] is True

    # 4. Bulletproof bright flat RVS kill (3432836796984616320-like: K1_pred=119.3, obs=2.5, pval=0.72, GoF=-0.86)
    mcmc_flat = {
        "ok": True,
        "K1_pred_kms": {"p05": 100.0, "p16": 110.0, "median": 119.3, "p84": 130.0, "p95": 140.0},
        "period_d": {"median": 12.61},
        "ecc": {"median": 0.51},
    }
    r_kill = evaluate_rv_gate(
        mcmc_flat,
        radial_velocity=16.8,
        radial_velocity_error=0.674,
        rv_nb_transits=22,
        rv_renormalised_gof=-0.863,
        rv_chisq_pvalue=0.722,
        phot_g_mean_mag=12.36,
    )
    assert r_kill["rv_verdict"] == "REFUTED_RV_INCONSISTENT"
    assert r_kill["rv_pass"] is False


def test_uv_veto_flags_excess_when_fixed_m2_bstar_overshoots():
    """Wave 2B Catch #5: Cool giant with >=5-sigma GALEX UV excess must be UV_EXCESS_FLAGGED even if M2 B-star overshoots."""
    # Build a 4500 K giant at 800 pc with a moderate 1.6 Msun A/F UV emitter, while testing against M2=6.0 Msun
    sed = _make_giant_sed(
        teff_giant=4500.0,
        r_giant=12.0,
        dist_pc=800.0,
        av_true=0.35,
        comp_mass_luminous=1.6,
    )
    res = compute_uv_ir_veto(
        sed,
        m2_msun=6.0,
        m1_msun=1.5,
        parallax_mas=1000.0 / 800.0,
        parallax_err_mas=0.03,
        bp_rp=1.45,
        g_mag=10.0,
        ag_gspphot=0.30,
        av_sfd_max=1.5,
    )
    assert res["uv_excess_sigma"] >= 5.0
    assert res["uv_ir_status"] in ("UV_EXCESS_FLAGGED", "REFUTED_HOT_UV_COMPANION")
    # Specifically force an overshoot scenario (delta_bic_uv_ir_nominal >= -10) -> must be UV_EXCESS_FLAGGED!
    assert res["delta_bic_uv_ir_nominal"] >= -10.0
    assert res["uv_ir_status"] == "UV_EXCESS_FLAGGED"


def test_run_full_critic_audit_inherits_faint_star_rvs_guards():
    """Wave 2C Catch #3: run_full_critic_audit must forward all_source_rvs quality columns into evaluate_rv_gate."""
    from nihan_mass_lab.critic import run_full_critic_audit

    rng = np.random.default_rng(4242)
    n_tr = 45
    t_days = np.sort(rng.uniform(-800.0, 800.0, n_tr))
    psi = rng.uniform(0.0, 2.0 * np.pi, n_tr)
    pif = np.cos(2.0 * np.pi * t_days / DAYS_PER_YEAR)
    m1_true, m2_true, plx_true, P_true, e_true = 0.90, 2.0, 1.2, 180.0, 0.25
    a_tot = ((m1_true + m2_true) * (P_true / DAYS_PER_YEAR) ** 2) ** (1.0 / 3.0)
    a0_mas = a_tot * (m2_true / (m1_true + m2_true)) * plx_true
    A, B, F, G = campbell_to_thiele_innes(a0_mas, math.radians(55.0), math.radians(30.0), math.radians(100.0))
    e_anom = solve_kepler_e(2.0 * np.pi * (t_days - np.mean(t_days)) / P_true, e_true, n_iter=8)
    x_orb = np.cos(e_anom) - e_true
    y_orb = math.sqrt(1.0 - e_true * e_true) * np.sin(e_anom)
    al = plx_true * pif + (A * x_orb + F * y_orb) * np.cos(psi) + (B * x_orb + G * y_orb) * np.sin(psi) + rng.normal(0.0, 0.05, n_tr)
    err = np.full(n_tr, 0.05)

    # Faint star (G=14.6) with 41% clipped CCF outliers must be flagged RV_LOW_SNR_OUTLIER_CORRUPTED
    row = pd.Series({
        "bench_id": "test_wave2c_rvs_wiring",
        "source_id": 999999999999999999,
        "ra": 166.8,
        "dec": -36.1,
        "phot_g_mean_mag": 14.57,
        "parallax": plx_true,
        "parallax_error": 0.04,
        "bp_rp": 0.95,
        "m1_msun": m1_true,
        "radial_velocity": 12.0,
        "radial_velocity_error": 15.0,
        "rv_nb_transits": 34,
        "rv_renormalised_gof": np.nan,
        "rv_chisq_pvalue": 0.0,
        "rv_nb_stat_transits": 34,
        "rv_nb_stat_transits_robust": 20,
        "rv_std_dev_robust": 68.1,
    })
    res = run_full_critic_audit(
        row, t_days, psi, pif, al, err,
        sed_sub=pd.DataFrame(),
        p_pred=P_true,
        e_pred=e_true,
        m2_pred=m2_true,
        dchi2_vs_scan=400.0,
        fetch_live_controls=False,
    )
    assert res["rv_audit"]["rv_verdict"] == "RV_LOW_SNR_OUTLIER_CORRUPTED"


