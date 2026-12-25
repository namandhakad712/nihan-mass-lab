"""Unit tests for Phase 3 Adversarial Skeptic Critic."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nihan_mass_lab.critic import run_campbell_mcmc, run_full_critic_audit, run_loto_jackknife
from nihan_mass_lab.ir_veto import LAMBDA_UM, mag_to_mjy, planck_mjy
from nihan_mass_lab.orbit_solver import campbell_to_thiele_innes, solve_kepler_e, solve_m2_from_mass_function


def _simulate_dark_bh_star(
    period_d: float = 950.0,
    ecc: float = 0.55,
    m1_msun: float = 1.0,
    m2_msun: float = 6.0,
    plx_mas: float = 2.2,
    n_transits: int = 36,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    t_days = np.sort(rng.uniform(-900.0, 900.0, size=n_transits))
    psi_rad = rng.uniform(0.0, 2.0 * np.pi, size=n_transits)
    pif_al = np.sin(2.0 * np.pi * t_days / 365.25 + psi_rad) * 0.85
    err_mas = np.full(n_transits, 0.12)

    p_yr = period_d / 365.25
    f_m = (m2_msun**3) / ((m1_msun + m2_msun) ** 2)
    a0_mas = plx_mas * ((f_m * (p_yr**2)) ** (1.0 / 3.0))
    A, B, F, G = campbell_to_thiele_innes(a0_mas, 1.05, 0.7, 1.2)

    m_anom = 2.0 * np.pi * (t_days - 80.0) / period_d
    ea = solve_kepler_e(m_anom, ecc)
    x = np.cos(ea) - ecc
    y = np.sqrt(1.0 - ecc * ecc) * np.sin(ea)

    t_yr = t_days / 365.25
    s_psi, c_psi = np.sin(psi_rad), np.cos(psi_rad)
    al_true = (
        1.2 * s_psi
        - 0.7 * c_psi
        + plx_mas * pif_al
        + 3.5 * t_yr * s_psi
        - 2.1 * t_yr * c_psi
        + (A * x + F * y) * c_psi
        + (B * x + G * y) * s_psi
    )
    al_mas = al_true + rng.normal(0.0, err_mas)

    # Single-star SED (solar primary at 1000/plx pc, dark companion)
    dist_pc = 1000.0 / plx_mas
    lams = np.array([0.62, 0.78, 1.24, 1.66, 2.16, 3.35, 4.60])
    fluxes = planck_mjy(lams, 5772.0, 1.0, dist_pc, av_mag=0.1)
    sed_df = pd.DataFrame(
        {
            "lambda_um": lams,
            "flux_mjy": fluxes,
            "flux_err_mjy": 0.03 * fluxes,
            "edge_excess_ratio": np.zeros_like(lams),
        }
    )
    return t_days, psi_rad, pif_al, al_mas, err_mas, sed_df


def test_campbell_mcmc_recovers_bh_mass_and_period():
    t_d, psi, pif, al, err, _ = _simulate_dark_bh_star()
    res = run_campbell_mcmc(
        t_d, psi, pif, al, err,
        m1_msun=1.0, parallax_cat=2.2, p_init=930.0, e_init=0.52,
        n_chains=2, n_steps=600, burn_in=200, seed=7,
    )
    assert res["ok"] is True
    assert abs(res["period_d"]["median"] - 950.0) / 950.0 < 0.08
    assert abs(res["m2_msun"]["median"] - 6.0) / 6.0 < 0.25
    assert res["prob_m2_gt_3_0"] > 0.90


def test_loto_jackknife_passes_real_orbit_and_flags_single_glitch():
    t_d, psi, pif, al, err, _ = _simulate_dark_bh_star()
    ok_res = run_loto_jackknife(
        t_d, psi, pif, al, err,
        m1_msun=1.0, parallax_cat=2.2, p_ref=950.0, e_ref=0.55, m2_ref=6.0, max_folds=12,
    )
    assert ok_res["ok"] is True
    assert ok_res["loto_pass"] is True
    assert ok_res["loto_max_dp_frac"] < 0.10

    # Now construct a pure single-transit glitch on a zero-signal single star
    rng = np.random.default_rng(99)
    al_null = 2.2 * pif + rng.normal(0.0, 0.08, size=len(t_d))
    al_null[10] += 18.0  # single huge glitch
    glitch_res = run_loto_jackknife(
        t_d, psi, pif, al_null, err,
        m1_msun=1.0, parallax_cat=2.2, p_ref=950.0, e_ref=0.80, m2_ref=5.0, max_folds=len(t_d),
    )
    assert glitch_res["loto_pass"] is False


def test_full_critic_audit_offline_survivor():
    t_d, psi, pif, al, err, sed_df = _simulate_dark_bh_star()
    row = pd.Series(
        {
            "bench_id": "SYNTH_TEST_BH",
            "source_id": 1234567890,
            "channel": "channel_0",
            "ra": 180.0,
            "dec": 20.0,
            "phot_g_mean_mag": 12.5,
            "parallax": 2.2,
            "bp_rp": 0.85,
            "m1_msun": 1.0,
        }
    )
    audit = run_full_critic_audit(
        row, t_d, psi, pif, al, err, sed_df,
        p_pred=950.0, e_pred=0.55, m2_pred=6.0, dchi2_vs_scan=400.0,
        fetch_live_controls=False,
    )
    assert audit["gates"]["mcmc_pass"] is True
    assert audit["gates"]["ir_pass_delta_bic_gt_10"] is True
    assert audit["gates"]["loto_pass"] is True
    assert audit["gates"]["overall_survivor"] is True
