"""Unit tests for nihan_mass_lab Keplerian solver, IR veto, scoring, and locked harness."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from harness.evaluate import verify_harness_lock
from harness.injection_suite import inject_dark_companion_orbit
from nihan_mass_lab.ir_veto import LAMBDA_UM, compute_delta_bic_ir, ms_mass_to_teff_radius, planck_mjy
from nihan_mass_lab.orbit_solver import (
    campbell_to_thiele_innes,
    fit_single_star_and_scanangle,
    scan_period_ecc_grid,
    thiele_innes_to_campbell,
)
from nihan_mass_lab.scoring import compute_benchmark_score

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_thiele_innes_campbell_roundtrip():
    a0, inc, om, Om = 3.2, 1.05, 0.8, 2.1
    A, B, F, G = campbell_to_thiele_innes(a0, inc, om, Om)
    a0_r, inc_r, om_r, Om_r = thiele_innes_to_campbell(A, B, F, G)
    assert abs(a0_r - a0) < 1e-6
    assert abs(inc_r - inc) < 1e-6
    A2, B2, F2, G2 = campbell_to_thiele_innes(a0_r, inc_r, om_r, Om_r)
    assert np.allclose([A, B, F, G], [A2, B2, F2, G2], atol=1e-6)


def test_injection_recovery_on_synthetic_cadence():
    rng = np.random.default_rng(7)
    n_tr = 70
    tr_t = np.sort(rng.uniform(-900.0, 900.0, size=n_tr))
    tr_psi = rng.uniform(0.0, 2.0 * np.pi, size=n_tr)
    tr_pif = np.sin(2.0 * np.pi * tr_t / 365.25 + 0.4)
    parallax = 2.0
    # 5-param single-star motion + tiny noise
    al = 1.2 * np.sin(tr_psi) - 0.5 * np.cos(tr_psi) + parallax * tr_pif + rng.normal(0.0, 0.04, n_tr)
    err = np.full(n_tr, 0.04)

    ep = {
        "t_days": tr_t,
        "scan_angle_rad": tr_psi,
        "parallax_factor_al": tr_pif,
        "centroid_al_mas": al,
        "centroid_err_al_mas": err,
        "transit_t_days": tr_t,
        "transit_scan_rad": tr_psi,
        "transit_pif_al": tr_pif,
        "transit_al_mas": al,
        "transit_err_mas": err,
    }
    inj = inject_dark_companion_orbit(
        ep,
        parallax_mas=parallax,
        m1_msun=1.0,
        period_d=1450.0,
        ecc=0.68,
        m2_msun=6.5,
        inc_rad=1.0,
        omega_rad=0.7,
        Omega_rad=1.4,
        tp_days=120.0,
    )
    fit = scan_period_ecc_grid(
        inj["t_days"],
        inj["scan_angle_rad"],
        inj["parallax_factor_al"],
        inj["centroid_al_mas"],
        inj["centroid_err_al_mas"],
        m1_msun=1.0,
    )
    assert fit["ok"] is True
    assert abs(fit["period_d"] - 1450.0) / 1450.0 < 0.10
    assert abs(fit["m2_msun"] - 6.5) / 6.5 < 0.20
    assert fit["delta_chi2_vs_scan"] > 500.0


def test_scan_angle_harmonic_null_flags_systematic():
    rng = np.random.default_rng(11)
    n = 120
    t = np.linspace(-800.0, 800.0, n)
    psi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    pif = np.cos(2.0 * np.pi * t / 365.25)
    # Pure scan-angle harmonic artifact (cos 2psi + sin 3psi)
    al = 1.5 * pif + 1.2 * np.cos(2.0 * psi) - 0.9 * np.sin(3.0 * psi) + rng.normal(0.0, 0.05, n)
    err = np.full(n, 0.05)
    null = fit_single_star_and_scanangle(t, psi, pif, al, err)
    assert null["delta_chi2_scan"] > 5000.0
    assert null["chi2_scan"] < 300.0


def test_ir_veto_separates_dark_vs_luminous_companion():
    lam = np.array([0.62, 0.78, 1.24, 1.66, 2.16, 2.6, 3.35, 4.1, 4.6])
    dist_pc = 500.0
    f1 = planck_mjy(lam, 5700.0, 1.0, dist_pc, av_mag=0.2)
    err = 0.03 * f1
    res_dark = compute_delta_bic_ir(lam, f1, err, m2_msun=1.8, parallax_mas=2.0, bp_rp=0.8)
    assert res_dark["delta_bic_ir"] > 0.0

    # Inject luminous 1.6 Msun MS companion (~F0 star -> huge excess over 5700 K primary)
    t2, r2 = ms_mass_to_teff_radius(1.6)
    f2 = planck_mjy(lam, t2, r2, dist_pc, av_mag=0.2)
    res_lum = compute_delta_bic_ir(lam, f1 + f2, 0.03 * (f1 + f2), m2_msun=1.6, parallax_mas=2.0, bp_rp=0.8)
    assert res_lum["delta_bic_ir"] < res_dark["delta_bic_ir"]


def test_harness_lock_and_zero_leakage():
    assert verify_harness_lock() is True
    cat = pd.read_parquet(REPO_ROOT / "harness" / "benchmark_catalog.parquet")
    assert set(cat["split"].unique()) == {"opt", "holdout"}
    opt_sids = set(cat[cat["split"] == "opt"]["source_id"].astype(int))
    hold_sids = set(cat[cat["split"] == "holdout"]["source_id"].astype(int))
    assert len(opt_sids & hold_sids) == 0

    cl2_df = pd.read_parquet("/home/sandbox/workspace/.scratch/ab87fdc7-c7cd-4652-bf5c-e67bca83d1ec/bh_two_body_orbit_dr4.parquet")
    cl2_sids = set(cl2_df[cl2_df["confidence_level"] == 2]["source_id"].astype(int))
    assert len(cl2_sids & set(cat["source_id"].astype(int))) == 0


def test_scoring_metric_contract():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2])
    pt = np.array([1000.0, 2000.0, np.nan, np.nan])
    pp = np.array([1020.0, 1950.0, 500.0, 500.0])
    mt = np.array([5.0, 8.0, np.nan, np.nan])
    mp = np.array([5.1, 7.8, 1.0, 1.0])
    sub = np.array(["cl1_bh", "synthetic_injection", "real_impostor", "real_impostor"])
    res = compute_benchmark_score(y, s, pt, pp, mt, mp, subclasses=sub)
    assert abs(res["S"] - 1.0) < 1e-9
    assert res["fpr_impostor"] == 0.0
