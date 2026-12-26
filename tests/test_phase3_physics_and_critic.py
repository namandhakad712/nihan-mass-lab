"""Unit tests for Phase 3 physics_solver, 7-gate critic, archive_client, and gaia_client."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nihan_mass_lab.archive_client import evaluate_novelty_gate
from nihan_mass_lab.critic import (
    evaluate_epoch_photometry_gate,
    evaluate_rv_gate,
    run_bootstrap_200_and_splithalf,
)
from nihan_mass_lab.gaia_client import parse_epoch_photometry_votable
from nihan_mass_lab.physics_solver import PhysicsCleanSolver, compute_ir_veto_physics


def _make_synthetic_binary_transits(
    period_d: float = 350.0,
    ecc: float = 0.35,
    a0_mas: float = 5.5,
    plx_mas: float = 5.0,
    n_transits: int = 85,
    sigma_mas: float = 0.08,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    t_days = np.sort(rng.uniform(-1100.0, 1100.0, size=n_transits))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=n_transits)
    s_psi = np.sin(psi)
    c_psi = np.cos(psi)
    pif = np.sin(2.0 * np.pi * t_days / 365.25)

    M = 2.0 * np.pi * t_days / period_d
    E = M.copy()
    for _ in range(8):
        E = E - (E - ecc * np.sin(E) - M) / (1.0 - ecc * np.cos(E))
    X = np.cos(E) - ecc
    Y = np.sqrt(1.0 - ecc * ecc) * np.sin(E)
    A, B, F, G = a0_mas * 0.8, a0_mas * 0.4, -a0_mas * 0.3, a0_mas * 0.75
    dra = A * X + F * Y
    ddec = B * X + G * Y

    sig = np.full(n_transits, sigma_mas, dtype=np.float64)
    y_true = plx_mas * pif + dra * s_psi + ddec * c_psi
    y = y_true + rng.normal(0.0, sigma_mas, size=n_transits)
    return t_days, psi, pif, y, sig


def _make_single_star_sed_df(teff: float = 4800.0, scale: float = 25.0) -> pd.DataFrame:
    lam = np.array([0.511, 0.622, 0.777, 0.95, 1.235, 1.50, 1.662, 2.159, 2.80, 3.353, 4.10, 4.603, 4.85])
    x = 14387.77 / (lam * teff)
    f_raw = (lam ** -3.0) / np.expm1(np.clip(x, 1e-4, 80.0))
    f_mjy = scale * f_raw / np.max(f_raw)
    f_err = 0.02 * f_mjy
    return pd.DataFrame({"lambda_um": lam, "flux_mjy": f_mjy, "flux_err_mjy": f_err})


def test_physics_solver_recovers_dark_binary_and_rejects_noise():
    t, psi, pif, y, sig = _make_synthetic_binary_transits(period_d=350.0, ecc=0.35, a0_mas=5.5, plx_mas=5.0)
    sed_df = _make_single_star_sed_df(teff=4800.0, scale=25.0)
    solver = PhysicsCleanSolver()

    res = solver.solve_star_detailed(
        t_days=t,
        psi_rad=psi,
        pif_al=pif,
        al_mas=y,
        err_mas=sig,
        m1_msun=0.75,
        sig35=0.1,
        sed_sub=sed_df,
        parallax_cat=5.0,
        parallax_err_cat=0.02,
        bp_rp=1.15,
        g_mag=13.0,
    )
    assert res["score"] >= 0.5
    assert abs(res["period_pred"] - 350.0) / 350.0 < 0.05
    assert res["m2_pred"] > 1.2
    assert res["sed_status"] == "DARK_CONFIRMED"

    rng = np.random.default_rng(7)
    y_null = 5.0 * pif + rng.normal(0.0, 0.08, size=len(t))
    res_null = solver.solve_star_detailed(
        t_days=t,
        psi_rad=psi,
        pif_al=pif,
        al_mas=y_null,
        err_mas=sig,
        m1_msun=0.75,
        sig35=0.1,
        sed_sub=sed_df,
        parallax_cat=5.0,
        parallax_err_cat=0.02,
        bp_rp=1.15,
        g_mag=13.0,
    )
    assert res_null["score"] < 0.25


def test_critic_rv_gate_gold_and_refutation():
    mcmc_ok = {
        "ok": True,
        "K1_pred_kms": {"median": 20.5, "p05": 18.5, "p16": 19.3, "p84": 21.7},
        "period_d": {"median": 345.0},
        "ecc": {"median": 0.40},
    }
    gold = evaluate_rv_gate(
        mcmc_ok,
        radial_velocity=-12.0,
        radial_velocity_error=2.0,
        rv_nb_transits=30,
        rv_renormalised_gof=15.0,
        rv_assumed_sb2=False,
        rv_orbit_entry={"semi_amplitude_primary": 21.5, "semi_amplitude_primary_error": 1.0, "period": 345.1},
    )
    assert gold["rv_verdict"] == "GOLD_JOINT_ASTRO_RV_CONFIRMED"
    assert gold["rv_pass"] is True

    sb2 = evaluate_rv_gate(
        mcmc_ok,
        radial_velocity=-12.0,
        radial_velocity_error=2.0,
        rv_nb_transits=30,
        rv_renormalised_gof=2.0,
        rv_assumed_sb2=True,
        rv_orbit_entry=None,
    )
    assert sb2["rv_verdict"] == "REFUTED_SB2_LUMINOUS"
    assert sb2["rv_pass"] is False


def test_critic_epoch_photometry_clean_vs_eclipse():
    rng = np.random.default_rng(123)
    t = np.sort(rng.uniform(0.0, 1200.0, size=100))
    g_clean = 13.0 + rng.normal(0.0, 0.002, size=100)
    g_err = np.full(100, 0.003, dtype=np.float64)

    res_clean = evaluate_epoch_photometry_gate(
        {"status": "ok", "n_epochs_g": 100, "g_time_d": t, "g_mag": g_clean, "g_mag_err": g_err},
        p_orb=300.0,
    )
    assert res_clean["phot_verdict"] == "PHOT_CLEAN"
    assert res_clean["phot_pass"] is True

    # Inject deep periodic eclipses at P_inner = 4.2 d
    g_ecl = g_clean.copy()
    phase = (t % 4.2) / 4.2
    g_ecl[phase < 0.08] += 0.25
    res_ecl = evaluate_epoch_photometry_gate(
        {"status": "ok", "n_epochs_g": 100, "g_time_d": t, "g_mag": g_ecl, "g_mag_err": g_err},
        p_orb=300.0,
    )
    assert res_ecl["phot_verdict"] == "REFUTED_ECLIPSING_TRIPLE"
    assert res_ecl["phot_pass"] is False


def test_critic_bootstrap_and_ir_veto():
    t, psi, pif, y, sig = _make_synthetic_binary_transits(period_d=350.0, ecc=0.35, a0_mas=5.5, plx_mas=5.0)
    boot = run_bootstrap_200_and_splithalf(
        t_days=t,
        psi_rad=psi,
        pif_al=pif,
        al_mas=y,
        err_mas=sig,
        m1_msun=0.75,
        parallax_cat=5.0,
        parallax_err_cat=0.02,
        p_ref=350.0,
        e_ref=0.35,
        tp_ref=0.0,
        sigma_jit=0.02,
        n_boot=40,
    )
    assert boot["ok"] is True
    assert boot["boot_pass"] is True
    assert boot["splithalf_pass"] is True

    sed_df = _make_single_star_sed_df(teff=4800.0, scale=25.0)
    ir = compute_ir_veto_physics(
        sed_df,
        m2_msun=1.35,
        m1_msun=0.75,
        parallax_mas=5.0,
        parallax_err_mas=0.02,
        bp_rp=1.15,
        g_mag=13.0,
    )
    assert ir["sed_status"] == "DARK_CONFIRMED"
    assert ir["delta_bic_ir"] > 10.0


def test_archive_novelty_gate_ned_galactic_and_vsx_rot():
    archives = {
        "heasarc": {"status": "ok", "hits": []},
        "ned": {
            "status": "ok",
            "ned_hit": True,
            "matches": [{"prefname": "WISEA J122012.85+584116.7", "prefphytype": "*", "z": 0.0}],
        },
        "vsx": {
            "status": "ok",
            "vsx_hit": True,
            "matches": [{"Name": "Gaia DR3 1581117310088807552", "Type": "ROT"}],
        },
        "simbad": {"status": "unavailable"},
        "arxiv_sid": {"status": "ok", "n_hits": 0, "entries": []},
    }
    nv = evaluate_novelty_gate("channel_b_ns", archives, {"status": "ok", "n_matches": 0}, "Orbital")
    assert nv["gate7_clean_of_impostors"] is True
    assert nv["novelty_status"] == "NOVELTY_EXTERNAL_CHECK_PENDING"
    assert any("VSX_ROT" in n for n in nv["archive_notes"])

    archives_agn = dict(archives)
    archives_agn["ned"] = {
        "status": "ok",
        "ned_hit": True,
        "matches": [{"prefname": "QSO J0001+0001", "prefphytype": "QSO", "z": 0.42}],
    }
    nv_agn = evaluate_novelty_gate("channel_b_ns", archives_agn, {"status": "ok", "n_matches": 0}, "Orbital")
    assert nv_agn["gate7_clean_of_impostors"] is False


def test_parse_epoch_photometry_votable_minimal():
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
      <RESOURCE><TABLE>
        <FIELD name="g_obs_time" datatype="double"/>
        <FIELD name="g_mag" datatype="double"/>
        <FIELD name="g_flux" datatype="double"/>
        <FIELD name="g_flux_error" datatype="double"/>
        <DATA><TABLEDATA>
          <TR><TD>1700.1</TD><TD>13.01</TD><TD>10000.0</TD><TD>40.0</TD></TR>
          <TR><TD>1750.2</TD><TD>13.02</TD><TD>9900.0</TD><TD>41.0</TD></TR>
          <TR><TD>1800.3</TD><TD>99.0</TD><TD>100.0</TD><TD>50.0</TD></TR>
        </TABLEDATA></DATA>
      </TABLE></RESOURCE>
    </VOTABLE>"""
    res = parse_epoch_photometry_votable(xml)
    assert res["status"] == "ok"
    assert res["n_epochs_g"] == 2
    assert np.isclose(res["g_mag"][0], 13.01)
