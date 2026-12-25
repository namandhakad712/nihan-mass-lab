"""Phase 3 Adversarial Skeptic Critic: Campbell MCMC, LOTO jackknife, neighbor controls, blend & archive audits."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from nihan_mass_lab.archive_client import (
    crossmatch_all_archives,
    query_arxiv_literature,
    query_skydex_findings,
)
from nihan_mass_lab.gaia_client import fetch_epoch_astrometry, tap_query
from nihan_mass_lab.ir_veto import compute_delta_bic_ir
from nihan_mass_lab.orbit_solver import (
    DAYS_PER_YEAR,
    fit_single_star_and_scanangle,
    scan_period_ecc_grid,
    solve_kepler_e,
    solve_m2_from_mass_function,
    thiele_innes_to_campbell,
)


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
) -> Dict[str, Any]:
    """Exact collapsed block-Gibbs MCMC over (log_P, logit_e, M0, log_jit) + conditional 9D linear posterior."""
    rng = np.random.default_rng(seed)
    t_days = np.asarray(t_days, dtype=np.float64)
    psi_rad = np.asarray(psi_rad, dtype=np.float64)
    pif_al = np.asarray(pif_al, dtype=np.float64)
    al_mas = np.asarray(al_mas, dtype=np.float64)
    err_mas = np.asarray(err_mas, dtype=np.float64)

    t_mean = float(np.mean(t_days))
    plx_sig = max(0.03, float(parallax_err_cat))
    plx_prec = 1.0 / (plx_sig * plx_sig)
    e_max = 0.97

    def _log_posterior(log_p: float, logit_e: float, m0: float, log_jit: float) -> Tuple[float, np.ndarray, np.ndarray]:
        if log_p < math.log(20.0) or log_p > math.log(6500.0):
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
        # Weak Gaussian priors on linear params + parallax catalog prior
        H += np.eye(9) * 1e-6
        H[2, 2] += plx_prec
        rhs = Xw.T @ al_mas
        rhs[2] += parallax_cat * plx_prec

        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            return -np.inf, np.zeros(9), np.eye(9)

        y_tmp = np.linalg.solve(L, rhs)
        mu = np.linalg.solve(L.T, y_tmp)
        resid = al_mas - X @ mu
        chi2 = float(np.sum(resid * resid * inv_var) + ((mu[2] - parallax_cat) ** 2) * plx_prec)
        log_det_H = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_det_C = float(np.sum(np.log(var)))
        # Jacobian for logit(e/e_max) = u_e*(1-u_e)
        log_prior = math.log(max(1e-12, u_e * (1.0 - u_e)))
        log_post = -0.5 * (log_det_C + log_det_H + chi2) + log_prior
        return log_post, mu, L

    # Initial point
    e_c = float(np.clip(e_init / e_max, 0.01, 0.99))
    th_start = np.array([
        float(np.clip(math.log(max(25.0, p_init)), math.log(25.0), math.log(6000.0))),
        math.log(e_c / (1.0 - e_c)),
        float(np.mod(m0_init + np.pi, 2.0 * np.pi) - np.pi),
        math.log(0.05),
    ])

    samples_p: List[float] = []
    samples_e: List[float] = []
    samples_a0: List[float] = []
    samples_inc: List[float] = []
    samples_plx: List[float] = []
    samples_fm: List[float] = []
    samples_m2: List[float] = []
    samples_jit: List[float] = []
    acc_total = 0
    prop_total = 0

    step_scales = np.array([0.025, 0.12, 0.12, 0.18])
    for c_idx in range(n_chains):
        th = th_start + rng.normal(0.0, [0.015, 0.08, 0.08, 0.10])
        lp, mu, L = _log_posterior(*th)
        if not np.isfinite(lp):
            th = th_start.copy()
            lp, mu, L = _log_posterior(*th)

        for step in range(n_steps):
            prop = th + rng.normal(0.0, step_scales)
            prop[2] = float(np.mod(prop[2] + np.pi, 2.0 * np.pi) - np.pi)
            lp_p, mu_p, L_p = _log_posterior(*prop)
            prop_total += 1
            if np.isfinite(lp_p) and math.log(max(1e-15, float(rng.random()))) < (lp_p - lp):
                th, lp, mu, L = prop, lp_p, mu_p, L_p
                acc_total += 1

            if step >= burn_in and (step % 2 == 0):
                z = rng.normal(0.0, 1.0, size=9)
                theta_lin = mu + np.linalg.solve(L.T, z)
                P_s = math.exp(th[0])
                e_s = e_max / (1.0 + math.exp(-th[1]))
                jit_s = math.exp(th[3])
                plx_s = float(theta_lin[2])
                if plx_s <= 0.02:
                    continue
                a0_s, inc_s, _, _ = thiele_innes_to_campbell(
                    float(theta_lin[5]), float(theta_lin[6]), float(theta_lin[7]), float(theta_lin[8])
                )
                p_yr = P_s / DAYS_PER_YEAR
                f_m = ((a0_s / plx_s) ** 3) / max(1e-6, p_yr * p_yr)
                m2_s = solve_m2_from_mass_function(f_m, max(0.3, m1_msun))
                samples_p.append(P_s)
                samples_e.append(e_s)
                samples_a0.append(a0_s)
                samples_inc.append(math.degrees(inc_s))
                samples_plx.append(plx_s)
                samples_fm.append(f_m)
                samples_m2.append(m2_s)
                samples_jit.append(jit_s)

    if len(samples_m2) < 20:
        return {"ok": False, "reason": "insufficient_mcmc_samples", "acceptance_rate": acc_total / max(1, prop_total)}

    def _q(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        p16, p50, p84 = np.percentile(a, [16.0, 50.0, 84.0])
        return {"p16": float(p16), "median": float(p50), "p84": float(p84)}

    m2_arr = np.asarray(samples_m2, dtype=np.float64)
    return {
        "ok": True,
        "n_samples": int(len(m2_arr)),
        "acceptance_rate": float(acc_total / max(1, prop_total)),
        "period_d": _q(samples_p),
        "ecc": _q(samples_e),
        "a0_mas": _q(samples_a0),
        "inc_deg": _q(samples_inc),
        "parallax_mas": _q(samples_plx),
        "f_m_msun": _q(samples_fm),
        "m2_msun": _q(samples_m2),
        "sigma_jit_mas": _q(samples_jit),
        "prob_m2_gt_1_2": float(np.mean(m2_arr >= 1.2)),
        "prob_m2_gt_3_0": float(np.mean(m2_arr >= 3.0)),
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

    # If n <= max_folds, drop every single transit; otherwise drop contiguous chunks of size ceil(n/max_folds)
    if n <= max_folds:
        drop_groups = [[i] for i in range(n)]
    else:
        order = np.argsort(t_days)
        chunks = np.array_split(order, max_folds)
        drop_groups = [c.tolist() for c in chunks]

    t_mean = float(np.mean(t_days))
    sigma_jit = 0.05
    w_all = 1.0 / np.sqrt(err_mas * err_mas + sigma_jit * sigma_jit)
    p_local = np.geomspace(max(25.0, 0.72 * p_ref), min(5000.0, 1.38 * p_ref), 17)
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

        # Local nonlinear polish
        e_c = float(np.clip(best_e / 0.96, 1e-3, 1.0 - 1e-3))
        th0 = np.array([math.log(best_P), math.log(e_c / (1.0 - e_c)), best_m0])

        def _res(th):
            P_t = float(np.exp(np.clip(th[0], math.log(20.0), math.log(6000.0))))
            e_t = float(0.96 / (1.0 + math.exp(-np.clip(th[1], -5.0, 4.0))))
            X = _design_matrix_9p(td, t_mean, ps, pf, P_t, e_t, float(th[2]))
            Xw = X * w[:, None]
            b_t, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            return yw - Xw @ b_t

        try:
            res = least_squares(_res, th0, max_nfev=15, xtol=1e-3, ftol=1e-3)
            P_h = float(np.exp(np.clip(res.x[0], math.log(20.0), math.log(6000.0))))
            e_h = float(0.96 / (1.0 + math.exp(-np.clip(res.x[1], -5.0, 4.0))))
            X_h = _design_matrix_9p(td, t_mean, ps, pf, P_h, e_h, float(res.x[2]))
            Xw_h = X_h * w[:, None]
            b_h, *_ = np.linalg.lstsq(Xw_h, yw, rcond=None)
            c2_h = float(np.sum((yw - Xw_h @ b_h) ** 2))
            if c2_h < best_c2:
                best_c2, best_P, best_b = c2_h, P_h, b_h
        except Exception:
            pass

        plx_h = float(best_b[2]) if (np.isfinite(best_b[2]) and 0.25 * parallax_cat < best_b[2] < 2.5 * parallax_cat) else max(0.05, parallax_cat)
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
) -> Dict[str, Any]:
    """Fetch up to 15 nearby Gaia DR4 single-star controls and measure scan/periodogram false signals."""
    adql = (
        f"SELECT TOP 25 source_id, ra, dec, phot_g_mean_mag, parallax, ruwe "
        f"FROM gaiadr4.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 2.0)) "
        f"AND source_id != {int(source_id)} "
        f"AND phot_g_mean_mag BETWEEN {phot_g_mean_mag - 0.8:.3f} AND {phot_g_mean_mag + 0.8:.3f} "
        f"AND ruwe < 1.25 AND has_epoch_astrometry = 'true' "
        f"AND parallax > 0.2"
    )
    try:
        ctrl_df = tap_query(adql, timeout=45, max_retries=3)
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc), "n_controls_fetched": 0, "controls_pass": None}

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
                period_grid=np.geomspace(max(30.0, 0.7 * p_cand), min(4500.0, 1.4 * p_cand), 9),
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
    # Pass if candidate's orbit-over-scan significance clearly exceeds every control (> 2x max control & > 20)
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


def run_gaia_blend_cone(source_id: int, ra_deg: float, dec_deg: float, target_g: float, radius_arcsec: float = 15.0) -> Dict[str, Any]:
    """Check Gaia DR4 within 15 arcsec for optical blends that contaminate SPHEREx ~6.2\" PSF."""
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
) -> Dict[str, Any]:
    """Run complete Phase 3 Adversarial Skeptic Critic battery on a surviving candidate."""
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])
    gmag = float(row["phot_g_mean_mag"])
    plx = float(row["parallax"])
    bp_rp = float(row["bp_rp"]) if np.isfinite(row["bp_rp"]) else 1.0
    m1 = float(row["m1_msun"]) if np.isfinite(row["m1_msun"]) else 1.0

    # 1. Campbell MCMC posterior
    mcmc = run_campbell_mcmc(
        t_days, psi_rad, pif_al, al_mas, err_mas,
        m1_msun=m1, parallax_cat=plx, p_init=p_pred, e_init=max(0.05, min(0.94, e_pred)),
    )

    # 2. SPHEREx DR1 + 2MASS + AllWISE twin-inner-binary Delta BIC_IR
    m2_eval = mcmc["m2_msun"]["median"] if mcmc.get("ok") else m2_pred
    if not sed_sub.empty:
        ir_audit = compute_delta_bic_ir(
            sed_sub["lambda_um"].to_numpy(dtype=np.float64),
            sed_sub["flux_mjy"].to_numpy(dtype=np.float64),
            sed_sub["flux_err_mjy"].to_numpy(dtype=np.float64),
            m2_msun=m2_eval,
            parallax_mas=plx,
            bp_rp=bp_rp,
        )
        max_edge = float(sed_sub["edge_excess_ratio"].max()) if "edge_excess_ratio" in sed_sub.columns else 0.0
    else:
        ir_audit = {"delta_bic_ir": 0.0, "bic_h0": 0.0, "bic_h1_single": 0.0, "bic_h1_twin": 0.0}
        max_edge = 0.0
    ir_pass = bool(ir_audit.get("delta_bic_ir", 0.0) > 10.0)

    # 3. LOTO Jackknife
    loto = run_loto_jackknife(
        t_days, psi_rad, pif_al, al_mas, err_mas,
        m1_msun=m1, parallax_cat=plx, p_ref=p_pred, e_ref=max(0.05, min(0.94, e_pred)), m2_ref=m2_eval,
    )

    # 4-6. Live Gaia neighbor controls, 15" blend cone, and multi-archive cross-match
    if fetch_live_controls:
        controls = run_neighbor_control_audit(sid, ra, dec, gmag, p_pred, dchi2_vs_scan, n_controls=15)
        blend_cone = run_gaia_blend_cone(sid, ra, dec, gmag, radius_arcsec=15.0)
        archives = crossmatch_all_archives(sid, ra, dec, radius_arcsec=10.0)
        skydex_check = query_skydex_findings(keywords=[str(sid), str(row.get("name", ""))])
        coord_arxiv = query_arxiv_literature(f'all:"{ra:.2f}" AND all:"{dec:.2f}"', max_results=3)
    else:
        controls = {"status": "skipped", "controls_pass": None}
        blend_cone = {"status": "skipped", "bright_blend_6arcsec": None}
        archives = {"status": "skipped"}
        skydex_check = {"status": "skipped"}
        coord_arxiv = {"status": "skipped"}

    mcmc_pass = bool(
        mcmc.get("ok")
        and (mcmc["prob_m2_gt_1_2"] >= 0.90)
        and (mcmc["m2_msun"]["p16"] >= 1.2)
    )
    blend_ok = not bool(blend_cone.get("bright_blend_6arcsec") is True) and (max_edge < 0.35)
    ctrl_ok = controls.get("controls_pass") is not False

    overall_pass = bool(mcmc_pass and ir_pass and loto.get("loto_pass") and blend_ok and ctrl_ok)

    return {
        "bench_id": str(row["bench_id"]),
        "source_id": sid,
        "channel": str(row.get("channel", "")),
        "mcmc": mcmc,
        "ir_audit": {**ir_audit, "max_edge_excess_ratio": max_edge, "ir_pass": ir_pass},
        "loto": loto,
        "neighbor_controls": controls,
        "gaia_blend_cone": blend_cone,
        "archives": archives,
        "skydex": skydex_check,
        "arxiv_coords": coord_arxiv,
        "gates": {
            "mcmc_pass": mcmc_pass,
            "ir_pass_delta_bic_gt_10": ir_pass,
            "loto_pass": bool(loto.get("loto_pass")),
            "blend_ok": blend_ok,
            "controls_ok": ctrl_ok,
            "overall_survivor": overall_pass,
        },
    }
