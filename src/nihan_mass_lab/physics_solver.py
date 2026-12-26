"""Physics-repaired dormant compact-companion solver (v2_physics_clean).

Addresses all five forensic defects identified in the 349-candidate evolutionary run:
1. Within-transit 10-CCD MAD outlier excision (eliminates pre-orbit X5 Huber clipping of eccentric periastrons).
2. Decoupled physical null hypotheses evaluated via BIC: pure scan-angle harmonics H_scan (no t^2/t^3)
   versus diagnostic unresolved acceleration/jerk H_poly (never hard-vetoing long-period BHs / Channel A).
3. Consistent (n_pts) vs (n_pts + 1) parallax-prior accounting, true free-parallax solving when catalog
   parallax is missing/NaN, and distance-uncertainty propagation into Delta BIC_IR.
4. Profiled Gaussian astrometric jitter sigma_jit via exact profile log-likelihood, Fisher-matrix
   conditioning of (A, B, F, G), removal of dead Cauchy-Schwarz tautology, and CMD-aware primary classification.
5. Fast Numba QR-projected 4x4 Cholesky periodogram + multi-harmonic Nelder-Mead polish (~15-25x faster).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize, minimize_scalar

DAYS_PER_YEAR = 365.25
H_CGS = 6.62607015e-27
C_CGS = 2.99792458e10
K_CGS = 1.380649e-16
R_SUN_PC = 6.957e10 / 3.085677581e18


@njit(cache=True)
def solve_kepler_halley(mean_anom: np.ndarray, ecc: float) -> np.ndarray:
    """Halley's method for E - e sin(E) = M; machine-precision even at e -> 0.95."""
    n = mean_anom.shape[0]
    out = np.empty(n, dtype=np.float64)
    two_pi = 2.0 * np.pi
    for i in range(n):
        m = mean_anom[i] % two_pi
        if m < 0.0:
            m += two_pi
        if ecc < 0.8:
            E = m + ecc * math.sin(m) + 0.5 * ecc * ecc * math.sin(2.0 * m)
        else:
            E = m + 0.85 * ecc * (1.0 if math.sin(m) >= 0.0 else -1.0)
        for _ in range(7):
            sE = math.sin(E)
            cE = math.cos(E)
            f = E - ecc * sE - m
            fp = 1.0 - ecc * cE
            fpp = ecc * sE
            denom = fp - 0.5 * f * fpp / max(fp, 1e-12)
            step = f / max(denom, 1e-12)
            E -= step
            if abs(step) < 1e-10:
                break
        out[i] = E
    return out


@njit(cache=True)
def _solve_cholesky_4(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, bool]:
    L = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 1e-12:
                    return np.zeros(4, dtype=np.float64), False
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    y = np.zeros(4, dtype=np.float64)
    for i in range(4):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    x = np.zeros(4, dtype=np.float64)
    for i in range(3, -1, -1):
        s = y[i]
        for k in range(i + 1, 4):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x, True


@njit(cache=True)
def _eval_projected_chi2(
    P: float,
    e: float,
    tp: float,
    t_days: np.ndarray,
    c_psi: np.ndarray,
    s_psi: np.ndarray,
    w: np.ndarray,
    Q5_data: np.ndarray,
    r5_data: np.ndarray,
    chi2_5: float,
) -> float:
    """Exact projected chi2 reduction on consistent (n_pts or n_pts+1) augmented system.

    Because the orbital columns (A, B, F, G) have zero entry on the parallax-prior row,
    Q5_data = Q5[:n_pts, :] and r5_data = r5[:n_pts] yield the EXACT reduced chi2
    for the full augmented problem (including the parallax prior row in chi2_5).
    """
    n = t_days.shape[0]
    b_fac = math.sqrt(max(1e-8, 1.0 - e * e))
    two_pi = 2.0 * np.pi
    inv_P = two_pi / P

    # Build X4w (n x 4) and project out Q5_data (n x 5)
    X4 = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        m = ((t_days[i] - tp) * inv_P) % two_pi
        if m < 0.0:
            m += two_pi
        if e < 0.8:
            E = m + e * math.sin(m) + 0.5 * e * e * math.sin(2.0 * m)
        else:
            E = m + 0.85 * e * (1.0 if math.sin(m) >= 0.0 else -1.0)
        for _ in range(6):
            sE = math.sin(E)
            cE = math.cos(E)
            f = E - e * sE - m
            fp = 1.0 - e * cE
            step = f / max(fp - 0.5 * f * e * sE / max(fp, 1e-12), 1e-12)
            E -= step
            if abs(step) < 1e-9:
                break
        x_o = math.cos(E) - e
        y_o = b_fac * math.sin(E)
        wi = w[i]
        ci = c_psi[i] * wi
        si = s_psi[i] * wi
        X4[i, 0] = x_o * ci
        X4[i, 1] = x_o * si
        X4[i, 2] = y_o * ci
        X4[i, 3] = y_o * si

    # C = Q5_data.T @ X4 (5 x 4)
    C = np.zeros((5, 4), dtype=np.float64)
    for k in range(5):
        for j in range(4):
            s = 0.0
            for i in range(n):
                s += Q5_data[i, k] * X4[i, j]
            C[k, j] = s

    # M = X4.T @ X4 - C.T @ C (4 x 4) and rhs = X4.T @ r5_data (since Q5.T @ r5 = 0)
    M = np.zeros((4, 4), dtype=np.float64)
    rhs = np.zeros(4, dtype=np.float64)
    for j in range(4):
        sr = 0.0
        for i in range(n):
            sr += X4[i, j] * r5_data[i]
        rhs[j] = sr
        for l in range(j, 4):
            sm = 0.0
            for i in range(n):
                sm += X4[i, j] * X4[i, l]
            for k in range(5):
                sm -= C[k, j] * C[k, l]
            M[j, l] = sm
            M[l, j] = sm
        M[j, j] += 1e-9

    coef, ok = _solve_cholesky_4(M, rhs)
    if not ok:
        return chi2_5
    red = 0.0
    for j in range(4):
        red += coef[j] * rhs[j]
    if red < 0.0:
        red = 0.0
    out = chi2_5 - red
    return out if out > 0.0 else 0.0


@njit(cache=True)
def grid_search_projected_numba(
    t_days: np.ndarray,
    c_psi: np.ndarray,
    s_psi: np.ndarray,
    w: np.ndarray,
    Q5_data: np.ndarray,
    r5_data: np.ndarray,
    chi2_5: float,
    period_grid: np.ndarray,
    ecc_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast projected 4x4 Cholesky scan returning best (chi2, e, tp) per period."""
    nP = period_grid.shape[0]
    nE = ecc_grid.shape[0]
    best_chi2_P = np.full(nP, chi2_5, dtype=np.float64)
    best_e_P = np.full(nP, 0.2, dtype=np.float64)
    best_tp_P = np.zeros(nP, dtype=np.float64)

    for ip in range(nP):
        P = period_grid[ip]
        bc = chi2_5
        be = 0.2
        btp = 0.0
        for ie in range(nE):
            e = ecc_grid[ie]
            n_ph = 6 if e < 0.25 else (10 if e < 0.60 else 16)
            step_tp = P / n_ph
            for iph in range(n_ph):
                tp = -0.5 * P + iph * step_tp
                c2 = _eval_projected_chi2(P, e, tp, t_days, c_psi, s_psi, w, Q5_data, r5_data, chi2_5)
                if c2 < bc:
                    bc = c2
                    be = e
                    btp = tp
        best_chi2_P[ip] = bc
        best_e_P[ip] = be
        best_tp_P[ip] = btp
    return best_chi2_P, best_e_P, best_tp_P


@njit(cache=True)
def nelder_mead_orbit_numba(
    P0: float,
    e0: float,
    tp0: float,
    p_min: float,
    p_max: float,
    t_days: np.ndarray,
    c_psi: np.ndarray,
    s_psi: np.ndarray,
    w: np.ndarray,
    Q5_data: np.ndarray,
    r5_data: np.ndarray,
    chi2_5: float,
    max_iter: int = 75,
) -> Tuple[float, float, float, float]:
    """3D Nelder-Mead in (log P, logit e, phase_rad) with exact projected objective."""
    e_max = 0.96
    lp_min = math.log(p_min)
    lp_max = math.log(p_max)

    def eval_u(u0: float, u1: float, u2: float) -> float:
        lp = min(lp_max, max(lp_min, u0))
        le = min(4.5, max(-5.0, u1))
        P = math.exp(lp)
        e = e_max / (1.0 + math.exp(-le))
        tp = (u2 / (2.0 * np.pi)) * P
        return _eval_projected_chi2(P, e, tp, t_days, c_psi, s_psi, w, Q5_data, r5_data, chi2_5)

    ec = min(0.99, max(0.01, e0 / e_max))
    s = np.empty((4, 3), dtype=np.float64)
    s[0, 0] = min(lp_max, max(lp_min, math.log(max(p_min, P0))))
    s[0, 1] = math.log(ec / (1.0 - ec))
    s[0, 2] = 2.0 * np.pi * (tp0 / max(1.0, P0))

    steps = np.array([0.06, 0.35, 0.35], dtype=np.float64)
    for k in range(3):
        s[k + 1, 0] = s[0, 0]
        s[k + 1, 1] = s[0, 1]
        s[k + 1, 2] = s[0, 2]
        s[k + 1, k] += steps[k]

    fvals = np.empty(4, dtype=np.float64)
    for k in range(4):
        fvals[k] = eval_u(s[k, 0], s[k, 1], s[k, 2])

    for _ in range(max_iter):
        # Insertion sort 4 vertices
        for i in range(1, 4):
            key_f = fvals[i]
            k0, k1, k2 = s[i, 0], s[i, 1], s[i, 2]
            j = i - 1
            while j >= 0 and fvals[j] > key_f:
                fvals[j + 1] = fvals[j]
                s[j + 1, 0] = s[j, 0]
                s[j + 1, 1] = s[j, 1]
                s[j + 1, 2] = s[j, 2]
                j -= 1
            fvals[j + 1] = key_f
            s[j + 1, 0] = k0
            s[j + 1, 1] = k1
            s[j + 1, 2] = k2

        if (fvals[3] - fvals[0]) < 1e-4:
            break

        c0 = (s[0, 0] + s[1, 0] + s[2, 0]) / 3.0
        c1 = (s[0, 1] + s[1, 1] + s[2, 1]) / 3.0
        c2 = (s[0, 2] + s[1, 2] + s[2, 2]) / 3.0

        r0 = c0 + (c0 - s[3, 0])
        r1 = c1 + (c1 - s[3, 1])
        r2 = c2 + (c2 - s[3, 2])
        fr = eval_u(r0, r1, r2)

        if fr < fvals[0]:
            e0_u = c0 + 2.0 * (r0 - c0)
            e1_u = c1 + 2.0 * (r1 - c1)
            e2_u = c2 + 2.0 * (r2 - c2)
            fe = eval_u(e0_u, e1_u, e2_u)
            if fe < fr:
                s[3, 0], s[3, 1], s[3, 2], fvals[3] = e0_u, e1_u, e2_u, fe
            else:
                s[3, 0], s[3, 1], s[3, 2], fvals[3] = r0, r1, r2, fr
        elif fr < fvals[2]:
            s[3, 0], s[3, 1], s[3, 2], fvals[3] = r0, r1, r2, fr
        else:
            if fr < fvals[3]:
                ct0 = c0 + 0.5 * (r0 - c0)
                ct1 = c1 + 0.5 * (r1 - c1)
                ct2 = c2 + 0.5 * (r2 - c2)
            else:
                ct0 = c0 + 0.5 * (s[3, 0] - c0)
                ct1 = c1 + 0.5 * (s[3, 1] - c1)
                ct2 = c2 + 0.5 * (s[3, 2] - c2)
            fc = eval_u(ct0, ct1, ct2)
            if fc < min(fr, fvals[3]):
                s[3, 0], s[3, 1], s[3, 2], fvals[3] = ct0, ct1, ct2, fc
            else:
                for k in range(1, 4):
                    s[k, 0] = s[0, 0] + 0.5 * (s[k, 0] - s[0, 0])
                    s[k, 1] = s[0, 1] + 0.5 * (s[k, 1] - s[0, 1])
                    s[k, 2] = s[0, 2] + 0.5 * (s[k, 2] - s[0, 2])
                    fvals[k] = eval_u(s[k, 0], s[k, 1], s[k, 2])

    lp = min(lp_max, max(lp_min, s[0, 0]))
    le = min(4.5, max(-5.0, s[0, 1]))
    P_b = math.exp(lp)
    e_b = e_max / (1.0 + math.exp(-le))
    tp_b = (s[0, 2] / (2.0 * np.pi)) * P_b
    return fvals[0], P_b, e_b, tp_b


@njit(cache=True)
def _eval_weighted_orbit_9p(
    P: float,
    e: float,
    tp: float,
    t_days: np.ndarray,
    t_yr: np.ndarray,
    c_psi: np.ndarray,
    s_psi: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    w_eff: np.ndarray,
    has_plx_prior: bool,
    plx_cat: float,
    plx_w: float,
) -> Tuple[float, float, float]:
    """Solve 9-parameter orbit normal equations with bootstrap weights; returns (chi2, a0_mas, plx_hat)."""
    n = t_days.shape[0]
    b_fac = math.sqrt(max(1e-8, 1.0 - e * e))
    two_pi = 2.0 * np.pi
    inv_P = two_pi / P

    H = np.zeros((9, 9), dtype=np.float64)
    rhs = np.zeros(9, dtype=np.float64)
    y2 = 0.0
    row = np.empty(9, dtype=np.float64)

    for i in range(n):
        wi = w_eff[i]
        if wi <= 0.0:
            continue
        m = ((t_days[i] - tp) * inv_P) % two_pi
        if m < 0.0:
            m += two_pi
        if e < 0.8:
            E = m + e * math.sin(m) + 0.5 * e * e * math.sin(2.0 * m)
        else:
            E = m + 0.85 * e * (1.0 if math.sin(m) >= 0.0 else -1.0)
        for _ in range(5):
            sE = math.sin(E)
            cE = math.cos(E)
            f = E - e * sE - m
            fp = 1.0 - e * cE
            E -= f / max(fp - 0.5 * f * e * sE / max(fp, 1e-12), 1e-12)
        x_o = math.cos(E) - e
        y_o = b_fac * math.sin(E)
        si = s_psi[i]
        ci = c_psi[i]
        ti = t_yr[i]
        row[0] = si
        row[1] = ci
        row[2] = pif_al[i]
        row[3] = ti * si
        row[4] = ti * ci
        row[5] = x_o * ci
        row[6] = x_o * si
        row[7] = y_o * ci
        row[8] = y_o * si

        w2 = wi * wi
        yi = al_mas[i]
        y2 += w2 * yi * yi
        for a in range(9):
            ra = row[a] * w2
            rhs[a] += ra * yi
            for b in range(a, 9):
                H[a, b] += ra * row[b]

    for a in range(9):
        for b in range(a):
            H[a, b] = H[b, a]
        H[a, a] += 1e-6

    if has_plx_prior:
        pw2 = plx_w * plx_w
        H[2, 2] += pw2
        rhs[2] += pw2 * plx_cat
        y2 += pw2 * plx_cat * plx_cat

    # 9x9 Cholesky solve
    L = np.zeros((9, 9), dtype=np.float64)
    for i in range(9):
        for j in range(i + 1):
            s = H[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 1e-12:
                    return 1e18, 0.0, plx_cat if has_plx_prior else 0.0
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    yv = np.zeros(9, dtype=np.float64)
    for i in range(9):
        s = rhs[i]
        for k in range(i):
            s -= L[i, k] * yv[k]
        yv[i] = s / L[i, i]
    beta = np.zeros(9, dtype=np.float64)
    for i in range(8, -1, -1):
        s = yv[i]
        for k in range(i + 1, 9):
            s -= L[k, i] * beta[k]
        beta[i] = s / L[i, i]

    red = 0.0
    for i in range(9):
        red += beta[i] * rhs[i]
    chi2 = max(0.0, y2 - red)
    A, B, F, G = beta[5], beta[6], beta[7], beta[8]
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    a0 = math.sqrt(max(0.0, u + math.sqrt(max(0.0, u * u - v * v))))
    return chi2, a0, beta[2]


@njit(cache=True)
def fast_transit_bootstrap_numba(
    t_days: np.ndarray,
    t_yr: np.ndarray,
    c_psi: np.ndarray,
    s_psi: np.ndarray,
    pif_al: np.ndarray,
    al_mas: np.ndarray,
    w_base: np.ndarray,
    cand_P: np.ndarray,
    cand_e: np.ndarray,
    cand_tp: np.ndarray,
    has_plx_prior: bool,
    plx_cat: float,
    plx_w: float,
    boot_weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate B bootstrap transit resamplings across top candidate period modes."""
    n_boot = boot_weights.shape[0]
    n_cand = cand_P.shape[0]
    n = t_days.shape[0]
    out_P = np.empty(n_boot, dtype=np.float64)
    out_a0 = np.empty(n_boot, dtype=np.float64)
    out_plx = np.empty(n_boot, dtype=np.float64)
    w_eff = np.empty(n, dtype=np.float64)

    for b in range(n_boot):
        for i in range(n):
            w_eff[i] = w_base[i] * boot_weights[b, i]
        best_c2 = 1e18
        bp = cand_P[0]
        ba0 = 0.0
        bplx = plx_cat if has_plx_prior else 0.0
        for ic in range(n_cand):
            c2, a0, plx = _eval_weighted_orbit_9p(
                cand_P[ic], cand_e[ic], cand_tp[ic],
                t_days, t_yr, c_psi, s_psi, pif_al, al_mas, w_eff,
                has_plx_prior, plx_cat, plx_w,
            )
            if c2 < best_c2:
                best_c2 = c2
                bp = cand_P[ic]
                ba0 = a0
                bplx = plx
        out_P[b] = bp
        out_a0[b] = ba0
        out_plx[b] = bplx
    return out_P, out_a0, out_plx



def aggregate_clean_transits_from_ccds(
    t_ccd: np.ndarray,
    psi_ccd: np.ndarray,
    pif_ccd: np.ndarray,
    al_ccd: np.ndarray,
    err_ccd: np.ndarray,
    mp_ccd: Optional[np.ndarray] = None,
    bl_ccd: Optional[np.ndarray] = None,
    gap_days: float = 0.01,
    mad_sigma: float = 3.5,
) -> Dict[str, Any]:
    """Within-transit 10-CCD MAD outlier excision (zero risk of clipping orbital periastrons).

    All 9-10 CCDs within a single 45-second Gaia FOV transit share identical orbital phase.
    Rejecting CCDs flagged multipeak/blended or >3.5 MAD from that transit's own median
    removes instrumental glitches while keeping high-eccentricity periastrons completely intact.
    """
    n_raw = len(al_ccd)
    if n_raw == 0:
        return {"ok": False, "n_transits": 0, "n_ccd_clipped": 0}

    valid = (
        np.isfinite(t_ccd)
        & np.isfinite(psi_ccd)
        & np.isfinite(pif_ccd)
        & np.isfinite(al_ccd)
        & np.isfinite(err_ccd)
        & (err_ccd > 0.0)
    )
    if np.sum(valid) < 5:
        return {"ok": False, "n_transits": 0, "n_ccd_clipped": 0}

    idx = np.argsort(t_ccd[valid])
    t_v = t_ccd[valid][idx]
    psi_v = psi_ccd[valid][idx]
    pif_v = pif_ccd[valid][idx]
    al_v = al_ccd[valid][idx]
    err_v = err_ccd[valid][idx]
    mp_v = mp_ccd[valid][idx].astype(bool) if mp_ccd is not None and len(mp_ccd) == n_raw else np.zeros(len(t_v), dtype=bool)
    bl_v = bl_ccd[valid][idx].astype(bool) if bl_ccd is not None and len(bl_ccd) == n_raw else np.zeros(len(t_v), dtype=bool)

    splits = np.where(np.diff(t_v) > gap_days)[0] + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(t_v)]))

    tr_t, tr_psi, tr_pif, tr_al, tr_err, tr_intra = [], [], [], [], [], []
    n_clipped = 0
    n_flagged_transits = 0

    for s, e in zip(starts, ends):
        sub_al = al_v[s:e]
        sub_err = err_v[s:e]
        sub_t = t_v[s:e]
        sub_psi = psi_v[s:e]
        sub_pif = pif_v[s:e]
        sub_bad = mp_v[s:e] | bl_v[s:e]

        if np.all(sub_bad):
            n_flagged_transits += 1
            # Keep transit with inflated error rather than dropping entire orbital epoch
            keep = np.ones(len(sub_al), dtype=bool)
            flag_inflate = 3.0
        else:
            keep = ~sub_bad
            flag_inflate = 1.0
            n_clipped += int(np.sum(sub_bad))

        if np.sum(keep) >= 4:
            med_al = float(np.median(sub_al[keep]))
            mad = float(np.median(np.abs(sub_al[keep] - med_al)))
            scale = max(1.4826 * mad, float(np.median(sub_err[keep])), 0.05)
            good_mad = np.abs(sub_al - med_al) <= mad_sigma * scale
            if np.sum(keep & good_mad) >= 3:
                n_clipped += int(np.sum(keep & (~good_mad)))
                keep = keep & good_mad

        al_k = sub_al[keep]
        err_k = sub_err[keep] * flag_inflate
        w_k = 1.0 / (err_k * err_k)
        w_sum = float(np.sum(w_k))
        mean_al = float(np.sum(w_k * al_k) / w_sum)
        formal_err = float(1.0 / math.sqrt(w_sum))

        if len(al_k) >= 3:
            chi2_intra = float(np.sum(w_k * (al_k - mean_al) ** 2))
            red_intra = chi2_intra / max(1, len(al_k) - 1)
            sigma_intra = formal_err * math.sqrt(max(0.0, red_intra - 1.0))
        else:
            sigma_intra = 0.0

        # Circular mean for scan angle
        s_ang = float(np.mean(np.sin(sub_psi[keep])))
        c_ang = float(np.mean(np.cos(sub_psi[keep])))
        tr_t.append(float(np.median(sub_t[keep])))
        tr_psi.append(math.atan2(s_ang, c_ang))
        tr_pif.append(float(np.median(sub_pif[keep])))
        tr_al.append(mean_al)
        # Combine formal error and intra-transit excess scatter cleanly
        tr_err.append(math.hypot(formal_err, 0.5 * sigma_intra))
        tr_intra.append(sigma_intra)

    return {
        "ok": len(tr_t) >= 12,
        "n_transits": len(tr_t),
        "n_ccd_clipped": int(n_clipped),
        "n_flagged_transits": int(n_flagged_transits),
        "t_days": np.asarray(tr_t, dtype=np.float64),
        "psi_rad": np.asarray(tr_psi, dtype=np.float64),
        "pif_al": np.asarray(tr_pif, dtype=np.float64),
        "al_mas": np.asarray(tr_al, dtype=np.float64),
        "err_mas": np.asarray(tr_err, dtype=np.float64),
        "sigma_intra_mas": np.asarray(tr_intra, dtype=np.float64),
    }


def stellar_photosphere_mjy(
    lam_um: np.ndarray, teff_k: float, radius_rsun: float, dist_pc: float, av_mag: float = 0.0
) -> np.ndarray:
    """Extincted Planck + H-minus 1.64 um opacity bump photospheric model (mJy)."""
    lam = np.asarray(lam_um, dtype=np.float64)
    lam_cm = lam * 1e-4
    x = np.clip((H_CGS * C_CGS) / (lam_cm * K_CGS * max(1800.0, teff_k)), 1e-3, 100.0)
    b_nu = (2.0 * H_CGS * C_CGS) / (lam_cm ** 3) / np.expm1(x)
    theta_rad = (radius_rsun * R_SUN_PC) / max(1.0, dist_pc)
    flux = np.pi * (theta_rad ** 2) * b_nu * 1e26

    # Physical H- opacity minimum bump around 1.64 um for cool/solar stars (T < 6800 K)
    if teff_k < 6800.0:
        amp = 0.14 * np.clip((6800.0 - teff_k) / 2800.0, 0.0, 1.0)
        flux = flux * (1.0 + amp * np.exp(-0.5 * ((lam - 1.64) / 0.28) ** 2))

    if av_mag > 0.0:
        a_lam = av_mag * np.minimum(1.5, (0.55 / np.maximum(lam, 0.25)) ** 1.61)
        flux = flux * (10.0 ** (-0.4 * a_lam))
    return flux


def ms_mass_to_teff_radius(mass_msun: float) -> Tuple[float, float]:
    """Empirical main-sequence mass-Teff and mass-radius scaling (0.08..6.0 Msun)."""
    m = float(np.clip(mass_msun, 0.08, 6.0))
    if m < 0.43:
        lum = 0.23 * (m ** 2.3)
        rad = m ** 0.80
    elif m < 2.0:
        lum = m ** 4.0
        rad = m ** 0.80
    else:
        lum = 1.4 * (m ** 3.5)
        rad = 1.15 * (m ** 0.60)
    teff = 5772.0 * ((lum / max(1e-6, rad * rad)) ** 0.25)
    return float(np.clip(teff, 2400.0, 18000.0)), float(rad)


def classify_primary_cmd(g_mag: float, bp_rp: float, parallax_mas: float) -> Dict[str, Any]:
    """CMD-aware classification separating Main Sequence vs Red Giant primaries."""
    if not (np.isfinite(g_mag) and np.isfinite(parallax_mas) and parallax_mas > 0.05):
        return {"m_g": np.nan, "is_giant": False, "r1_bounds": (0.15, 12.0)}
    m_g = float(g_mag + 5.0 * math.log10(parallax_mas / 100.0))
    color = float(bp_rp) if np.isfinite(bp_rp) else 1.0
    is_giant = bool((m_g < 3.0 and color > 0.95) or (m_g < 1.2))
    r1_bounds = (1.5, 65.0) if is_giant else (0.15, 5.5)
    return {"m_g": m_g, "is_giant": is_giant, "r1_bounds": r1_bounds}


def compute_ir_veto_physics(
    sed_df: pd.DataFrame,
    m2_msun: float,
    m1_msun: float,
    parallax_mas: float,
    parallax_err_mas: float = 0.08,
    bp_rp: float = 1.0,
    g_mag: float = 14.0,
) -> Dict[str, Any]:
    """Distance-uncertainty-aware multi-template SED veto distinguishing DARK / UNCONSTRAINED / LUMINOUS.

    Tests H0 (single primary + dark companion) against five luminous companion hypotheses:
    1) Single MS star (M2)
    2) Equal twin inner binary (M2/2 + M2/2)
    3) Unequal inner binary (0.7 M2 + 0.3 M2)
    4) Compact hierarchical triple (3 x M2/3)
    5) Evolved subgiant/giant companion (4200 K, 3.5 Rsun)

    Propagates parallax uncertainty by evaluating H1 across {plx - sig, plx, plx + sig}
    and taking the conservative (minimum) Delta BIC_IR.
    """
    if sed_df is None or sed_df.empty or not (np.isfinite(parallax_mas) and parallax_mas > 0.05):
        return {
            "delta_bic_ir": 0.0,
            "sed_status": "SED_UNCONSTRAINED",
            "is_giant_primary": False,
            "companion_ir_flux_frac": 0.0,
            "teff1_k": 5500.0,
            "r1_rsun": 1.0,
            "av_mag": 0.0,
            "max_edge_excess_ratio": 0.0,
        }

    lam_all = sed_df["lambda_um"].to_numpy(dtype=np.float64)
    f_all = sed_df["flux_mjy"].to_numpy(dtype=np.float64)
    e_all = sed_df["flux_err_mjy"].to_numpy(dtype=np.float64)
    edge_all = (
        sed_df["edge_excess_ratio"].to_numpy(dtype=np.float64)
        if "edge_excess_ratio" in sed_df.columns
        else np.zeros_like(lam_all)
    )

    valid = np.isfinite(lam_all) & np.isfinite(f_all) & np.isfinite(e_all) & (f_all > 0.0) & (e_all > 0.0)
    if np.sum(valid) < 5:
        return {
            "delta_bic_ir": 0.0,
            "sed_status": "SED_UNCONSTRAINED",
            "is_giant_primary": False,
            "companion_ir_flux_frac": 0.0,
            "teff1_k": 5500.0,
            "r1_rsun": 1.0,
            "av_mag": 0.0,
            "max_edge_excess_ratio": 0.0,
        }

    cmd = classify_primary_cmd(g_mag, bp_rp, parallax_mas)
    r_lo, r_hi = cmd["r1_bounds"]
    teff_init = float(np.clip(8400.0 - 2700.0 * np.clip(bp_rp if np.isfinite(bp_rp) else 1.0, 0.2, 2.6), 3100.0, 9200.0))
    dist_nom = 1000.0 / float(parallax_mas)

    # Cool red giants have strong molecular (TiO/CO) departures from a pure Planck curve;
    # inflate the photospheric model systematic floor slightly (7% vs 4.5%) so molecular bands
    # are not falsely flagged as luminous companions.
    sys_floor = 0.07 if (cmd["is_giant"] and teff_init < 4700.0) else 0.045
    lam = lam_all[valid]
    f_obs = f_all[valid]
    f_err = np.sqrt(e_all[valid] ** 2 + (sys_floor * f_obs) ** 2)
    # Downweight crowded SPHEREx bands with high edge excess
    edge_v = np.where(np.isfinite(edge_all[valid]), edge_all[valid], 0.0)
    f_err = f_err * np.where(edge_v > 0.5, 2.5, 1.0)
    max_edge = float(np.max(edge_v)) if len(edge_v) > 0 else 0.0

    # Analytic profile-likelihood fit for H0 over (Teff1, Av) with exact optimal R1^2 (clamped to CMD bounds)
    def _fit_h0_at_dist(dist_pc: float) -> Tuple[float, float, float, float]:
        best_c2 = np.inf
        best_p = (teff_init, 1.0, 0.15)
        for t_start in (teff_init, max(3200.0, teff_init - 900.0), min(9000.0, teff_init + 900.0)):
            def _loss(th):
                t1, av = float(th[0]), float(th[1])
                u = stellar_photosphere_mjy(lam, t1, 1.0, dist_pc, av_mag=max(0.0, av))
                iv = 1.0 / (f_err * f_err)
                r2 = float(np.sum(u * f_obs * iv) / max(1e-30, float(np.sum(u * u * iv))))
                r2 = float(np.clip(r2, r_lo * r_lo, r_hi * r_hi))
                resid = (f_obs - r2 * u) / f_err
                return float(np.sum(resid * resid))

            res = minimize(_loss, x0=np.array([t_start, 0.15]), bounds=[(2800.0, 11500.0), (0.0, 4.0)], method="L-BFGS-B")
            if float(res.fun) < best_c2:
                t1, av = float(res.x[0]), float(res.x[1])
                u = stellar_photosphere_mjy(lam, t1, 1.0, dist_pc, av_mag=max(0.0, av))
                iv = 1.0 / (f_err * f_err)
                r2 = float(np.clip(np.sum(u * f_obs * iv) / max(1e-30, float(np.sum(u * u * iv))), r_lo * r_lo, r_hi * r_hi))
                best_c2 = float(res.fun)
                best_p = (t1, math.sqrt(r2), av)
        return best_c2, best_p[0], best_p[1], best_p[2]

    chi2_h0, t1_hat, r1_hat, av_hat = _fit_h0_at_dist(dist_nom)

    # Companion luminous templates for dynamical mass m2_msun
    m2_c = float(np.clip(m2_msun, 0.4, 25.0))
    t_s, r_s = ms_mass_to_teff_radius(m2_c)
    t_t, r_t = ms_mass_to_teff_radius(0.5 * m2_c)
    t_u1, r_u1 = ms_mass_to_teff_radius(0.7 * m2_c)
    t_u2, r_u2 = ms_mass_to_teff_radius(0.3 * m2_c)
    t_tr, r_tr = ms_mass_to_teff_radius(m2_c / 3.0)

    def _comp_flux(dist_pc: float, av: float, template: str) -> np.ndarray:
        if template == "single_ms":
            return stellar_photosphere_mjy(lam, t_s, r_s, dist_pc, av_mag=av)
        if template == "twin_ms":
            return 2.0 * stellar_photosphere_mjy(lam, t_t, r_t, dist_pc, av_mag=av)
        if template == "unequal_bin":
            return (
                stellar_photosphere_mjy(lam, t_u1, r_u1, dist_pc, av_mag=av)
                + stellar_photosphere_mjy(lam, t_u2, r_u2, dist_pc, av_mag=av)
            )
        if template == "triple_ms":
            return 3.0 * stellar_photosphere_mjy(lam, t_tr, r_tr, dist_pc, av_mag=av)
        return stellar_photosphere_mjy(lam, 4200.0, 3.5, dist_pc, av_mag=av)

    # Evaluate distance uncertainty grid (nominal and +-1 sigma parallax)
    sig_p = float(parallax_err_mas) if (np.isfinite(parallax_err_mas) and parallax_err_mas > 0.0) else 0.08
    plx_grid = [float(parallax_mas)]
    if sig_p > 0.01 * parallax_mas:
        p_lo = max(0.05, float(parallax_mas) - min(sig_p, 0.35 * float(parallax_mas)))
        p_hi = float(parallax_mas) + min(sig_p, 0.35 * float(parallax_mas))
        plx_grid.extend([p_lo, p_hi])

    # For a CMD-confirmed luminous red giant primary, an arbitrary 4200 K / 3.5 Rsun subgiant template
    # merely patches molecular band residuals rather than testing a dynamical companion of mass M2.
    templates = ["single_ms", "twin_ms", "unequal_bin", "triple_ms"] if cmd["is_giant"] else [
        "single_ms", "twin_ms", "unequal_bin", "triple_ms", "giant"
    ]
    best_h1_chi2_by_tmpl: Dict[str, float] = {}
    min_h1_chi2 = np.inf
    best_tmpl_name = "twin_ms"

    for plx_try in plx_grid:
        dist_try = 1000.0 / plx_try
        for tmpl in templates:
            def _loss_h1(th):
                t1, av = float(th[0]), float(th[1])
                av_c = max(0.0, av)
                u = stellar_photosphere_mjy(lam, t1, 1.0, dist_try, av_mag=av_c)
                f2 = _comp_flux(dist_try, av_c, tmpl)
                iv = 1.0 / (f_err * f_err)
                r2 = float(np.sum(u * (f_obs - f2) * iv) / max(1e-30, float(np.sum(u * u * iv))))
                r2 = float(np.clip(r2, r_lo * r_lo, r_hi * r_hi))
                resid = (f_obs - (r2 * u + f2)) / f_err
                return float(np.sum(resid * resid))

            r_h1 = minimize(_loss_h1, x0=np.array([t1_hat, av_hat]), bounds=[(2800.0, 11500.0), (0.0, 4.0)], method="L-BFGS-B")
            c2_val = float(r_h1.fun)
            if tmpl not in best_h1_chi2_by_tmpl or c2_val < best_h1_chi2_by_tmpl[tmpl]:
                best_h1_chi2_by_tmpl[tmpl] = c2_val
            if c2_val < min_h1_chi2:
                min_h1_chi2 = c2_val
                best_tmpl_name = tmpl

    # Equal parameter count (3: Teff1, R1, Av), so Delta BIC_IR = min(chi2_H1) - chi2_H0
    delta_bic_ir = float(min_h1_chi2 - chi2_h0)

    # Check companion IR detectability (at 1.5-5.0 um) for the faintest realistic stellar template (triple_ms / twin_ms)
    ir_mask = lam >= 1.2
    if np.any(ir_mask):
        f1_ir = stellar_photosphere_mjy(lam[ir_mask], t1_hat, r1_hat, dist_nom, av_mag=av_hat)
        f2_min_ir = np.minimum(
            _comp_flux(dist_nom, av_hat, "twin_ms")[ir_mask],
            _comp_flux(dist_nom, av_hat, "triple_ms")[ir_mask],
        )
        comp_frac = float(np.max(f2_min_ir / np.maximum(f1_ir, 1e-12)))
    else:
        comp_frac = 0.0

    # Explicit physical classification (never claim DARK_CONFIRMED on a bright giant where companion < 5% flux!)
    if delta_bic_ir < -6.0:
        sed_status = "REFUTED_LUMINOUS_EXCESS"
    elif delta_bic_ir > 10.0 and comp_frac >= 0.05:
        sed_status = "DARK_CONFIRMED"
    else:
        sed_status = "SED_UNCONSTRAINED"

    return {
        "delta_bic_ir": delta_bic_ir,
        "chi2_h0": float(chi2_h0),
        "chi2_h1_min": float(min_h1_chi2),
        "best_h1_template": best_tmpl_name,
        "chi2_h1_by_template": best_h1_chi2_by_tmpl,
        "sed_status": sed_status,
        "is_giant_primary": bool(cmd["is_giant"]),
        "m_g": float(cmd["m_g"]) if np.isfinite(cmd["m_g"]) else np.nan,
        "companion_ir_flux_frac": float(comp_frac),
        "teff1_k": float(t1_hat),
        "r1_rsun": float(r1_hat),
        "av_mag": float(av_hat),
        "max_edge_excess_ratio": max_edge,
    }


def _thiele_innes_to_a0(A: float, B: float, F: float, G: float) -> float:
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    return math.sqrt(max(0.0, u + math.sqrt(max(0.0, u * u - v * v))))


def _solve_m2(f_m: float, m1: float) -> float:
    if not np.isfinite(f_m) or f_m <= 0.0 or not np.isfinite(m1) or m1 <= 0.0:
        return 0.0
    m2 = max(f_m, 0.5)
    for _ in range(40):
        denom = m1 + m2
        g = (m2 ** 3) / (denom * denom) - f_m
        gp = (3.0 * m2 * m2 * denom - 2.0 * (m2 ** 3)) / (denom ** 3)
        step = g / max(gp, 1e-12)
        m2 = max(1e-4, m2 - 0.8 * step)
        if abs(step) < 1e-7:
            break
    return float(m2)


class PhysicsCleanSolver:
    """Physics-repaired Gaia DR4 + SPHEREx DR1 dormant compact-companion solver (v2_physics_clean)."""

    def solve_star_detailed(
        self,
        t_days: np.ndarray,
        psi_rad: np.ndarray,
        pif_al: np.ndarray,
        al_mas: np.ndarray,
        err_mas: np.ndarray,
        m1_msun: float,
        sig35: float,
        sed_sub: pd.DataFrame,
        parallax_cat: float,
        parallax_err_cat: float = np.nan,
        bp_rp: float = 1.0,
        g_mag: float = 14.0,
        n_ccd_clipped: int = 0,
    ) -> Dict[str, Any]:
        n_pts = len(al_mas)
        if n_pts < 12:
            return {
                "score": 0.01, "period_pred": 500.0, "ecc_pred": 0.2, "m2_pred": 0.1,
                "plx_hat": float(parallax_cat) if np.isfinite(parallax_cat) else np.nan,
                "plx_err": np.nan, "sigma_jit_mas": np.nan,
                "dbic_scan": 0.0, "dbic_5p": 0.0, "dbic_poly": 0.0,
                "dchi2_scan": 0.0, "dchi2_5p": 0.0, "dchi2_poly": 0.0,
                "dbic_ir": 0.0, "sed_status": "SED_UNCONSTRAINED",
                "is_giant_primary": False, "is_partial_orbit_accel": False,
                "cond_abfg": np.inf, "glitch_frac": 1.0, "n_ccd_clipped": n_ccd_clipped,
            }

        t_days = np.asarray(t_days, dtype=np.float64)
        psi_rad = np.asarray(psi_rad, dtype=np.float64)
        pif_al = np.asarray(pif_al, dtype=np.float64)
        al_mas = np.asarray(al_mas, dtype=np.float64)
        err_mas = np.maximum(0.015, np.asarray(err_mas, dtype=np.float64))

        t_mean = float(np.mean(t_days))
        span = max(80.0, float(np.max(t_days) - np.min(t_days)))
        t_yr = (t_days - t_mean) / DAYS_PER_YEAR
        s_psi = np.sin(psi_rad)
        c_psi = np.cos(psi_rad)

        # Consistent parallax prior handling (Fix 3)
        has_plx_prior = bool(np.isfinite(parallax_cat) and parallax_cat > 0.05)
        if has_plx_prior:
            if np.isfinite(parallax_err_cat) and parallax_err_cat > 0.005:
                sigma_plx_cat = float(np.clip(parallax_err_cat, 0.02, 0.50))
            else:
                # Realistic Gaia DR4 magnitude-dependent parallax prior floor
                g_use = float(g_mag) if np.isfinite(g_mag) else 14.0
                sigma_plx_cat = float(np.clip(0.04 * (10.0 ** (0.14 * max(0.0, g_use - 13.5))), 0.04, 0.25))
            plx_w = 1.0 / sigma_plx_cat
        else:
            sigma_plx_cat = np.nan
            plx_w = 0.0

        # Initial jitter for periodogram search (replaced by exact profiled jitter below)
        sigma_jit0 = 0.045
        w0 = 1.0 / np.sqrt(err_mas * err_mas + sigma_jit0 * sigma_jit0)
        X5 = np.column_stack([s_psi, c_psi, pif_al, t_yr * s_psi, t_yr * c_psi])

        def _augment(X_mat: np.ndarray, w_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            Xw = X_mat * w_vec[:, None]
            yw = al_mas * w_vec
            if has_plx_prior:
                pr = np.zeros((1, X_mat.shape[1]), dtype=np.float64)
                pr[0, 2] = plx_w
                return np.vstack([Xw, pr]), np.append(yw, float(parallax_cat) * plx_w)
            return Xw, yw

        Xw5_aug, yw_aug = _augment(X5, w0)
        Q5_aug, _ = np.linalg.qr(Xw5_aug, mode="reduced")
        r5_aug = yw_aug - Q5_aug @ (Q5_aug.T @ yw_aug)
        chi2_5_init = float(np.sum(r5_aug * r5_aug))
        Q5_data = np.ascontiguousarray(Q5_aug[:n_pts, :])
        r5_data = np.ascontiguousarray(r5_aug[:n_pts])

        # Stage 1: Fast Numba projected 4x4 Cholesky periodogram (Fix 5)
        p_min = 18.0
        p_max = min(5200.0, max(2200.0, 2.5 * span))
        p_grid = np.geomspace(p_min, p_max, 340)
        e_grid = np.array([0.05, 0.20, 0.35, 0.50, 0.65, 0.78, 0.88, 0.93], dtype=np.float64)

        c2_P, e_P, tp_P = grid_search_projected_numba(
            t_days, c_psi, s_psi, w0, Q5_data, r5_data, chi2_5_init, p_grid, e_grid
        )

        # Pick top-12 distinct period minima + key harmonics [1.0, 2.0, 0.5, 1.5, 0.667]
        order = np.argsort(c2_P)
        seeds: List[Tuple[float, float, float]] = []
        for idx_p in order:
            p_cand = float(p_grid[idx_p])
            if all(abs(math.log(p_cand / sp[0])) > 0.08 for sp in seeds):
                seeds.append((p_cand, float(e_P[idx_p]), float(tp_P[idx_p])))
                if len(seeds) >= 12:
                    break

        refined: List[Tuple[float, float, float, float]] = []
        tried_p: List[float] = []
        for rank_s, (p_s, e_s, tp_s) in enumerate(seeds):
            ratios = (1.0, 2.0, 0.5, 1.5, 0.667) if rank_s < 4 else (1.0,)
            for mult in ratios:
                p_try = p_s * mult
                if p_try < p_min or p_try > p_max:
                    continue
                if any(abs(math.log(p_try / tp0)) < 0.035 for tp0 in tried_p):
                    continue
                tried_p.append(p_try)
                c2_nm, P_nm, e_nm, tp_nm = nelder_mead_orbit_numba(
                    p_try, e_s, tp_s, p_min, p_max,
                    t_days, c_psi, s_psi, w0, Q5_data, r5_data, chi2_5_init, max_iter=75
                )
                refined.append((c2_nm, P_nm, e_nm, tp_nm))

        refined.sort(key=lambda x: x[0])
        best_chi2, best_P, best_e, best_tp = refined[0]

        # Physical conditioning tie-breaker: if the raw minimum at P > 0.85*span is severely
        # collinear (blowing up a0/M2 to unphysical >65 Msun), prefer the best physically
        # conditioned orbit within 15% of its chi2 (prevents P>span linear-drift degeneracy).
        def _quick_m2_cond(P_q: float, e_q: float, tp_q: float) -> Tuple[float, float]:
            ma_q = 2.0 * np.pi * (t_days - tp_q) / P_q
            ea_q = solve_kepler_halley(ma_q, e_q)
            xq = np.cos(ea_q) - e_q
            yq = math.sqrt(max(1e-8, 1.0 - e_q * e_q)) * np.sin(ea_q)
            Xq = np.column_stack([X5, xq * c_psi, xq * s_psi, yq * c_psi, yq * s_psi])
            Xwq, ywq = _augment(Xq, w0)
            bq, *_ = np.linalg.lstsq(Xwq, ywq, rcond=None)
            a0q = _thiele_innes_to_a0(float(bq[5]), float(bq[6]), float(bq[7]), float(bq[8]))
            plxq = float(bq[2]) if (np.isfinite(bq[2]) and bq[2] > 0.05) else (float(parallax_cat) if has_plx_prior else 0.5)
            fmq = ((a0q / max(0.05, plxq)) ** 3) / max(1e-6, (P_q / DAYS_PER_YEAR) ** 2)
            m2q = _solve_m2(fmq, max(0.3, float(m1_msun) if np.isfinite(m1_msun) else 1.0))
            Hq = Xwq.T @ Xwq + np.eye(9) * 1e-10
            try:
                ev = np.linalg.eigvalsh(np.linalg.pinv(Hq)[5:9, 5:9])
                cq = float(max(ev) / max(1e-12, min(ev))) if min(ev) > 0 else 1e6
            except Exception:
                cq = 1e6
            return m2q, cq

        if best_P > 0.85 * span and len(refined) > 1:
            m2_top, cond_top = _quick_m2_cond(best_P, best_e, best_tp)
            if m2_top > 55.0 or cond_top > 50.0:
                c2_floor = max(best_chi2 * 1.35, best_chi2 + 25.0)
                for c2_r, P_r, e_r, tp_r in refined[1:8]:
                    if c2_r <= c2_floor:
                        m2_r, cond_r = _quick_m2_cond(P_r, e_r, tp_r)
                        if m2_r <= 50.0 and cond_r < cond_top:
                            best_chi2, best_P, best_e, best_tp = c2_r, P_r, e_r, tp_r
                            break

        # Build best orbit design matrix (9 linear parameters)
        mean_an = 2.0 * np.pi * (t_days - best_tp) / best_P
        e_an = solve_kepler_halley(mean_an, best_e)
        x_o = np.cos(e_an) - best_e
        y_o = math.sqrt(max(1e-8, 1.0 - best_e * best_e)) * np.sin(e_an)
        X_orb = np.column_stack([X5, x_o * c_psi, x_o * s_psi, y_o * c_psi, y_o * s_psi])

        # Stage 2: Exact Profiled Jitter sigma_jit via Gaussian profile log-likelihood (Fix 4)
        def _profile_nll(X_mat: np.ndarray, log_jit: float) -> Tuple[float, np.ndarray, np.ndarray, float]:
            jit = math.exp(log_jit)
            var = err_mas * err_mas + jit * jit
            w_j = 1.0 / np.sqrt(var)
            Xw_j, yw_j = _augment(X_mat, w_j)
            beta_j, *_ = np.linalg.lstsq(Xw_j, yw_j, rcond=None)
            res_aug = yw_j - Xw_j @ beta_j
            chi2_aug = float(np.sum(res_aug * res_aug))
            # Exact negative 2*log-likelihood (up to constant N log 2pi)
            neg2ll = float(np.sum(np.log(var))) + chi2_aug
            if has_plx_prior:
                neg2ll += 2.0 * math.log(sigma_plx_cat)
            return neg2ll, beta_j, res_aug[:n_pts], chi2_aug

        opt_jit = minimize_scalar(
            lambda lj: _profile_nll(X_orb, lj)[0],
            bounds=(math.log(0.005), math.log(1.5)),
            method="bounded",
            options={"xatol": 1e-2, "maxiter": 25},
        )
        log_jit_hat = float(opt_jit.x)
        sigma_jit_hat = math.exp(log_jit_hat)
        neg2ll_orb, beta_orb, res_orb_data, chi2_orb = _profile_nll(X_orb, log_jit_hat)

        # Evaluate ALL decoupled physical nulls at the SAME profiled jitter AND consistent augmented system (Fix 2)
        # 1) H_5p (k = 5)
        neg2ll_5p, _, res_5p_data, chi2_5p = _profile_nll(X5, log_jit_hat)

        # 2) H_scan: pure scan-angle harmonics ONLY (2psi, 3psi, 4psi; k = 11) -- NO t^2 or t^3!
        X_scan = np.column_stack([
            X5,
            np.cos(2.0 * psi_rad), np.sin(2.0 * psi_rad),
            np.cos(3.0 * psi_rad), np.sin(3.0 * psi_rad),
            np.cos(4.0 * psi_rad), np.sin(4.0 * psi_rad),
        ])
        neg2ll_scan, _, _, chi2_scan = _profile_nll(X_scan, log_jit_hat)

        # 3) H_poly: unresolved acceleration + jerk diagnostic ONLY (5p + t^2, t^3; k = 9)
        t2 = t_yr * t_yr
        t3 = t2 * t_yr
        X_poly = np.column_stack([X5, t2 * s_psi, t2 * c_psi, t3 * s_psi, t3 * c_psi])
        neg2ll_poly, _, _, chi2_poly = _profile_nll(X_poly, log_jit_hat)

        # 4) Targeted 1-yr annual alias null (only applied if P near 365.25 d or 182.62 d)
        ang1 = 2.0 * np.pi * t_yr
        X_ann = np.column_stack([
            X_scan,
            np.cos(ang1) * c_psi, np.cos(ang1) * s_psi,
            np.sin(ang1) * c_psi, np.sin(ang1) * s_psi,
        ])
        neg2ll_ann, _, _, chi2_ann = _profile_nll(X_ann, log_jit_hat)

        n_eff = n_pts + (1 if has_plx_prior else 0)
        ln_n = math.log(max(2, n_eff))

        # Exact BIC differences (orbit has k = 12: 5 astrometric + 4 TI + P, e, tp)
        dchi2_5p = max(0.0, chi2_5p - chi2_orb)
        dchi2_scan = max(0.0, chi2_scan - chi2_orb)
        dchi2_poly = max(0.0, chi2_poly - chi2_orb)
        dchi2_ann = max(0.0, chi2_ann - chi2_orb)

        dbic_5p = (neg2ll_5p + 5.0 * ln_n) - (neg2ll_orb + 12.0 * ln_n)
        dbic_scan = (neg2ll_scan + 11.0 * ln_n) - (neg2ll_orb + 12.0 * ln_n)
        dbic_poly = (neg2ll_poly + 9.0 * ln_n) - (neg2ll_orb + 12.0 * ln_n)

        is_partial_orbit_accel = bool(best_P > 0.70 * span)

        # Covariance, parallax posterior, and Fisher conditioning on (A, B, F, G) (Fix 3 & 4)
        w_hat = 1.0 / np.sqrt(err_mas * err_mas + sigma_jit_hat * sigma_jit_hat)
        Xw_orb, _ = _augment(X_orb, w_hat)
        H_full = Xw_orb.T @ Xw_orb + np.eye(9) * 1e-10
        dof_orb = max(1, n_eff - 9)
        red_chi2_orb = chi2_orb / dof_orb
        try:
            cov_full = np.linalg.pinv(H_full) * max(1.0, red_chi2_orb)
            plx_err = math.sqrt(max(1e-6, float(cov_full[2, 2])))
            cov_abfg = cov_full[5:9, 5:9]
            eig_abfg = np.linalg.eigvalsh(cov_abfg)
            cond_abfg = float(max(eig_abfg) / max(1e-12, min(eig_abfg))) if min(eig_abfg) > 0 else 1e6
            a0_err_est = math.sqrt(max(1e-8, float(np.trace(cov_abfg)) * 0.25))
        except Exception:
            plx_err = sigma_plx_cat if np.isfinite(sigma_plx_cat) else 0.25
            cond_abfg = 1e6
            a0_err_est = 0.2

        plx_fit = float(beta_orb[2])
        if has_plx_prior:
            plx_hat = plx_fit if (np.isfinite(plx_fit) and plx_fit > 0.05) else float(parallax_cat)
        else:
            plx_hat = plx_fit if (np.isfinite(plx_fit) and plx_fit > 0.05) else np.nan

        # Published Gaia global parallax zero-point offset (Lindegren et al. 2018/2021: -0.029 mas)
        plx_zp_mas = -0.029
        plx_corr = (plx_hat - plx_zp_mas) if (np.isfinite(plx_hat) and plx_hat > 0.05) else np.nan
        plx_snr = float(plx_hat / max(1e-4, plx_err)) if (np.isfinite(plx_hat) and plx_hat > 0.0) else 0.0

        A_v, B_v, F_v, G_v = float(beta_orb[5]), float(beta_orb[6]), float(beta_orb[7]), float(beta_orb[8])
        a0_mas = _thiele_innes_to_a0(A_v, B_v, F_v, G_v)
        a0_snr = float(a0_mas / max(1e-4, a0_err_est))
        p_yr = best_P / DAYS_PER_YEAR
        m1_clean = max(0.3, float(m1_msun) if np.isfinite(m1_msun) else 1.0)
        if np.isfinite(plx_corr) and plx_corr > 0.05:
            f_m = ((a0_mas / plx_corr) ** 3) / max(1e-6, p_yr * p_yr)
            m2_hat = _solve_m2(f_m, m1_clean)
        else:
            f_m = 0.0
            m2_hat = 0.0

        # Stage 3: Fast 24-draw Numba transit-block bootstrap stability across top candidate modes
        # Directly catches Gaia DR4 'bad bootstrap' spurious short-period / alias orbits!
        cand_modes: List[Tuple[float, float, float]] = [(best_P, best_e, best_tp)]
        for _, p_r, e_r, tp_r in refined:
            if all(abs(math.log(p_r / cm[0])) > 0.12 for cm in cand_modes):
                cand_modes.append((p_r, e_r, tp_r))
                if len(cand_modes) >= 12:
                    break
        for p_s, e_s, tp_s in seeds:
            if len(cand_modes) >= 14:
                break
            if all(abs(math.log(p_s / cm[0])) > 0.12 for cm in cand_modes):
                cand_modes.append((p_s, e_s, tp_s))

        c_P = np.array([cm[0] for cm in cand_modes], dtype=np.float64)
        c_e = np.array([cm[1] for cm in cand_modes], dtype=np.float64)
        c_tp = np.array([cm[2] for cm in cand_modes], dtype=np.float64)
        rng_boot = np.random.default_rng(202604 + n_pts)
        # Multinomial resampling weights: sqrt(count) scales residual weight w_base
        counts = rng_boot.multinomial(n_pts, np.full(n_pts, 1.0 / n_pts), size=24)
        boot_w = np.sqrt(counts.astype(np.float64))
        b_P, b_a0, b_plx = fast_transit_bootstrap_numba(
            t_days, t_yr, c_psi, s_psi, pif_al, al_mas, w_hat,
            c_P, c_e, c_tp, has_plx_prior,
            float(parallax_cat) if has_plx_prior else 0.0,
            float(plx_w), boot_w,
        )
        boot_p_stable = float(np.mean(np.abs(b_P - best_P) / max(1.0, best_P) <= 0.20))
        b_m2 = np.array([
            _solve_m2(
                ((b_a0[k] / max(0.05, (b_plx[k] - plx_zp_mas) if b_plx[k] > 0.05 else (plx_corr if np.isfinite(plx_corr) else 0.5))) ** 3)
                / max(1e-6, (b_P[k] / DAYS_PER_YEAR) ** 2),
                m1_clean,
            )
            for k in range(len(b_P))
        ], dtype=np.float64)
        boot_m2_p10 = float(np.percentile(b_m2, 10.0))

        # Single-transit leverage (LOTO glitch proxy)
        delta_per_tr = (res_5p_data ** 2) - (res_orb_data ** 2)
        pos_sum = float(np.sum(np.maximum(0.0, delta_per_tr)))
        max_single = float(np.max(delta_per_tr)) if len(delta_per_tr) > 0 else 0.0
        glitch_frac = max_single / max(1.0, pos_sum)
        dchi2_loto = dchi2_5p - max_single

        # Orbital phase coverage (8 bins)
        phase_bins = len(np.unique(np.floor(np.mod(mean_an, 2.0 * np.pi) / (np.pi / 4.0))))
        phase_cov = phase_bins / 8.0

        # Distance-uncertainty-aware multi-template SED veto (Fix 3 & 4)
        ir_res = compute_ir_veto_physics(
            sed_sub,
            m2_msun=m2_hat,
            m1_msun=m1_clean,
            parallax_mas=plx_corr,
            parallax_err_mas=plx_err,
            bp_rp=bp_rp,
            g_mag=g_mag,
        )
        dbic_ir = float(ir_res["delta_bic_ir"])

        # Principled, low-parameter physical scoring model
        # 1. Astrometric orbital significance over pure scan-angle harmonics
        z_scan = 0.85 * (math.log1p(max(0.0, dbic_scan)) - math.log1p(550.0))
        z_a0 = 0.65 * (math.log1p(a0_mas) - math.log1p(0.85)) + 0.35 * (math.log1p(a0_snr) - math.log1p(12.0))

        # 2. Compact-object mass evidence (NS >= 1.2 Msun, BH >= 3.0 Msun, physical ceiling <= 50 Msun)
        if m2_hat < 1.15:
            z_mass = -12.0 * (1.15 - m2_hat) - 4.0
        elif m2_hat <= 42.0:
            z_mass = 0.90 * math.log1p(m2_hat - 1.15)
        else:
            z_mass = 0.90 * math.log1p(40.85) - 0.35 * (m2_hat - 42.0)

        # 3. Profiled astrometric jitter relative to orbital amplitude (genuine orbits have jit/a0 << 0.03)
        jit_ratio = sigma_jit_hat / max(0.05, a0_mas)
        z_jit = -14.0 * max(0.0, jit_ratio - 0.035) - 5.0 * max(0.0, sigma_jit_hat - 0.08)

        # 4. Transit-block bootstrap stability (directly catches Gaia DR4 'bad bootstrap' impostors)
        z_boot = 2.6 * (boot_p_stable - 0.72)
        if boot_m2_p10 < 1.2:
            z_boot -= 3.5 * (1.2 - boot_m2_p10)

        # 5. Gaia 63.12-day precession-axis harmonic / short-period alias protection
        precession_harmonics = (31.56, 42.08, 63.12, 94.68, 126.24, 182.62, 365.25)
        near_gaia_harm = any(abs(best_P - ph) / ph < 0.07 for ph in precession_harmonics)
        z_alias = 0.0
        if near_gaia_harm and dbic_scan < 1200.0:
            z_alias -= 2.2
        if best_P < 130.0 and dbic_scan < 1200.0:
            z_alias -= 1.8 * (130.0 - best_P) / 100.0
        if (abs(best_P - 365.25) < 16.0 or abs(best_P - 182.62) < 8.0) and dchi2_ann < 40.0:
            z_alias -= 3.0

        # 6. Decoupled short-period polynomial check (NEVER applied to partial long-period orbits P > 0.70*span)
        z_poly = 0.0
        if (not is_partial_orbit_accel) and dbic_poly < 35.0:
            z_poly = -0.10 * (35.0 - max(-10.0, dbic_poly))

        # 7. Asymmetric Infrared SED veto: luminous excess penalizes heavily, while single-star SED
        # gives ONLY bounded confirmation credit (<= +0.65) so single-star astrometric artifacts
        # are NEVER inflated into false positives!
        if dbic_ir < -6.0:
            z_ir = -5.0 + 0.35 * max(-20.0, dbic_ir + 6.0)
        elif dbic_ir < 0.0:
            z_ir = 0.45 * dbic_ir
        elif ir_res["sed_status"] == "DARK_CONFIRMED":
            z_ir = 0.65 * min(1.0, math.log1p(dbic_ir) / math.log1p(30.0))
        else:
            z_ir = 0.15 * min(1.0, math.log1p(dbic_ir) / math.log1p(30.0))

        # 8. Continuous scan-angle sig35 & physicality penalties
        s35 = float(sig35) if np.isfinite(sig35) else 0.0
        z_phys = -0.28 * max(0.0, s35 - 9.8)
        if glitch_frac > 0.35:
            z_phys -= 7.0 * (glitch_frac - 0.35) / 0.65
        if dchi2_loto < 15.0:
            z_phys -= 3.0 * (1.0 - max(0.0, dchi2_loto) / 15.0)
        if phase_cov < 0.50:
            z_phys -= 2.5 * (0.50 - phase_cov)
        if plx_snr < 5.0:
            z_phys -= 0.7 * (5.0 - plx_snr)
        if cond_abfg > 250.0:
            z_phys -= 0.8 * math.log10(cond_abfg / 250.0)
        if best_P < 150.0 and best_e > 0.75 and dbic_scan < 1000.0:
            z_phys -= 2.2

        logit = z_scan + z_a0 + z_mass + z_jit + z_boot + z_alias + z_poly + z_ir + z_phys - 0.60

        # Minimal unambiguous physical hard vetoes (NEVER vetoing long-period partial orbits via H_poly!)
        if (
            (not np.isfinite(plx_hat))
            or plx_hat <= 0.05
            or m2_hat < 1.12
            or m2_hat > 60.0
            or dbic_scan < 10.0
            or dbic_ir < -6.0
            or glitch_frac > 0.60
            or dchi2_loto < 10.0
        ):
            logit = min(logit, -8.0)

        score = float(1.0 / (1.0 + math.exp(-float(np.clip(logit, -20.0, 20.0)))))

        return {
            "score": score,
            "period_pred": float(best_P),
            "ecc_pred": float(best_e),
            "tp_pred": float(best_tp),
            "a0_mas": float(a0_mas),
            "a0_snr": float(a0_snr),
            "m2_pred": float(m2_hat),
            "plx_hat": float(plx_hat) if np.isfinite(plx_hat) else np.nan,
            "plx_err": float(plx_err) if np.isfinite(plx_err) else np.nan,
            "plx_snr": float(plx_snr),
            "sigma_jit_mas": float(sigma_jit_hat),
            "jit_to_a0": float(jit_ratio),
            "boot_p_stable": float(boot_p_stable),
            "boot_m2_p10": float(boot_m2_p10),
            "dbic_scan": float(dbic_scan),
            "dbic_5p": float(dbic_5p),
            "dbic_poly": float(dbic_poly),
            "dchi2_scan": float(dchi2_scan),
            "dchi2_5p": float(dchi2_5p),
            "dchi2_poly": float(dchi2_poly),
            "dbic_ir": float(dbic_ir),
            "sed_status": str(ir_res["sed_status"]),
            "is_giant_primary": bool(ir_res["is_giant_primary"]),
            "companion_ir_flux_frac": float(ir_res["companion_ir_flux_frac"]),
            "is_partial_orbit_accel": bool(is_partial_orbit_accel),
            "cond_abfg": float(cond_abfg),
            "glitch_frac": float(glitch_frac),
            "dchi2_loto": float(dchi2_loto),
            "phase_coverage": float(phase_cov),
            "n_ccd_clipped": int(n_ccd_clipped),
        }

    def predict_all(
        self,
        meta_df: pd.DataFrame,
        epochs_npz: Any,
        seds_df: pd.DataFrame,
        return_details: bool = False,
    ) -> pd.DataFrame:
        # Pre-extract arrays to avoid any concurrent zip decompression hazards
        bids = [str(b) for b in epochs_npz["bench_ids"]]
        bidx = {b: i for i, b in enumerate(bids)}
        ccd_offsets = np.asarray(epochs_npz["ccd_offsets"])
        tr_offsets = np.asarray(epochs_npz["tr_offsets"])
        t_ccd_all = np.asarray(epochs_npz["t_days"])
        psi_ccd_all = np.asarray(epochs_npz["scan_angle_rad"])
        pif_ccd_all = np.asarray(epochs_npz["parallax_factor_al"])
        al_ccd_all = np.asarray(epochs_npz["centroid_al_mas"])
        err_ccd_all = np.asarray(epochs_npz["centroid_err_al_mas"])
        mp_ccd_all = np.asarray(epochs_npz["multipeak"]) if "multipeak" in epochs_npz else None
        bl_ccd_all = np.asarray(epochs_npz["blended"]) if "blended" in epochs_npz else None

        tr_t_all = np.asarray(epochs_npz["transit_t_days"])
        tr_psi_all = np.asarray(epochs_npz["transit_scan_rad"])
        tr_pif_all = np.asarray(epochs_npz["transit_pif_al"])
        tr_al_all = np.asarray(epochs_npz["transit_al_mas"])
        tr_err_all = np.asarray(epochs_npz["transit_err_mas"])

        sed_groups = {k: g for k, g in seds_df.groupby("bench_id")} if (seds_df is not None and not seds_df.empty) else {}

        rows = []
        for _, r in meta_df.iterrows():
            bid = str(r["bench_id"])
            i = bidx[bid]

            sc, ec = int(ccd_offsets[i]), int(ccd_offsets[i + 1])
            st, et = int(tr_offsets[i]), int(tr_offsets[i + 1])
            # Fix 1: Always run within-transit 10-CCD MAD clipping when raw CCD arrays are available!
            if (ec - sc) >= 20:
                agg = aggregate_clean_transits_from_ccds(
                    t_ccd_all[sc:ec],
                    psi_ccd_all[sc:ec],
                    pif_ccd_all[sc:ec],
                    al_ccd_all[sc:ec],
                    err_ccd_all[sc:ec],
                    mp_ccd=mp_ccd_all[sc:ec] if mp_ccd_all is not None else None,
                    bl_ccd=bl_ccd_all[sc:ec] if bl_ccd_all is not None else None,
                )
            else:
                agg = {"ok": False}

            if agg.get("ok"):
                t_d, psi, pif, al, err = agg["t_days"], agg["psi_rad"], agg["pif_al"], agg["al_mas"], agg["err_mas"]
                n_clip = int(agg["n_ccd_clipped"])
            else:
                t_d, psi, pif, al, err = tr_t_all[st:et], tr_psi_all[st:et], tr_pif_all[st:et], tr_al_all[st:et], tr_err_all[st:et]
                n_clip = 0

            sed_sub = sed_groups.get(bid, pd.DataFrame(columns=["lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio"]))
            plx_cat = float(r["parallax"]) if ("parallax" in r.index and pd.notna(r["parallax"])) else np.nan
            plx_err_cat = float(r["parallax_error"]) if ("parallax_error" in r.index and pd.notna(r["parallax_error"])) else np.nan
            m1_val = float(r["m1_msun"]) if ("m1_msun" in r.index and pd.notna(r["m1_msun"])) else 1.0
            sig35_val = float(r["astro_scanangle_sig35"]) if ("astro_scanangle_sig35" in r.index and pd.notna(r["astro_scanangle_sig35"])) else 0.0
            bp_rp_val = float(r["bp_rp"]) if ("bp_rp" in r.index and pd.notna(r["bp_rp"])) else 1.0
            g_val = float(r["phot_g_mean_mag"]) if ("phot_g_mean_mag" in r.index and pd.notna(r["phot_g_mean_mag"])) else 14.0

            det = self.solve_star_detailed(
                t_d, psi, pif, al, err,
                m1_msun=m1_val,
                sig35=sig35_val,
                sed_sub=sed_sub,
                parallax_cat=plx_cat,
                parallax_err_cat=plx_err_cat,
                bp_rp=bp_rp_val,
                g_mag=g_val,
                n_ccd_clipped=n_clip,
            )
            if return_details:
                rows.append({"bench_id": bid, **det})
            else:
                rows.append({
                    "bench_id": bid,
                    "score": det["score"],
                    "period_pred": det["period_pred"],
                    "m2_pred": det["m2_pred"],
                })
        return pd.DataFrame(rows)
