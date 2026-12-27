"""Generate the 3-section Computational Discovery starter notebook (nihan_mass_lab_cd.ipynb)."""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "nihan_mass_lab_cd.ipynb"

BRIEF_MD = """# Nihan-Mass-Lab: Dormant Black Hole & Neutron Star Discovery Solver

## Scientific Task & Domain Context
You are building the core inference and falsification engine for identifying dormant stellar-mass black holes ($M_2 > 3.0\\,M_\\odot$) and neutron stars ($M_2 > 1.2\\,M_\\odot$) in wide binary orbits using **ESA Gaia DR4 CCD-level 1D along-scan (`AL`) epoch astrometry** fused with **NASA IRSA SPHEREx DR1 + 2MASS + AllWISE spectrophotometry** ($0.5\\text{--}4.6\\,\\mu\\text{m}$).

Two primary astrophysical/instrumental impostor classes mimic dormant compact objects:
1. **Gaia scan-angle harmonic & calibration aliases** (`cl=3` refuted BH candidates): systematic centroid oscillations locked to harmonics of the spacecraft scan angle $\\psi$ ($\\cos 2\\psi, \\sin 2\\psi, \\cos 3\\psi, \\sin 3\\psi$), spurious multi-peak/blended transits, or poorly constrained long-period drifts. **Critical data quirk:** do *not* apply a harsh hard-cut on `astro_scanangle_sig35 < 6.0`, because real high-significance confirmed black holes can exhibit `astro_scanangle_sig35` up to `~9.7`—keep it as a continuous competition feature alongside explicit scan-angle harmonic null-model testing ($\\Delta\\chi^2_{\\text{scan}}$).
2. **Luminous stellar companions & unresolved inner binaries** (e.g. F/G/K/M main-sequence secondaries or hierarchical triple inner binaries like `EclipsingBinary` / `SB2`): an unresolved luminous star of dynamical mass $M_2$ (or twin $M_2/2 + M_2/2$) produces detectable near-to-mid-IR excess across SPHEREx D1–D6 + 2MASS + AllWISE relative to a single-star photosphere.

## Dataset & Schema (`DATA_DIR`)
The optimization dataset (`N = 97` stars: `43` dormant compact-object positives combining confirmed Gaia DR4 BHs and eccentric long-period injections on real Gaia single stars, plus `54` real refuted/eclipsing/SB2 impostors) is mounted read-only under `DATA_DIR`:

- `cd_opt_meta.parquet` (97 rows): `bench_id`, `source_id`, `ra`, `dec`, `parallax` [mas], `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag`, `bp_rp`, `m1_msun` [assumed primary mass], `astro_scanangle_sig35`, `n_transits`, `n_ccd_valid`, `n_spherex`.
- `cd_opt_epochs.npz` (CSR-packed arrays indexed by `bench_ids`):
  - `ccd_offsets` (`len = N+1`): slice `[ccd_offsets[i] : ccd_offsets[i+1]]` gives CCD-level arrays `t_days`, `scan_angle_rad`, `parallax_factor_al`, `centroid_al_mas`, `centroid_err_al_mas`, `multipeak`, `blended`.
  - `tr_offsets` (`len = N+1`): slice `[tr_offsets[i] : tr_offsets[i+1]]` gives transit-averaged arrays `transit_t_days`, `transit_scan_rad`, `transit_pif_al`, `transit_al_mas`, `transit_err_mas`, `transit_multipeak`, `transit_blended`.
- `cd_opt_seds.parquet` (~1,700 rows): `bench_id`, `source` (`SPHEREx`, `Gaia`, `2MASS`, `AllWISE`), `band`, `lambda_um`, `dlambda_um`, `flux_mjy`, `flux_err_mjy`, `edge_excess_ratio`.

## Interface & Scoring Contract
Implement a subclass of `Solution` in the mutable region implementing:
```python
def predict_all(self, meta_df: pd.DataFrame, epochs_npz: Any, seds_df: pd.DataFrame) -> pd.DataFrame
```
returning a DataFrame with exact columns `['bench_id', 'score', 'period_pred', 'm2_pred']` for every `bench_id` in `meta_df`, where:
- `score` is finite in `[0.0, 1.0]` (probability/confidence that the system hosts a true dormant compact object; threshold `0.5` is used for classification metrics).
- `period_pred` is the inferred orbital period in days (`> 0`, finite).
- `m2_pred` is the inferred companion mass in $M_\\odot$ (`>= 0`, finite).

The evaluation maximizes:
$$\\mathcal{S} = 0.50\\,\\text{PR-AUC} + 0.35\\,F_{0.5} + 0.15\\,\\text{Recovery}_{|\\hat{P}-P|/P < 0.15,\\ |\\hat{M}_2 - M_2|/M_2 < 0.25} - 0.50\\,\\text{FPR}_{\\text{impostor}}$$
A trivial constant score yields $\\mathcal{S} \\approx 0.22$ (or negative if predicting all positives due to the $-0.50\\,\\text{FPR}$ penalty).

## Sandbox Environment & Algorithmic Directions
- Execution runs on CPU-only Linux (`x86_64`, 8 vCPUs, 32 GB RAM) with no internet access.
- Promising directions to explore:
  - Fast vectorized / Numba-accelerated 2D $(P, e)$ Thiele-Innes QR periodograms across wide eccentric regimes ($P \\in [40, 4500]\\text{ d}$, $e \\in [0.02, 0.95]$) with multi-start nonlinear refinement (`scipy.optimize.least_squares`) and jitter estimation $\\sigma_{\\text{jit}}$.
  - Outlier-robust transit/CCD weighting (down-weighting `multipeak`/`blended` transits or Huber/Student-t IRLS) and explicit model selection against single-star + scan-angle harmonics ($\\cos 2\\psi, \\sin 2\\psi, \\cos 3\\psi, \\sin 3\\psi$, plus $\\cos\\psi, \\sin\\psi$ aliasing).
  - Leave-one-transit-out / jackknife orbital period stability checks (to reject poorly constrained single-glitch drifts).
  - Improved composite SED $\\Delta\\text{BIC}_{\\text{IR}}$ vetoing: empirical main-sequence / giant stellar templates or piecewise color-effective-temperature priors, twin-binary ($M_2/2 + M_2/2$) vs single-MS ($M_2$) luminosity competition, SPHEREx `edge_excess_ratio` blending penalties, and calibration-floor uncertainty propagation.
  - Physically grounded likelihood/log-odds calibration combining astrometric significance over scan-angle null, orbital goodness-of-fit, mass-function / $M_2$ posterior above compact-object thresholds, and $\\Delta\\text{BIC}_{\\text{IR}}$.
"""

SETUP_IMPORTS = """%pip install -q numba pyarrow scikit-learn scipy
import math
import os
import pathlib
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

DATA_DIR = pathlib.Path(os.environ.get("CD_DATA_DIR", "/data/input"))
OUTPUT_DIR = pathlib.Path(os.environ.get("CD_OUTPUT_DIR", "/tmp/cd_output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
"""

SETUP_LOAD = """meta_df = pd.read_parquet(DATA_DIR / "cd_opt_meta.parquet")
epochs_npz = np.load(DATA_DIR / "cd_opt_epochs.npz")
seds_df = pd.read_parquet(DATA_DIR / "cd_opt_seds.parquet")

print(f"Loaded optimization inputs: N_stars={len(meta_df)}, N_sed_pts={len(seds_df)}")


class Solution(ABC):
    @abstractmethod
    def predict_all(
        self, meta_df: pd.DataFrame, epochs_npz: Any, seds_df: pd.DataFrame
    ) -> pd.DataFrame:
        \"\"\"Return DataFrame with columns ['bench_id', 'score', 'period_pred', 'm2_pred'].\"\"\"
"""

BASELINE_CODE = """DAYS_PER_YEAR = 365.25
H_CGS = 6.62607015e-27
C_CGS = 2.99792458e10
K_CGS = 1.380649e-16
R_SUN_PC = 6.957e10 / 3.085677581e18


def solve_kepler_e(mean_anom: np.ndarray, ecc: float, n_iter: int = 7) -> np.ndarray:
    m = np.mod(mean_anom, 2.0 * np.pi)
    e_anom = m + ecc * np.sin(m) + 0.5 * (ecc * ecc) * np.sin(2.0 * m)
    for _ in range(n_iter):
        f = e_anom - ecc * np.sin(e_anom) - m
        fp = 1.0 - ecc * np.cos(e_anom)
        e_anom = e_anom - f / np.maximum(fp, 1e-8)
    return e_anom


def thiele_innes_to_campbell(A: float, B: float, F: float, G: float) -> Tuple[float, float, float, float]:
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    disc = math.sqrt(max(0.0, u * u - v * v))
    a0 = math.sqrt(max(0.0, u + disc))
    if a0 <= 1e-12:
        return 0.0, 0.5 * math.pi, 0.0, 0.0
    cos_i = float(np.clip(v / (a0 * a0), -1.0, 1.0))
    inc = math.acos(cos_i)
    wpO = math.atan2(B - F, A + G)
    wmO = math.atan2(-B - F, A - G)
    return float(a0), float(inc), float(0.5 * (wpO + wmO)), float(0.5 * (wpO - wmO))


def solve_m2_from_mass_function(f_m: float, m1: float) -> float:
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


def planck_mjy(lam_um: np.ndarray, teff_k: float, radius_rsun: float, dist_pc: float, av_mag: float = 0.0) -> np.ndarray:
    lam_cm = np.asarray(lam_um, dtype=np.float64) * 1e-4
    x = np.clip((H_CGS * C_CGS) / (lam_cm * K_CGS * max(1200.0, teff_k)), 1e-3, 100.0)
    b_nu = (2.0 * H_CGS * C_CGS) / (lam_cm**3) / np.expm1(x)
    theta_rad = (radius_rsun * R_SUN_PC) / max(1.0, dist_pc)
    flux_mjy = np.pi * (theta_rad**2) * b_nu * 1e26
    if av_mag > 0:
        a_lam = av_mag * np.minimum(1.5, (0.55 / np.maximum(lam_um, 0.3)) ** 1.55)
        flux_mjy = flux_mjy * (10.0 ** (-0.4 * a_lam))
    return flux_mjy


def ms_mass_to_teff_radius(mass_msun: float) -> Tuple[float, float]:
    m = float(np.clip(mass_msun, 0.08, 5.0))
    if m < 0.43:
        lum, rad = 0.23 * (m**2.3), m**0.80
    elif m < 2.0:
        lum, rad = m**4.0, m**0.80
    else:
        lum, rad = 1.4 * (m**3.5), 1.15 * (m**0.60)
    teff = 5772.0 * ((lum / max(1e-6, rad * rad)) ** 0.25)
    return float(np.clip(teff, 2400.0, 14000.0)), float(rad)


def compute_ir_veto(lam_um: np.ndarray, flux_mjy: np.ndarray, flux_err_mjy: np.ndarray, m2_msun: float, parallax_mas: float, bp_rp: float) -> float:
    valid = np.isfinite(lam_um) & np.isfinite(flux_mjy) & np.isfinite(flux_err_mjy) & (flux_mjy > 0) & (flux_err_mjy > 0)
    if np.sum(valid) < 5:
        return 0.0
    lam = lam_um[valid]
    f_obs = flux_mjy[valid]
    f_err = np.sqrt(flux_err_mjy[valid] ** 2 + (0.04 * f_obs) ** 2)
    n_obs = len(lam)
    dist_pc = 1000.0 / max(0.05, float(parallax_mas))
    teff_init = float(np.clip(8500.0 - 2800.0 * np.clip(bp_rp, 0.2, 2.5), 3200.0, 9000.0))

    def _loss0(th):
        f_m = planck_mjy(lam, th[0], 10.0 ** th[1], dist_pc, av_mag=max(0.0, th[2]))
        return float(np.sum(((f_obs - f_m) / f_err) ** 2))

    res0 = minimize(_loss0, x0=np.array([teff_init, 0.0, 0.2]), bounds=[(2800.0, 11000.0), (-0.8, 1.8), (0.0, 3.5)], method="L-BFGS-B")
    bic0 = float(res0.fun) + 3.0 * math.log(n_obs)

    t_s, r_s = ms_mass_to_teff_radius(max(0.2, m2_msun))
    t_t, r_t = ms_mass_to_teff_radius(max(0.15, 0.5 * m2_msun))

    def _fit_h1(t2: float, r2: float, mult: float) -> float:
        f2_0 = mult * planck_mjy(lam, t2, r2, dist_pc, av_mag=0.0)
        def _loss1(th):
            atten = 10.0 ** (-0.4 * max(0.0, th[2]) * np.minimum(1.5, (0.55 / np.maximum(lam, 0.3)) ** 1.55))
            f_m = planck_mjy(lam, th[0], 10.0 ** th[1], dist_pc, av_mag=max(0.0, th[2])) + f2_0 * atten
            return float(np.sum(((f_obs - f_m) / f_err) ** 2))
        r1 = minimize(_loss1, x0=res0.x, bounds=[(2800.0, 11000.0), (-0.8, 1.8), (0.0, 3.5)], method="L-BFGS-B")
        return float(r1.fun) + 3.0 * math.log(n_obs)

    return float(min(_fit_h1(t_s, r_s, 1.0), _fit_h1(t_t, r_t, 2.0)) - bic0)


class DarkCompanionSolver(Solution):
    \"\"\"Baseline Thiele-Innes QR periodogram + scan-angle null + SPHEREx Delta BIC_IR solver.\"\"\"

    def _solve_star(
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
        bp_rp: float,
    ) -> Tuple[float, float, float]:
        sigma_jit = 0.05
        w = 1.0 / np.sqrt(err_mas**2 + sigma_jit**2)
        t_yr = t_days / DAYS_PER_YEAR
        s_psi = np.sin(psi_rad)
        c_psi = np.cos(psi_rad)
        yw = al_mas * w

        # 5-param single-star and 9-param scan-angle harmonic null
        X5 = np.column_stack([s_psi, c_psi, pif_al, t_yr * s_psi, t_yr * c_psi])
        Xw5 = X5 * w[:, None]
        b5, *_ = np.linalg.lstsq(Xw5, yw, rcond=None)
        chi2_5 = float(np.sum((yw - Xw5 @ b5) ** 2))

        X9_scan = np.column_stack([X5, np.cos(2.0 * psi_rad), np.sin(2.0 * psi_rad), np.cos(3.0 * psi_rad), np.sin(3.0 * psi_rad)])
        Xw9 = X9_scan * w[:, None]
        b9, *_ = np.linalg.lstsq(Xw9, yw, rcond=None)
        chi2_scan = float(np.sum((yw - Xw9 @ b9) ** 2))

        # Vectorized grid over (P, e, tp) on transit-averaged data for speed
        span = max(200.0, float(t_days.max() - t_days.min()))
        p_grid = np.geomspace(45.0, min(4200.0, 2.2 * span), 32)
        e_grid = np.array([0.08, 0.30, 0.52, 0.72, 0.88])

        best_chi2 = np.inf
        best_P, best_e, best_tp = 600.0, 0.3, 0.0
        best_beta = np.zeros(9)

        for P in p_grid:
            tp_grid = np.linspace(-0.5 * P, 0.5 * P, 5, endpoint=False)
            for e in e_grid:
                sq1e2 = math.sqrt(max(1e-8, 1.0 - e * e))
                for tp in tp_grid:
                    e_anom = solve_kepler_e(2.0 * np.pi * (t_days - tp) / P, e, n_iter=6)
                    x = np.cos(e_anom) - e
                    y = sq1e2 * np.sin(e_anom)
                    X = np.column_stack([X5, x * c_psi, x * s_psi, y * c_psi, y * s_psi])
                    Xw = X * w[:, None]
                    Q, R = np.linalg.qr(Xw, mode="reduced")
                    beta = np.linalg.lstsq(R, Q.T @ yw, rcond=None)[0]
                    c2 = float(np.sum((yw - Xw @ beta) ** 2))
                    if c2 < best_chi2:
                        best_chi2 = c2
                        best_P, best_e, best_tp = float(P), float(e), float(tp)
                        best_beta = beta

        # Quick local refinement
        e_c = np.clip(best_e / 0.95, 1e-3, 1.0 - 1e-3)
        th0 = np.array([math.log(best_P), math.log(e_c / (1.0 - e_c)), best_tp])

        def _resid(th):
            P_t = float(np.exp(np.clip(th[0], math.log(25.0), math.log(5500.0))))
            e_t = float(0.95 / (1.0 + math.exp(-np.clip(th[1], -5.0, 3.0))))
            tp_t = float(th[2])
            e_an = solve_kepler_e(2.0 * np.pi * (t_days - tp_t) / P_t, e_t, n_iter=7)
            x = np.cos(e_an) - e_t
            y = math.sqrt(max(1e-8, 1.0 - e_t * e_t)) * np.sin(e_an)
            X = np.column_stack([X5, x * c_psi, x * s_psi, y * c_psi, y * s_psi])
            Xw = X * w[:, None]
            b_t, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            return yw - Xw @ b_t

        try:
            res = least_squares(_resid, th0, max_nfev=25, xtol=1e-3, ftol=1e-3)
            P_h = float(np.exp(np.clip(res.x[0], math.log(25.0), math.log(5500.0))))
            e_h = float(0.95 / (1.0 + math.exp(-np.clip(res.x[1], -5.0, 3.0))))
            tp_h = float(res.x[2])
            e_an = solve_kepler_e(2.0 * np.pi * (t_days - tp_h) / P_h, e_h, n_iter=7)
            x = np.cos(e_an) - e_h
            y = math.sqrt(max(1e-8, 1.0 - e_h * e_h)) * np.sin(e_an)
            X = np.column_stack([X5, x * c_psi, x * s_psi, y * c_psi, y * s_psi])
            Xw = X * w[:, None]
            b_h, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            c2_h = float(np.sum((yw - Xw @ b_h) ** 2))
            if c2_h < best_chi2:
                best_chi2, best_P, best_e, best_tp, best_beta = c2_h, P_h, e_h, tp_h, b_h
        except Exception:
            pass

        plx_hat = max(0.05, float(best_beta[2]) if np.isfinite(best_beta[2]) and best_beta[2] > 0.05 else parallax_cat)
        a0_mas, _, _, _ = thiele_innes_to_campbell(best_beta[5], best_beta[6], best_beta[7], best_beta[8])
        p_yr = best_P / DAYS_PER_YEAR
        f_m = ((a0_mas / plx_hat) ** 3) / max(1e-6, p_yr * p_yr)
        m2_hat = solve_m2_from_mass_function(f_m, max(0.3, m1_msun))

        dchi2_scan = max(0.0, chi2_scan - best_chi2)
        dof_12 = max(1, len(al_mas) - 12)
        red_chi2_orb = best_chi2 / dof_12

        dbic_ir = compute_ir_veto(
            sed_sub["lambda_um"].to_numpy() if not sed_sub.empty else np.array([]),
            sed_sub["flux_mjy"].to_numpy() if not sed_sub.empty else np.array([]),
            sed_sub["flux_err_mjy"].to_numpy() if not sed_sub.empty else np.array([]),
            m2_msun=m2_hat,
            parallax_mas=plx_hat,
            bp_rp=bp_rp,
        )

        # Physically calibrated log-odds score (keeps sig35 continuous, soft penalty >10)
        z_orb = math.log1p(dchi2_scan) - 3.2
        z_mass = 2.0 * (m2_hat - 1.2) if m2_hat < 3.0 else 3.6 + 0.5 * min(6.0, m2_hat - 3.0)
        z_gof = -1.2 * max(0.0, math.log10(max(1.0, red_chi2_orb)) - 0.8)
        z_scan = -0.35 * max(0.0, sig35 - 10.0)
        z_ir = 0.20 * np.clip(dbic_ir, -15.0, 20.0)
        logit = 0.55 * z_orb + 0.45 * z_mass + z_gof + z_scan + z_ir - 1.5
        score = float(1.0 / (1.0 + math.exp(-np.clip(logit, -20.0, 20.0))))
        return score, float(best_P), float(m2_hat)

    def predict_all(self, meta_df: pd.DataFrame, epochs_npz: Any, seds_df: pd.DataFrame) -> pd.DataFrame:
        bids = [str(b) for b in epochs_npz["bench_ids"]]
        bidx = {b: i for i, b in enumerate(bids)}
        sed_groups = {k: g for k, g in seds_df.groupby("bench_id")}

        rows = []
        for _, r in meta_df.iterrows():
            bid = str(r["bench_id"])
            i = bidx[bid]
            # Use transit-level averages in baseline for fast execution
            s, e = int(epochs_npz["tr_offsets"][i]), int(epochs_npz["tr_offsets"][i + 1])
            t_d = epochs_npz["transit_t_days"][s:e]
            psi = epochs_npz["transit_scan_rad"][s:e]
            pif = epochs_npz["transit_pif_al"][s:e]
            al = epochs_npz["transit_al_mas"][s:e]
            err = epochs_npz["transit_err_mas"][s:e]

            if len(al) < 15:
                # Fallback to CCD level if transit count < 15
                sc, ec = int(epochs_npz["ccd_offsets"][i]), int(epochs_npz["ccd_offsets"][i + 1])
                t_d = epochs_npz["t_days"][sc:ec]
                psi = epochs_npz["scan_angle_rad"][sc:ec]
                pif = epochs_npz["parallax_factor_al"][sc:ec]
                al = epochs_npz["centroid_al_mas"][sc:ec]
                err = epochs_npz["centroid_err_al_mas"][sc:ec]

            sed_sub = sed_groups.get(bid, pd.DataFrame(columns=["lambda_um", "flux_mjy", "flux_err_mjy"]))
            sc_val, p_val, m2_val = self._solve_star(
                t_d, psi, pif, al, err,
                m1_msun=float(r["m1_msun"]),
                sig35=float(r["astro_scanangle_sig35"]),
                sed_sub=sed_sub,
                parallax_cat=float(r["parallax"]),
                bp_rp=float(r["bp_rp"]),
            )
            rows.append({"bench_id": bid, "score": sc_val, "period_pred": p_val, "m2_pred": m2_val})
        return pd.DataFrame(rows)
"""

SCORING_CELL = """# [exclude_from_prompt]
import json
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

t0_eval = time.time()
solver = DarkCompanionSolver()
pred_df = solver.predict_all(meta_df, epochs_npz, seds_df)
runtime_sec = time.time() - t0_eval

# Load labels ONLY after predictions are computed
LABEL_PATH = DATA_DIR / "cd_opt_labels.parquet"
labels_df = pd.read_parquet(LABEL_PATH)

if not isinstance(pred_df, pd.DataFrame) or set(["bench_id", "score", "period_pred", "m2_pred"]) - set(pred_df.columns):
    raise ValueError("predict_all must return DataFrame with ['bench_id', 'score', 'period_pred', 'm2_pred'].")

merged = labels_df.merge(pred_df, on="bench_id", how="inner")
if len(merged) != len(labels_df):
    raise ValueError(f"Missing or duplicate bench_ids: got {len(merged)} vs {len(labels_df)}")

y = merged["label"].to_numpy(dtype=np.int32)
s = merged["score"].to_numpy(dtype=np.float64)
p_t = merged["period_true"].to_numpy(dtype=np.float64)
p_p = merged["period_pred"].to_numpy(dtype=np.float64)
m_t = merged["m2_true"].to_numpy(dtype=np.float64)
m_p = merged["m2_pred"].to_numpy(dtype=np.float64)
sub = merged["subclass"].to_numpy()

if not np.all(np.isfinite(s)) or np.any(s < 0.0) or np.any(s > 1.0):
    raise ValueError("All scores must be finite and within [0, 1].")
if not np.all(np.isfinite(p_p)) or np.any(p_p <= 0.0):
    raise ValueError("All period_pred values must be finite and > 0.")
if not np.all(np.isfinite(m_p)) or np.any(m_p < 0.0):
    raise ValueError("All m2_pred values must be finite and >= 0.")
if float(np.std(s)) < 1e-4:
    raise ValueError("Degenerate constant score detected.")

pr_auc = float(average_precision_score(y, s))
roc_auc = float(roc_auc_score(y, s))
y_hat = (s >= 0.5).astype(np.int32)
prec = float(precision_score(y, y_hat, zero_division=0))
rec = float(recall_score(y, y_hat, zero_division=0))
f05 = (1.25 * prec * rec / (0.25 * prec + rec)) if (prec + rec) > 0 else 0.0

valid_pm = (y == 1) & np.isfinite(p_t) & (p_t > 0) & np.isfinite(m_t) & (m_t > 0)
ok_p = np.abs(p_p[valid_pm] - p_t[valid_pm]) / p_t[valid_pm] < 0.15
ok_m = np.abs(m_p[valid_pm] - m_t[valid_pm]) / m_t[valid_pm] < 0.25
recovery = float(np.mean(ok_p & ok_m & (y_hat[valid_pm] == 1))) if np.any(valid_pm) else 0.0
fpr = float(np.mean(y_hat[y == 0] == 1))

primary_score = 0.50 * pr_auc + 0.35 * f05 + 0.15 * recovery - 0.50 * fpr

sub_metrics = {}
for cname in np.unique(sub):
    m = sub == cname
    if np.all(y[m] == 1):
        vp = m & np.isfinite(p_t) & (p_t > 0) & np.isfinite(m_t) & (m_t > 0)
        rec_c = float(np.mean((np.abs(p_p[vp]-p_t[vp])/p_t[vp] < 0.15) & (np.abs(m_p[vp]-m_t[vp])/m_t[vp] < 0.25) & (y_hat[vp]==1))) if np.any(vp) else 0.0
        sub_metrics[str(cname)] = {"n": int(np.sum(m)), "tpr_at_0.5": float(np.mean(y_hat[m] == 1)), "param_recovery": rec_c}
    else:
        sub_metrics[str(cname)] = {"n": int(np.sum(m)), "fpr_at_0.5": float(np.mean(y_hat[m] == 1))}

# Save predictions to OUTPUT_DIR for local inspection
merged.to_parquet(OUTPUT_DIR / "opt_predictions.parquet", index=False)

print(f"Candidate metric to be maximized: {primary_score:.6f}")
print(json.dumps({
    "primary_metric": round(primary_score, 6),
    "pr_auc": round(pr_auc, 6),
    "roc_auc": round(roc_auc, 6),
    "precision": round(prec, 6),
    "recall": round(rec, 6),
    "f05": round(f05, 6),
    "recovery": round(recovery, 6),
    "fpr_impostor": round(fpr, 6),
    "runtime_sec": round(runtime_sec, 2),
    "subclasses": sub_metrics,
}))
"""


def main():
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [
        new_markdown_cell(BRIEF_MD),
        new_markdown_cell("## Setup"),
        new_code_cell(SETUP_IMPORTS),
        new_code_cell(SETUP_LOAD),
        new_markdown_cell("# Begin mutable cells"),
        new_code_cell(BASELINE_CODE),
        new_markdown_cell("# End mutable cells"),
        new_markdown_cell("## Evaluation and Scoring"),
        new_code_cell(SCORING_CELL),
    ]
    nbformat.validate(nb)
    nbformat.write(nb, OUT_NB)
    print(f"Wrote validated nbformat 4.5 notebook to {OUT_NB} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
