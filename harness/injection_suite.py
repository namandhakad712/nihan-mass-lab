"""Synthetic eccentric/long-period dark-companion orbit injector on real Gaia DR4 single stars."""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from nihan_mass_lab.orbit_solver import DAYS_PER_YEAR, campbell_to_thiele_innes, solve_kepler_e


def inject_dark_companion_orbit(
    epoch_dict: Dict[str, Any],
    parallax_mas: float,
    m1_msun: float,
    period_d: float,
    ecc: float,
    m2_msun: float,
    inc_rad: float,
    omega_rad: float,
    Omega_rad: float,
    tp_days: float,
) -> Dict[str, Any]:
    """Inject a physically exact Keplerian photocenter wobble onto real Gaia DR4 CCD residuals.

    Preserves exact real timestamps, scan angles, parallax factors, CCD uncertainties,
    and transit flags.
    """
    p_yr = period_d / DAYS_PER_YEAR
    # Total semi-major axis in AU: a_tot^3 = (M1 + M2) * P_yr^2
    a_tot_au = ((m1_msun + m2_msun) * (p_yr**2)) ** (1.0 / 3.0)
    # Dark companion (q_F = 0): photocenter semi-major axis a0 = a_tot * M2 / (M1 + M2)
    a0_au = a_tot_au * (m2_msun / (m1_msun + m2_msun))
    a0_mas = a0_au * parallax_mas

    A, B, F, G = campbell_to_thiele_innes(a0_mas, inc_rad, omega_rad, Omega_rad)

    def _wobble(t_d: np.ndarray, psi: np.ndarray) -> np.ndarray:
        mean_anom = 2.0 * np.pi * (t_d - tp_days) / period_d
        e_anom = solve_kepler_e(mean_anom, ecc)
        x = np.cos(e_anom) - ecc
        y = math.sqrt(max(1e-8, 1.0 - ecc * ecc)) * np.sin(e_anom)
        X_orb = B * x + G * y
        Y_orb = A * x + F * y
        return X_orb * np.sin(psi) + Y_orb * np.cos(psi)

    out = dict(epoch_dict)
    w_ccd = _wobble(epoch_dict["t_days"], epoch_dict["scan_angle_rad"])
    w_tr = _wobble(epoch_dict["transit_t_days"], epoch_dict["transit_scan_rad"])

    out["centroid_al_mas"] = epoch_dict["centroid_al_mas"] + w_ccd
    out["transit_al_mas"] = epoch_dict["transit_al_mas"] + w_tr
    out["injected_a0_mas"] = float(a0_mas)
    return out


def sample_injection_parameters(rng: np.random.Generator, n: int) -> Dict[str, np.ndarray]:
    """Sample diverse eccentric (e in [0.55, 0.95]), long-period (P in [1000, 3500] d) dark orbits."""
    period_d = np.exp(rng.uniform(math.log(1000.0), math.log(3500.0), size=n))
    ecc = rng.uniform(0.55, 0.95, size=n)
    # Mix NS (1.4 - 2.3 Msun, 30%) and BH (3.5 - 15.0 Msun, 70%)
    is_bh = rng.random(n) >= 0.30
    m2_msun = np.where(
        is_bh,
        np.exp(rng.uniform(math.log(3.5), math.log(15.0), size=n)),
        rng.uniform(1.4, 2.3, size=n),
    )
    cos_i = rng.uniform(-0.92, 0.92, size=n)
    # Avoid edge-on exact 0 if needed, though Gaia astrometry measures all inclinations well
    inc_rad = np.arccos(cos_i)
    omega_rad = rng.uniform(0.0, 2.0 * np.pi, size=n)
    Omega_rad = rng.uniform(0.0, 2.0 * np.pi, size=n)
    tp_days = rng.uniform(-0.5 * period_d, 0.5 * period_d)
    return {
        "period_d": period_d,
        "ecc": ecc,
        "m2_msun": m2_msun,
        "inc_rad": inc_rad,
        "omega_rad": omega_rad,
        "Omega_rad": Omega_rad,
        "tp_days": tp_days,
    }
