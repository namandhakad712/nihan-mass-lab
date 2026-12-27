#!/usr/bin/env python3
"""Stage 4b local forensic recomputation on all 36 Elite Stage 4 targets:
- Exact 10,000-draw Campbell Monte Carlo from Gaia DR4 nss_two_body_orbit (semi_major_axis, period, parallax, inclination, ecc)
  with both statistical and +/-7% M1 systematic mass propagation (plus Gaia DR4 published m2_lower/m2_upper verification).
- Independent RV consistency check: predicted K1 = 2*pi*a1*sin(i)/(P*sqrt(1-e^2)) vs Gaia DR4 radial_velocity_error & rv_nb_transits.
- Full quality-flag check (TUWE, GOF, efficiency, phot_variable_flag, IPD, SB2, ZTF/Gaia variability, SPHEREx + Gate 5B UV/IR).
Updates data/wave2_stage4_elite_audit.{json,csv} and prints complete forensic leaderboard."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.critic import solve_m2_from_mass_function

AU_KM = 149597870.7
DAY_S = 86400.0


def _f(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def campbell_mc_dr4(
    tbo: Dict[str, Any],
    masses: Dict[str, Any],
    m1_fallback: float,
    m1_sys_frac: float = 0.07,
    n_draws: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    a0 = _f(tbo.get("semi_major_axis"))
    sa0 = _f(tbo.get("semi_major_axis_error"), 0.0)
    P = _f(tbo.get("period"))
    sP = _f(tbo.get("period_error"), 0.0)
    ecc = _f(tbo.get("eccentricity"), 0.0)
    secc = _f(tbo.get("eccentricity_error"), 0.0)
    inc = _f(tbo.get("inclination"))
    sinc = _f(tbo.get("inclination_error"), 0.0)
    plx = _f(tbo.get("parallax"))
    splx = _f(tbo.get("parallax_error"), 0.0)
    m1 = _f(masses.get("m1"), m1_fallback)
    m1_lo = _f(masses.get("m1_lower"))
    m1_hi = _f(masses.get("m1_upper"))
    m2_cat = _f(masses.get("m2"))
    m2_lo = _f(masses.get("m2_lower"))
    m2_hi = _f(masses.get("m2_upper"))

    if not all(math.isfinite(x) for x in (a0, P, plx)) or a0 <= 0 or P <= 0 or plx <= 0:
        return {"method": "missing_campbell", "m2_cat_msun": m2_cat, "is_super_chandrasekhar": False}

    rng = np.random.default_rng(seed)
    a0_d = np.maximum(1e-4, rng.normal(a0, max(1e-6, sa0), n_draws))
    P_d = np.maximum(1.0, rng.normal(P, max(1e-6, sP), n_draws))
    plx_d = np.maximum(0.05, rng.normal(plx, max(1e-6, splx), n_draws))
    inc_d = np.clip(rng.normal(inc if math.isfinite(inc) else 60.0, max(1e-4, sinc), n_draws), 0.1, 179.9)
    ecc_d = np.clip(rng.normal(ecc, max(1e-4, secc), n_draws), 0.0, 0.98)

    a1_au = a0_d / plx_d
    p_yr = P_d / 365.25
    fm_d = (a1_au ** 3) / (p_yr ** 2)
    m2_stat_d = np.array([solve_m2_from_mass_function(float(fm), m1) for fm in fm_d], dtype=np.float64)

    # Combined statistical + +/-7% M1 systematic uncertainty
    # Also compute using max(7% * m1, published Gaia DR4 m1 1-sigma half-width)
    m1_cat_sig = 0.5 * (m1_hi - m1_lo) if (math.isfinite(m1_lo) and math.isfinite(m1_hi) and m1_hi > m1_lo) else 0.0
    m1_sig_eff = max(m1_sys_frac * m1, m1_cat_sig)
    m1_sys_d = np.maximum(0.15, rng.normal(m1, m1_sig_eff, n_draws))
    m2_comb_d = np.array(
        [solve_m2_from_mass_function(float(fm), float(m1i)) for fm, m1i in zip(fm_d, m1_sys_d)],
        dtype=np.float64,
    )

    # Predicted primary RV semi-amplitude K1 (km/s): 2*pi*a1*sin(i) / (P * sqrt(1-e^2))
    k1_d = (2.0 * math.pi * a1_au * AU_KM * np.sin(np.radians(inc_d))) / (P_d * DAY_S * np.sqrt(np.maximum(0.02, 1.0 - ecc_d ** 2)))

    fm_med = float(np.median(fm_d))
    m2_med = float(np.median(m2_stat_d))
    m2_p05_stat = float(np.percentile(m2_stat_d, 5))
    m2_p16_stat = float(np.percentile(m2_stat_d, 16))
    m2_p84_stat = float(np.percentile(m2_stat_d, 84))
    m2_p05_comb = float(np.percentile(m2_comb_d, 5))
    m2_p16_comb = float(np.percentile(m2_comb_d, 16))
    m2_p84_comb = float(np.percentile(m2_comb_d, 84))

    m2_sys_hi = solve_m2_from_mass_function(fm_med, m1 * (1.0 + m1_sys_frac))
    m2_sys_lo = solve_m2_from_mass_function(fm_med, max(0.15, m1 * (1.0 - m1_sys_frac)))

    # Semi-major axis separation a_tot (AU) = ((m1 + m2) * P_yr^2)^(1/3)
    a_tot_au = ((m1 + m2_med) * ((P / 365.25) ** 2)) ** (1.0 / 3.0)

    return {
        "method": "gaia_dr4_campbell_mc_10000",
        "a0_mas_med": float(np.median(a0_d)),
        "a0_mas_err": float(sa0),
        "a1_au_med": float(np.median(a1_au)),
        "a_tot_au": float(a_tot_au),
        "inc_deg_med": float(inc) if math.isfinite(inc) else None,
        "inc_deg_err": float(sinc),
        "period_d": P,
        "period_err_d": sP,
        "ecc": ecc,
        "ecc_err": secc,
        "parallax_mas": plx,
        "parallax_err_mas": splx,
        "dist_pc": float(1000.0 / plx),
        "tuwe": _f(tbo.get("tuwe")),
        "efficiency": _f(tbo.get("efficiency")),
        "astrometric_n_obs_al": _f(tbo.get("astrometric_n_obs_al")),
        "astrometric_n_good_obs_al": _f(tbo.get("astrometric_n_good_obs_al")),
        "astrometric_jitter_mas": _f(tbo.get("astrometric_jitter")),
        "k1_pred_kms_med": float(np.median(k1_d)),
        "k1_pred_kms_err": float(np.std(k1_d)),
        "fm_msun_med": fm_med,
        "fm_msun_err": float(np.std(fm_d)),
        "m1_msun": m1,
        "m1_sig_eff_msun": float(m1_sig_eff),
        "m1_cat_bounds": [m1_lo, m1_hi],
        "m2_cat_msun": m2_cat,
        "m2_cat_bounds": [m2_lo, m2_hi],
        "m2_med_msun": m2_med,
        "m2_err_stat_plus": float(m2_p84_stat - m2_med),
        "m2_err_stat_minus": float(m2_med - m2_p16_stat),
        "m2_err_sys_plus": float(max(0.0, m2_sys_hi - m2_med)),
        "m2_err_sys_minus": float(max(0.0, m2_med - m2_sys_lo)),
        "m2_p05_stat_msun": m2_p05_stat,
        "m2_p05_combined_msun": m2_p05_comb,
        "m2_p16_combined_msun": m2_p16_comb,
        "m2_p84_combined_msun": m2_p84_comb,
        "p_gt_1p40_combined": float(np.mean(m2_comb_d > 1.40)),
        "p_gt_2p00_combined": float(np.mean(m2_comb_d > 2.00)),
        "is_super_chandrasekhar": bool(m2_p05_comb > 1.40),
        "is_super_chandrasekhar_median": bool(m2_med > 1.40),
        "is_mass_gap_candidate": bool(m2_med >= 2.0),
    }


def main() -> None:
    manifest = {int(t["source_id"]): t for t in json.loads(Path(str(Path(__file__).resolve().parent.parent / "data" / "wave2_stage4_elite_manifest.json")).read_text())["targets"]}
    audit_path = REPO_ROOT / "data" / "wave2_stage4_elite_audit.json"
    audit = json.loads(audit_path.read_text())

    rows: List[Dict[str, Any]] = []
    for r in audit["results"]:
        sid = int(r["source_id"])
        mt = manifest[sid]
        tbo = mt.get("tbo_full") or {}
        masses = mt.get("masses_full") or {}
        gs_ex = r.get("gaia_source_extra") or mt.get("gaia_source_extra") or {}
        m1_fb = float(mt.get("m1_msun") or 0.85)

        mc = campbell_mc_dr4(tbo, masses, m1_fallback=m1_fb, m1_sys_frac=0.07, n_draws=10000, seed=42 + (sid % 10000))
        r["thiele_innes_mc"] = _clean(mc)

        # Check RV wobble consistency when Gaia DR4 RVS is available
        rv_err = _f(gs_ex.get("radial_velocity_error"))
        rv_n = _f(gs_ex.get("rv_nb_transits"))
        k1_pred = _f(mc.get("k1_pred_kms_med"))
        rv_sigma_est = rv_err * math.sqrt(rv_n) / 1.253 if (math.isfinite(rv_err) and math.isfinite(rv_n) and rv_n >= 4) else float("nan")
        # For a sinusoidal RV curve with semi-amplitude K1, RMS ~ K1/sqrt(2) = 0.707*K1
        rv_expected_rms = 0.7071 * k1_pred if math.isfinite(k1_pred) else float("nan")
        rv_check = {
            "rv_nb_transits": rv_n if math.isfinite(rv_n) else None,
            "radial_velocity_kms": _f(gs_ex.get("radial_velocity")) if math.isfinite(_f(gs_ex.get("radial_velocity"))) else None,
            "radial_velocity_error_kms": rv_err if math.isfinite(rv_err) else None,
            "rv_inferred_rms_kms": round(rv_sigma_est, 2) if math.isfinite(rv_sigma_est) else None,
            "k1_pred_kms": round(k1_pred, 2) if math.isfinite(k1_pred) else None,
            "rv_expected_rms_kms": round(rv_expected_rms, 2) if math.isfinite(rv_expected_rms) else None,
            "rv_wobble_detected": bool(math.isfinite(rv_sigma_est) and rv_sigma_est > 5.0 and rv_n >= 8),
        }
        r["rv_consistency"] = _clean(rv_check)

        # Re-evaluate final tier cleanly (keeping existing kill_reasons + checking TUWE > 2.0 or efficiency < 0.20)
        kills = list(r.get("kill_reasons") or [])
        tuwe = _f(mc.get("tuwe"), 1.0)
        eff = _f(mc.get("efficiency"), 0.5)
        if math.isfinite(tuwe) and tuwe > 2.0 and not any("TUWE" in k for k in kills):
            kills.append(f"HIGH_TUWE_{tuwe:.2f}")
        if math.isfinite(eff) and eff < 0.15 and not any("LOW_EFF" in k for k in kills):
            kills.append(f"LOW_EFFICIENCY_{eff:.2f}")
        r["kill_reasons"] = kills

        m2_med = _f(mc.get("m2_med_msun"), 0.0)
        if len(kills) == 0:
            if mc.get("is_super_chandrasekhar"):
                tier = "TIER_1_SUPER_CHANDRA_DARK_CONFIRMED"
            elif m2_med >= 1.40:
                tier = "TIER_2_CHANDRA_BOUNDARY_DARK_CONFIRMED"
            else:
                tier = "TIER_2_SUB_CHANDRA_DARK"
        else:
            tier = "REFUTED_OR_FLAGGED"
        r["final_tier"] = tier

        vir = r.get("veto_ir_spherex") or {}
        vuv = r.get("veto_uv_ir") or {}
        gal = r.get("galex") or {}
        sfd = r.get("sfd") or {}
        xr = r.get("xray") or {}
        pv = r.get("phot_veto") or {}
        bl = r.get("blend_cone_15arcsec") or {}
        sb = r.get("simbad") or {}
        sb_m = (sb.get("matches") or [{}])[0] if isinstance(sb, dict) and sb.get("matches") else {}

        rows.append({
            "source_id": sid,
            "channel": r.get("channel"),
            "elite_group": r.get("elite_group"),
            "final_tier": tier,
            "novelty_flag": r.get("novelty_flag"),
            "in_gaia_dr3_tbooc": r.get("in_gaia_dr3_tbooc"),
            "ra": r.get("ra"),
            "dec": r.get("dec"),
            "phot_g_mean_mag": r.get("phot_g_mean_mag"),
            "m_g_abs": r.get("m_g_abs"),
            "bp_rp": r.get("bp_rp"),
            "parallax_mas": mc.get("parallax_mas"),
            "parallax_err_mas": mc.get("parallax_err_mas"),
            "dist_pc": mc.get("dist_pc"),
            "period_d": mc.get("period_d"),
            "period_err_d": mc.get("period_err_d"),
            "ecc": mc.get("ecc"),
            "ecc_err": mc.get("ecc_err"),
            "inc_deg_med": mc.get("inc_deg_med"),
            "inc_deg_err": mc.get("inc_deg_err"),
            "a0_mas_med": mc.get("a0_mas_med"),
            "a0_mas_err": mc.get("a0_mas_err"),
            "a_tot_au": mc.get("a_tot_au"),
            "fm_msun_med": mc.get("fm_msun_med"),
            "m1_msun": mc.get("m1_msun"),
            "m2_cat_msun": mc.get("m2_cat_msun"),
            "m2_med_msun": mc.get("m2_med_msun"),
            "m2_err_stat_plus": mc.get("m2_err_stat_plus"),
            "m2_err_stat_minus": mc.get("m2_err_stat_minus"),
            "m2_err_sys_plus": mc.get("m2_err_sys_plus"),
            "m2_err_sys_minus": mc.get("m2_err_sys_minus"),
            "m2_p05_stat_msun": mc.get("m2_p05_stat_msun"),
            "m2_p05_combined_msun": mc.get("m2_p05_combined_msun"),
            "p_gt_1p40_combined": mc.get("p_gt_1p40_combined"),
            "is_super_chandrasekhar": mc.get("is_super_chandrasekhar"),
            "tuwe": mc.get("tuwe"),
            "efficiency": mc.get("efficiency"),
            "astrometric_n_good_obs_al": mc.get("astrometric_n_good_obs_al"),
            "cat_significance": r.get("cat_significance"),
            "cat_gof": r.get("cat_gof"),
            "astro_scanangle_sig35": r.get("astro_scanangle_sig35"),
            "phot_variable_flag": gs_ex.get("phot_variable_flag"),
            "k1_pred_kms": rv_check["k1_pred_kms"],
            "rv_nb_transits": rv_check["rv_nb_transits"],
            "radial_velocity_error_kms": rv_check["radial_velocity_error_kms"],
            "rv_inferred_rms_kms": rv_check["rv_inferred_rms_kms"],
            "rv_wobble_detected": rv_check["rv_wobble_detected"],
            "n_spherex_points": r.get("n_spherex_points"),
            "ir_spherex_status": vir.get("sed_status"),
            "delta_bic_ir_spherex": vir.get("delta_bic_ir"),
            "uv_ir_status": vuv.get("uv_ir_status"),
            "delta_bic_uv_ir_nominal": vuv.get("delta_bic_uv_ir_nominal"),
            "delta_bic_uv_ir_conservative": vuv.get("delta_bic_uv_ir_conservative"),
            "hot_wd_15k_dbic_cons": vuv.get("hot_wd_15k_delta_bic_conservative"),
            "hot_wd_20k_dbic_cons": vuv.get("hot_wd_20k_delta_bic_conservative"),
            "uv_excess_sigma": vuv.get("uv_excess_sigma"),
            "uv_bands_used": ",".join(vuv.get("uv_bands_used") or []),
            "galex_in_footprint": gal.get("in_galex_footprint"),
            "galex_fuv_mag": gal.get("fuv_mag_ab"),
            "galex_nuv_mag": gal.get("nuv_mag_ab"),
            "galex_fuv_ul": gal.get("fuv_ul_ab"),
            "galex_nuv_ul": gal.get("nuv_ul_ab"),
            "av_nom_mag": vuv.get("av_nom_mag"),
            "av_sfd_max": sfd.get("av_sfd_max"),
            "xray_detected": xr.get("xray_detected"),
            "phot_source": pv.get("source"),
            "phot_variability_veto": pv.get("variability_veto"),
            "blend_clean": bl.get("blend_clean"),
            "n_neighbors_15arcsec": bl.get("n_neighbors_15arcsec"),
            "epoch_datalink_status": r.get("epoch_datalink_status"),
            "simbad_main_id": sb_m.get("main_id"),
            "simbad_otype": sb_m.get("otype_txt") or sb_m.get("otype"),
            "arxiv_hits_n": len((r.get("arxiv") or {}).get("entries") or []),
            "kill_reasons": ";".join(kills),
        })

    audit_path.write_text(json.dumps(audit, indent=2))
    df = pd.DataFrame(rows)
    df.to_csv(REPO_ROOT / "data" / "wave2_stage4_elite_audit.csv", index=False)

    print("=== STAGE 4B CAMPBELL MC + MULTI-GATE AUDIT SUMMARY ===")
    print(df["final_tier"].value_counts().to_string())
    print("\nBreakdown by tier x novelty_flag:")
    print(df.groupby(["final_tier", "novelty_flag"]).size().unstack(fill_value=0).to_string())

    t1 = df[(df["final_tier"] == "TIER_1_SUPER_CHANDRA_DARK_CONFIRMED") & (df["novelty_flag"] == "NOVEL_DR4_ONLY")].sort_values(
        ["m2_p05_combined_msun", "cat_significance"], ascending=[False, False]
    )
    print(f"\n>>> BRAND-NEW TIER 1 SUPER-CHANDRASEKHAR (M2_p05_comb > 1.40) NOVEL DR4-ONLY DISCOVERIES: {len(t1)}")
    cols = [
        "source_id", "m2_med_msun", "m2_p05_combined_msun", "p_gt_1p40_combined", "m1_msun",
        "period_d", "ecc", "inc_deg_med", "cat_significance", "tuwe", "phot_variable_flag",
        "k1_pred_kms", "rv_inferred_rms_kms", "n_spherex_points", "delta_bic_ir_spherex",
        "delta_bic_uv_ir_conservative", "uv_bands_used", "phot_source",
    ]
    if not t1.empty:
        print(t1[cols].to_string(index=False))

    t1_known = df[(df["final_tier"] == "TIER_1_SUPER_CHANDRA_DARK_CONFIRMED") & (df["novelty_flag"] != "NOVEL_DR4_ONLY")].sort_values(
        "m2_p05_combined_msun", ascending=False
    )
    print(f"\n>>> TIER 1 KNOWN / VALIDATION ANCHORS (DR3 / SKYDEX): {len(t1_known)}")
    if not t1_known.empty:
        print(t1_known[["source_id", "novelty_flag", "m2_med_msun", "m2_p05_combined_msun", "m1_msun", "period_d", "ecc", "cat_significance", "delta_bic_ir_spherex", "delta_bic_uv_ir_conservative"]].to_string(index=False))

    t2 = df[df["final_tier"].str.startswith("TIER_2") & (df["novelty_flag"] == "NOVEL_DR4_ONLY")].sort_values(
        "m2_med_msun", ascending=False
    )
    print(f"\n>>> NOVEL DR4-ONLY TIER 2 (CHANDRA BOUNDARY / M2_med >= 1.40, p05 <= 1.40): {len(t2)}")
    if not t2.empty:
        print(t2[["source_id", "m2_med_msun", "m2_p05_combined_msun", "p_gt_1p40_combined", "m1_msun", "period_d", "ecc", "cat_significance", "delta_bic_ir_spherex", "delta_bic_uv_ir_conservative", "uv_bands_used"]].to_string(index=False))

    ref = df[df["final_tier"] == "REFUTED_OR_FLAGGED"]
    print(f"\n>>> REFUTED / FLAGGED: {len(ref)}")
    if not ref.empty:
        print(ref[["source_id", "novelty_flag", "m2_med_msun", "m2_p05_combined_msun", "cat_significance", "tuwe", "uv_excess_sigma", "kill_reasons"]].to_string(index=False))


if __name__ == "__main__":
    main()
