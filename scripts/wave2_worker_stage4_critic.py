#!/usr/bin/env python3
"""Stage 4 Elite Critic Swarm parallel worker:
Runs NASA IRSA SPHEREx DR1 + Gate 5B UV/SFD/X-ray (GALEX/MAST/UVOT/SkyMapper/SDSS/eRASS1/4XMM/CSC2.1)
+ IRSA ZTF light-curve variability veto + Gaia DR4 Thiele-Innes/Campbell 8,000-draw MC with +/-7% M1 systematics
+ polite DataLink EPOCH_ASTROMETRY retry (full raw-epoch MCMC/LOTO/split-half if live)
+ multi-archive novelty deduplication (SIMBAD Strasbourg + arXiv + HEASARC + Gaia DR3 + Skydex)."""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(25)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import (
    check_known_literature_catalogs,
    fetch_ztf_lightcurve,
    query_arxiv_literature,
    query_heasarc_cone,
    query_simbad_cone,
    query_skydex_findings,
)
from nihan_mass_lab.critic import (
    evaluate_epoch_photometry_gate,
    run_bootstrap_200_and_splithalf,
    run_campbell_mcmc,
    run_loto_jackknife,
    solve_m2_from_mass_function,
)
from nihan_mass_lab.gaia_client import fetch_epoch_astrometry
from nihan_mass_lab.orbit_solver import thiele_innes_to_campbell
from nihan_mass_lab.physics_solver import compute_ir_veto_physics
from nihan_mass_lab.spherex_client import fetch_spherex_spectrum
from nihan_mass_lab.uv_veto import (
    build_uv_sed_rows,
    compute_uv_ir_veto,
    fetch_blue_u_photometry,
    fetch_galex_uv_photometry,
    fetch_sfd_extinction,
    fetch_swift_uvot_photometry,
    fetch_xray_counterparts,
)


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


def _f(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def campbell_mc_from_gaia_dr4_tbo(
    tbo: Dict[str, Any],
    masses: Dict[str, Any],
    m1_msun: float,
    m1_sys_frac: float = 0.07,
    n_draws: int = 8000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact Thiele-Innes -> Campbell Monte Carlo posterior from Gaia DR4 nss_two_body_orbit parameters
    with explicit statistical + +/-7% M1 systematic mass propagation."""
    A = _f(tbo.get("a_thiele_innes"))
    B = _f(tbo.get("b_thiele_innes"))
    F = _f(tbo.get("f_thiele_innes"))
    G = _f(tbo.get("g_thiele_innes"))
    sA = _f(tbo.get("a_thiele_innes_error"), 0.0)
    sB = _f(tbo.get("b_thiele_innes_error"), 0.0)
    sF = _f(tbo.get("f_thiele_innes_error"), 0.0)
    sG = _f(tbo.get("g_thiele_innes_error"), 0.0)
    P = _f(tbo.get("period"))
    sP = _f(tbo.get("period_error"), 0.0)
    ecc = _f(tbo.get("eccentricity"), 0.0)
    secc = _f(tbo.get("eccentricity_error"), 0.0)
    plx = _f(tbo.get("parallax"))
    splx = _f(tbo.get("parallax_error"), 0.0)
    a0_cat = _f(tbo.get("semi_major_axis"))
    inc_cat = _f(tbo.get("inclination"))

    m1_lo_cat = _f(masses.get("m1_lower"))
    m1_hi_cat = _f(masses.get("m1_upper"))
    m2_cat = _f(masses.get("m2"))
    m2_lo_cat = _f(masses.get("m2_lower"))
    m2_hi_cat = _f(masses.get("m2_upper"))

    rng = np.random.default_rng(seed)

    if all(math.isfinite(v) for v in (A, B, F, G, P, plx)) and P > 0 and plx > 0:
        Ad = rng.normal(A, max(1e-6, sA), n_draws)
        Bd = rng.normal(B, max(1e-6, sB), n_draws)
        Fd = rng.normal(F, max(1e-6, sF), n_draws)
        Gd = rng.normal(G, max(1e-6, sG), n_draws)
        Pd = np.maximum(1.0, rng.normal(P, max(1e-6, sP), n_draws))
        plxd = np.maximum(0.05, rng.normal(plx, max(1e-6, splx), n_draws))

        u = 0.5 * (Ad * Ad + Bd * Bd + Fd * Fd + Gd * Gd)
        v = Ad * Gd - Bd * Fd
        disc = np.maximum(0.0, u * u - v * v)
        a0_d = np.sqrt(np.maximum(1e-12, u + np.sqrt(disc)))
        cos_i = np.clip(v / np.maximum(1e-12, a0_d * a0_d), -1.0, 1.0)
        inc_d = np.degrees(np.arccos(cos_i))
        a1_au = a0_d / plxd
        p_yr = Pd / 365.25
        fm_d = (a1_au ** 3) / (p_yr ** 2)
        m2_stat_d = np.array([solve_m2_from_mass_function(float(fm), m1_msun) for fm in fm_d], dtype=np.float64)

        m1_sys_d = np.maximum(0.15, rng.normal(m1_msun, m1_sys_frac * m1_msun, n_draws))
        m2_comb_d = np.array(
            [solve_m2_from_mass_function(float(fm), float(m1i)) for fm, m1i in zip(fm_d, m1_sys_d)],
            dtype=np.float64,
        )

        a0_nom, inc_nom_rad, _, _ = thiele_innes_to_campbell(A, B, F, G)
        fm_med = float(np.median(fm_d))
        m2_med = float(np.median(m2_stat_d))
        m2_p05_stat = float(np.percentile(m2_stat_d, 5))
        m2_p16_stat = float(np.percentile(m2_stat_d, 16))
        m2_p84_stat = float(np.percentile(m2_stat_d, 84))
        m2_p05_comb = float(np.percentile(m2_comb_d, 5))
        m2_p16_comb = float(np.percentile(m2_comb_d, 16))
        m2_p84_comb = float(np.percentile(m2_comb_d, 84))

        m2_sys_hi = solve_m2_from_mass_function(fm_med, m1_msun * (1.0 + m1_sys_frac))
        m2_sys_lo = solve_m2_from_mass_function(fm_med, max(0.15, m1_msun * (1.0 - m1_sys_frac)))

        return {
            "method": "gaia_dr4_thiele_innes_mc_8000",
            "a0_mas_med": float(np.median(a0_d)),
            "a0_mas_err": float(np.std(a0_d)),
            "a0_mas_cat": a0_cat if math.isfinite(a0_cat) else float(a0_nom),
            "inc_deg_med": float(np.median(inc_d)),
            "inc_deg_err": float(np.std(inc_d)),
            "inc_deg_cat": inc_cat if math.isfinite(inc_cat) else float(math.degrees(inc_nom_rad)),
            "period_d": P,
            "period_err_d": sP,
            "ecc": ecc,
            "ecc_err": secc,
            "parallax_mas": plx,
            "parallax_err_mas": splx,
            "fm_msun_med": fm_med,
            "fm_msun_err": float(np.std(fm_d)),
            "m1_msun": m1_msun,
            "m1_cat_bounds": [m1_lo_cat, m1_hi_cat],
            "m2_cat_msun": m2_cat,
            "m2_cat_bounds": [m2_lo_cat, m2_hi_cat],
            "m2_med_msun": m2_med,
            "m2_err_stat_plus": float(m2_p84_stat - m2_med),
            "m2_err_stat_minus": float(m2_med - m2_p16_stat),
            "m2_err_sys_plus": float(max(0.0, m2_sys_hi - m2_med)),
            "m2_err_sys_minus": float(max(0.0, m2_med - m2_sys_lo)),
            "m2_p05_stat_msun": m2_p05_stat,
            "m2_p05_combined_msun": m2_p05_comb,
            "m2_p16_combined_msun": m2_p16_comb,
            "m2_p84_combined_msun": m2_p84_comb,
            "is_super_chandrasekhar": bool(m2_p05_comb > 1.40),
            "is_super_chandrasekhar_median": bool(m2_med > 1.40),
            "is_mass_gap_candidate": bool(m2_med >= 2.0),
        }

    return {"method": "missing_thiele_innes", "m2_cat_msun": m2_cat, "is_super_chandrasekhar": False}


def process_target(t: Dict[str, Any], skydex_list: List[str]) -> Dict[str, Any]:
    t0 = time.time()
    sid = int(t["source_id"])
    ra = float(t["ra"])
    dec = float(t["dec"])
    m1 = float(t.get("m1_msun") or 0.85)
    plx = float(t.get("parallax") or 1.0)
    plx_err = float(t.get("parallax_error") or 0.05)
    bp_rp = float(t.get("bp_rp") or 1.0)
    gmag = float(t.get("phot_g_mean_mag") or 14.0)
    tbo = t.get("tbo_full") or {}
    masses = t.get("masses_full") or {}
    gs_ex = t.get("gaia_source_extra") or {}

    # 1. Exact Gaia DR4 Thiele-Innes/Campbell MC with +/-7% M1 systematics
    ti_mc = campbell_mc_from_gaia_dr4_tbo(tbo, masses, m1_msun=m1, m1_sys_frac=0.07, n_draws=8000, seed=42 + (sid % 10000))
    m2_ref = float(ti_mc.get("m2_med_msun") or t.get("cat_m2_msun") or 1.5)

    # 2. Polite attempt at ESA Gaia DR4 DataLink EPOCH_ASTROMETRY (1 try, 20s cap)
    ep_status = "unavailable"
    raw_mcmc = None
    loto = None
    split_half = None
    try:
        ep = fetch_epoch_astrometry(sid, timeout=20, max_retries=1)
        if int(ep.get("n_ccd_valid", 0)) >= 15:
            ep_status = "live_ok"
            t_d = ep["transit_t_days"] if len(ep["transit_t_days"]) >= 15 else ep["t_days"]
            psi = ep["transit_scan_rad"] if len(ep["transit_t_days"]) >= 15 else ep["scan_angle_rad"]
            pif = ep["transit_pif_al"] if len(ep["transit_t_days"]) >= 15 else ep["parallax_factor_al"]
            al = ep["transit_al_mas"] if len(ep["transit_t_days"]) >= 15 else ep["centroid_al_mas"]
            err = ep["transit_err_mas"] if len(ep["transit_t_days"]) >= 15 else ep["centroid_err_al_mas"]
            p_init = float(t.get("cat_period") or 300.0)
            e_init = float(t.get("cat_ecc") or 0.2)
            raw_mcmc = run_campbell_mcmc(
                t_d, psi, pif, al, err,
                m1_msun=m1, parallax_cat=plx, p_init=p_init, e_init=e_init,
                parallax_err_cat=plx_err, n_chains=4, n_steps=1200, burn_in=400, m1_sys_frac=0.07,
            )
            loto = run_loto_jackknife(
                t_d, psi, pif, al, err, m1_msun=m1, parallax_cat=plx,
                p_ref=float(raw_mcmc["period_med"]), e_ref=float(raw_mcmc["ecc_med"]), m2_ref=float(raw_mcmc["m2_med"]),
            )
            split_half = run_bootstrap_200_and_splithalf(
                t_d, psi, pif, al, err, m1_msun=m1, parallax_cat=plx, parallax_err_cat=plx_err,
                p_ref=float(raw_mcmc["period_med"]), e_ref=float(raw_mcmc["ecc_med"]), tp_ref=0.0, n_boot=100,
            )
    except Exception as exc:
        ep_status = f"datalink_unavailable: {str(exc)[:90]}"

    # 3. Live NASA IRSA SPHEREx DR1 spectrophotometry (0.75-5.0 um, up to 2 frames/detector)
    spherex_rows: List[Dict[str, Any]] = []
    spherex_status = "ok"
    try:
        sp_df = fetch_spherex_spectrum(ra, dec, max_per_detector=2, cutout_arcsec=30, timeout=22)
        if not sp_df.empty:
            for _, sr in sp_df.iterrows():
                spherex_rows.append({
                    "source": "SPHEREx",
                    "band": f"D{int(sr['detector'])}",
                    "lambda_um": float(sr["lambda_um"]),
                    "dlambda_um": float(sr["dlambda_um"]),
                    "flux_mjy": float(sr["flux_mjy"]),
                    "flux_err_mjy": float(sr["flux_err_mjy"]),
                    "edge_excess_ratio": float(sr.get("edge_excess_ratio", 0.0)),
                    "is_upper_limit": False,
                })
    except Exception as exc:
        spherex_status = f"error: {str(exc)[:80]}"

    # 4. Live Gate 5B Multi-Archive UV + Dust + Blue-Optical + X-Ray
    sfd = fetch_sfd_extinction(ra, dec)
    galex = fetch_galex_uv_photometry(ra, dec, radius_arcsec=6.0)
    uvot = fetch_swift_uvot_photometry(ra, dec, radius_arcsec=5.0)
    blue_u = fetch_blue_u_photometry(ra, dec, radius_arcsec=4.0)
    xray = fetch_xray_counterparts(ra, dec, radius_arcsec=15.0)

    cols = ["source", "band", "lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio", "is_upper_limit"]
    broad_rows = []
    for br in (t.get("broad_sed_rows") or []):
        broad_rows.append({
            "source": br.get("source", "Broad"),
            "band": br.get("band", "B"),
            "lambda_um": float(br["lambda_um"]),
            "flux_mjy": float(br["flux_mjy"]),
            "flux_err_mjy": float(br["flux_err_mjy"]),
            "edge_excess_ratio": float(br.get("edge_excess_ratio", 0.0)),
            "is_upper_limit": False,
        })
    uv_df = build_uv_sed_rows(galex=galex, uvot=uvot, blue_u=blue_u)
    opt_ir_df = pd.DataFrame(broad_rows + spherex_rows) if (broad_rows or spherex_rows) else pd.DataFrame(columns=cols)
    full_sed_df = pd.concat([opt_ir_df[cols], uv_df[cols]], ignore_index=True) if not uv_df.empty else opt_ir_df[cols]

    veto_ir = compute_ir_veto_physics(
        sed_df=opt_ir_df,
        m2_msun=m2_ref,
        m1_msun=m1,
        parallax_mas=plx,
        bp_rp=bp_rp,
        g_mag=gmag,
        parallax_err_mas=plx_err,
    )
    veto_uv_ir = compute_uv_ir_veto(
        sed_df=full_sed_df,
        m2_msun=m2_ref,
        m1_msun=m1,
        parallax_mas=plx,
        parallax_err_mas=plx_err,
        bp_rp=bp_rp,
        g_mag=gmag,
        ag_gspphot=None,
        av_sfd_max=sfd.get("av_sfd_max"),
    )

    # 5. Resilient Light-Curve Variability Veto (IRSA ZTF + Gaia DR4 photometric scatter diagnostic)
    ztf = fetch_ztf_lightcurve(ra, dec, radius_arcsec=3.0)
    phot_veto: Dict[str, Any] = {"source": "none", "variability_veto": False}
    if ztf.get("status") == "ok" and int(ztf.get("n_epochs_g", 0)) >= 12:
        pv = evaluate_epoch_photometry_gate(ztf, p_orb=float(t.get("cat_period") or 300.0))
        pv["source"] = "IRSA_ZTF"
        pv["variability_veto"] = not bool(pv.get("phot_pass", True))
        phot_veto = pv
    else:
        f_over_e = _f(gs_ex.get("phot_g_mean_flux_over_error"))
        n_g = _f(gs_ex.get("phot_g_n_obs"))
        if math.isfinite(f_over_e) and f_over_e > 0 and math.isfinite(n_g) and n_g > 5:
            amp_est = 1.0857 * math.sqrt(n_g) / f_over_e
            phot_veto = {
                "source": "Gaia_DR4_flux_scatter_proxy",
                "n_epochs_g": int(n_g),
                "gaia_g_scatter_mag": round(amp_est, 4),
                "phot_verdict": "VAR_SCATTER_HIGH" if amp_est > 0.12 else "QUIET_SCATTER_PROXY",
                "variability_veto": bool(amp_est > 0.12),
                "ztf_status": ztf.get("status"),
            }
        else:
            phot_veto["ztf_status"] = ztf.get("status")

    # 6. Full Literature & Archive Novelty Deduplication
    simbad = query_simbad_cone(ra, dec, radius_arcsec=6.0)
    arxiv = query_arxiv_literature(f"all:{sid}", max_results=5)
    heasarc = query_heasarc_cone(ra, dec, radius_arcsec=20.0)
    known_pub = check_known_literature_catalogs(sid)
    in_skydex = any(str(sid) in fn for fn in skydex_list)

    # 7. Final Multi-Gate Classification (strictly honest, zero threshold lowering!)
    kill_reasons: List[str] = []
    if veto_uv_ir.get("uv_ir_status") in ("REFUTED_HOT_UV_COMPANION", "REFUTED_LUMINOUS_IR_EXCESS"):
        kill_reasons.append(str(veto_uv_ir["uv_ir_status"]))
    elif veto_ir.get("sed_status") == "REFUTED_LUMINOUS_EXCESS":
        kill_reasons.append("REFUTED_LUMINOUS_IR_EXCESS")
    elif veto_uv_ir.get("uv_ir_status") != "DARK_UV_IR_CONFIRMED" and veto_ir.get("sed_status") != "DARK_CONFIRMED":
        kill_reasons.append("SED_UNCONSTRAINED")

    uv_sig = float(veto_uv_ir.get("uv_excess_sigma") or 0.0)
    if uv_sig >= 5.0 and veto_uv_ir.get("uv_ir_status") != "REFUTED_HOT_UV_COMPANION":
        kill_reasons.append(f"UV_EXCESS_{uv_sig:.1f}SIG_HOT_WD_OR_COMPANION")

    blend = t.get("blend_cone_15arcsec") or {}
    if blend.get("blend_clean") is False:
        kill_reasons.append("BRIGHT_NEIGHBOR_BLEND_4ARCSEC")
    ipd_mp = _f(gs_ex.get("ipd_frac_multi_peak"), 0.0)
    if ipd_mp > 5.0:
        kill_reasons.append(f"IPD_MULTIPEAK_{ipd_mp:.0f}PCT")

    if phot_veto.get("variability_veto"):
        kill_reasons.append(f"PHOTOMETRIC_VARIABILITY_VETO:{phot_veto.get('phot_verdict','')}")

    if str(gs_ex.get("rv_assumed_sb2", "")).lower() == "true":
        kill_reasons.append("GAIA_RV_ASSUMED_SB2")
    sig35 = _f(t.get("astro_scanangle_sig35"), 0.0)
    if sig35 > 12.0:
        kill_reasons.append(f"SCAN_ANGLE_SIG35_{sig35:.1f}")

    if loto is not None and not loto.get("loto_pass", True):
        kill_reasons.append("LOTO_OUTLIER_FAIL")

    simbad_matches = (simbad or {}).get("matches") or []
    simbad_otypes = [str(m.get("otype_txt") or m.get("otype") or "") for m in simbad_matches]
    is_known_sb_or_co = any(
        ot in ("SB*", "EB*", "RS*", "BY*", "CV*", "XB*", "LMX", "HMX", "BH*", "NS*", "Psr", "WD*")
        for ot in simbad_otypes
    )
    arxiv_entries = (arxiv or {}).get("entries") or []
    novelty_flag = (
        f"KNOWN_PUBLISHED:{known_pub}" if known_pub
        else ("IN_SKYDEX" if in_skydex
        else ("IN_GAIA_DR3_TBOOC" if t.get("in_gaia_dr3_tbooc")
        else ("ARXIV_HIT" if len(arxiv_entries) > 0
        else ("SIMBAD_BINARY_OR_VAR" if is_known_sb_or_co
        else "NOVEL_DR4_ONLY"))))
    )

    if len(kill_reasons) == 0:
        if ti_mc.get("is_super_chandrasekhar"):
            tier = "TIER_1_SUPER_CHANDRA_DARK_CONFIRMED"
        elif m2_ref >= 1.40:
            tier = "TIER_2_CHANDRA_BOUNDARY_DARK_CONFIRMED"
        else:
            tier = "TIER_2_SUB_CHANDRA_DARK"
    else:
        tier = "REFUTED_OR_FLAGGED"

    return _clean({
        "bench_id": t["bench_id"],
        "source_id": sid,
        "channel": t["channel"],
        "elite_group": t.get("elite_group"),
        "ra": ra,
        "dec": dec,
        "phot_g_mean_mag": gmag,
        "bp_rp": bp_rp,
        "m_g_abs": t.get("m_g_abs"),
        "cat_solution_type": t.get("cat_solution_type"),
        "cat_significance": t.get("cat_significance"),
        "cat_gof": t.get("cat_gof"),
        "astro_scanangle_sig35": sig35,
        "in_gaia_dr3_tbooc": t.get("in_gaia_dr3_tbooc"),
        "gaia_source_extra": gs_ex,
        "blend_cone_15arcsec": blend,
        "thiele_innes_mc": ti_mc,
        "epoch_datalink_status": ep_status,
        "raw_epoch_mcmc": raw_mcmc,
        "loto": loto,
        "split_half": split_half,
        "spherex_status": spherex_status,
        "n_spherex_points": len(spherex_rows),
        "spherex_rows": spherex_rows,
        "broad_sed_rows": broad_rows,
        "uv_sed_rows": uv_df.to_dict(orient="records") if not uv_df.empty else [],
        "sfd": sfd,
        "galex": galex,
        "uvot": uvot,
        "blue_u": blue_u,
        "xray": xray,
        "veto_ir_spherex": veto_ir,
        "veto_uv_ir": veto_uv_ir,
        "phot_veto": phot_veto,
        "simbad": simbad,
        "arxiv": arxiv,
        "heasarc": heasarc,
        "known_published": known_pub,
        "in_skydex": in_skydex,
        "novelty_flag": novelty_flag,
        "kill_reasons": kill_reasons,
        "final_tier": tier,
        "elapsed_s": round(time.time() - t0, 2),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "/tmp/wave2_s4_shard"))
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = json.loads(Path(args.manifest).read_text())["targets"]
    mine = targets[idx * len(targets) // total : (idx + 1) * len(targets) // total]

    try:
        skydex_list = query_skydex_findings().get("all_names", [])
    except Exception:
        skydex_list = []

    t0 = time.time()
    results = []
    for t in mine:
        try:
            results.append(process_target(t, skydex_list))
        except Exception as exc:
            results.append({
                "bench_id": t.get("bench_id"),
                "source_id": int(t["source_id"]),
                "error": str(exc),
                "final_tier": "ERROR",
            })

    out_path = out_dir / f"stage4_shard_{idx:03d}.json"
    with open(out_path, "w") as f:
        json.dump({"worker": idx, "n_targets": len(mine), "seconds": round(time.time() - t0, 2), "results": results}, f)

    tiers: Dict[str, int] = {}
    n_sp = sum(1 for r in results if int(r.get("n_spherex_points") or 0) > 0)
    for r in results:
        tr = str(r.get("final_tier", "ERROR"))
        tiers[tr] = tiers.get(tr, 0) + 1
    print(f"worker {idx}: {len(mine)} elite done in {time.time()-t0:.1f}s | SPHEREx={n_sp}/{len(mine)} | {tiers}")


if __name__ == "__main__":
    main()
