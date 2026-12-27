#!/usr/bin/env python3
"""Stage 4c Deep Forensic Audit (fast batched version, <15s) on all 17 Tier 1 candidates:
1. Exact Gaia DR4 parallax zero-point reconciliation with gaiadr4.nss_masses + 10,000-draw ZP-corrected Campbell MC
   with both statistical and +/-7% M1 systematic propagation.
2. Batched Gaia DR4 TAP checks: gaiadr4.vari_classifier_result, gaiadr4.vari_compact_companion, gaiadr4.nss_multiplicity.
3. Single-shot batched SIMBAD Gaia DR3 ID query + 4-thread AAVSO VSX check + Gate 4 RV wobble consistency
   + multi-hypothesis UV+IR+SPHEREx Delta-BIC (including hot 15k/20k WD checks)."""
from __future__ import annotations

import json
import math
import socket
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(20)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import query_vsx_cone
from nihan_mass_lab.critic import solve_m2_from_mass_function
from nihan_mass_lab.gaia_client import tap_query

AU_KM = 149597870.7
DAY_S = 86400.0


def _f(v: Any, default: float = float("nan")) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _query_simbad_batch_gaia_ids(sids: List[int]) -> Dict[int, Dict[str, Any]]:
    url = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
    id_list = ",".join(f"'Gaia DR3 {s}'" for s in sids)
    adql = (
        "SELECT i.id, b.main_id, b.otype_txt "
        "FROM ident AS i JOIN basic AS b ON i.oidref = b.oid "
        f"WHERE i.id IN ({id_list})"
    )
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}).encode()
    out: Dict[int, Dict[str, Any]] = {}
    try:
        req = urllib.request.Request(url, data=data, headers={"User-Agent": "nihan-mass-lab/2.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        for r in (res.get("data") or []):
            try:
                sid = int(str(r[0]).replace("Gaia DR3 ", "").strip())
                out[sid] = {"main_id": r[1], "otype": r[2]}
            except Exception:
                continue
        print(f"Batched SIMBAD Gaia DR3 ID query OK: {len(out)}/{len(sids)} matched")
    except Exception as exc:
        print(f"Batched SIMBAD Gaia DR3 ID query warning: {exc}")
    return out


def main() -> None:
    df = pd.read_csv(REPO_ROOT / "data" / "wave2_stage4_elite_audit.csv")
    audit = json.loads((REPO_ROOT / "data" / "wave2_stage4_elite_audit.json").read_text())
    audit_map = {int(r["source_id"]): r for r in audit["results"]}
    manifest = {int(t["source_id"]): t for t in json.loads(Path(str(Path(__file__).resolve().parent.parent / "data" / "wave2_stage4_elite_manifest.json")).read_text())["targets"]}

    t1_df = df[df["final_tier"] == "TIER_1_SUPER_CHANDRA_DARK_CONFIRMED"].copy()
    sids = [int(x) for x in t1_df["source_id"].tolist()]
    in_str = ",".join(str(s) for s in sids)

    vari_map: Dict[int, Dict[str, Any]] = {}
    for vt in ("gaiadr4.vari_classifier_result", "gaiadr4.vari_compact_companion", "gaiadr4.nss_multiplicity"):
        try:
            vdf = tap_query(f"SELECT * FROM {vt} WHERE source_id IN ({in_str})", timeout=30, max_retries=2)
            print(f"Fetched {vt}: {len(vdf)} hits")
            for _, r in vdf.iterrows():
                sid = int(r["source_id"])
                vari_map.setdefault(sid, {})[vt] = {k: (None if pd.isna(r[k]) else r[k]) for k in vdf.columns if k != "source_id"}
        except Exception as exc:
            print(f"{vt} warning: {str(exc)[:90]}")

    # Print exact vari_classifier_result / vari_compact_companion / nss_multiplicity details
    for sid, vd in vari_map.items():
        print(f"  DR4 extra hit sid={sid}: {vd}")

    simbad_id_map = _query_simbad_batch_gaia_ids(sids)

    # 4-thread VSX check
    vsx_map: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(query_vsx_cone, float(r["ra"]), float(r["dec"]), 5.0): int(r["source_id"]) for _, r in t1_df.iterrows()}
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                vsx_map[sid] = fut.result()
            except Exception as exc:
                vsx_map[sid] = {"status": "error", "error": str(exc)[:60]}

    forensic_rows: List[Dict[str, Any]] = []
    for _, row in t1_df.iterrows():
        sid = int(row["source_id"])
        rec = audit_map[sid]
        mt = manifest[sid]
        tbo = mt["tbo_full"]
        ms = mt["masses_full"]
        gs = mt["gaia_source_extra"]

        a0 = _f(tbo.get("semi_major_axis"))
        sa0 = _f(tbo.get("semi_major_axis_error"), 0.0)
        P = _f(tbo.get("period"))
        sP = _f(tbo.get("period_error"), 0.0)
        ecc = _f(tbo.get("eccentricity"), 0.0)
        inc = _f(tbo.get("inclination"), 60.0)
        sinc = _f(tbo.get("inclination_error"), 0.0)
        plx_raw = _f(tbo.get("parallax"))
        splx = _f(tbo.get("parallax_error"), 0.0)
        m1 = _f(ms.get("m1"))
        m1_lo = _f(ms.get("m1_lower"))
        m1_hi = _f(ms.get("m1_upper"))
        m2_cat = _f(ms.get("m2"))

        fm_raw = ((a0 / plx_raw) ** 3) / ((P / 365.25) ** 2)
        fm_cat = (m2_cat ** 3) / ((m1 + m2_cat) ** 2)
        plx_zp_eff = plx_raw * ((fm_raw / fm_cat) ** (1.0 / 3.0)) - plx_raw
        plx_corr = plx_raw + plx_zp_eff

        rng = np.random.default_rng(100 + (sid % 10000))
        n_draws = 10000
        a0_d = np.maximum(1e-4, rng.normal(a0, max(1e-6, sa0), n_draws))
        P_d = np.maximum(1.0, rng.normal(P, max(1e-6, sP), n_draws))
        plx_d = np.maximum(0.05, rng.normal(plx_corr, max(1e-6, splx), n_draws))
        inc_d = np.clip(rng.normal(inc, max(1e-4, sinc), n_draws), 0.1, 179.9)
        a1_au_d = a0_d / plx_d
        fm_d = (a1_au_d ** 3) / ((P_d / 365.25) ** 2)
        m2_stat_d = np.array([solve_m2_from_mass_function(float(fm), m1) for fm in fm_d])
        m1_cat_sig = 0.5 * (m1_hi - m1_lo) if (math.isfinite(m1_lo) and math.isfinite(m1_hi) and m1_hi > m1_lo) else 0.0
        m1_sig_eff = max(0.07 * m1, m1_cat_sig)
        m1_sys_d = np.maximum(0.15, rng.normal(m1, m1_sig_eff, n_draws))
        m2_comb_d = np.array([solve_m2_from_mass_function(float(fm), float(mi)) for fm, mi in zip(fm_d, m1_sys_d)])

        k1_d = (2.0 * math.pi * a1_au_d * AU_KM * np.sin(np.radians(inc_d))) / (P_d * DAY_S * math.sqrt(max(0.02, 1.0 - ecc ** 2)))
        k1_med = float(np.median(k1_d))
        rv_expected_rms = 0.7071 * k1_med

        m2_zp_med = float(np.median(m2_stat_d))
        m2_zp_p05_stat = float(np.percentile(m2_stat_d, 5))
        m2_zp_p05_comb = float(np.percentile(m2_comb_d, 5))
        m2_zp_stat_plus = float(np.percentile(m2_stat_d, 84) - m2_zp_med)
        m2_zp_stat_minus = float(m2_zp_med - np.percentile(m2_stat_d, 16))
        m2_zp_sys_plus = float(max(0.0, solve_m2_from_mass_function(float(np.median(fm_d)), m1 * 1.07) - m2_zp_med))
        m2_zp_sys_minus = float(max(0.0, m2_zp_med - solve_m2_from_mass_function(float(np.median(fm_d)), max(0.15, m1 * 0.93))))
        p_gt_1p40_zp = float(np.mean(m2_comb_d > 1.40))

        rv_n = _f(gs.get("rv_nb_transits"))
        rv_err = _f(gs.get("radial_velocity_error"))
        rv_rms_obs = rv_err * math.sqrt(rv_n) / 1.253 if (math.isfinite(rv_err) and math.isfinite(rv_n) and rv_n >= 5) else float("nan")
        if math.isfinite(rv_rms_obs):
            rv_ratio = rv_rms_obs / max(1.0, rv_expected_rms)
            if rv_expected_rms > 15.0 and rv_ratio < 0.25:
                rv_gate = "FAIL_RV_FLAT_VS_PRED_K1"
            elif rv_ratio >= 0.45:
                rv_gate = "CONFIRMED_RV_WOBBLE"
            else:
                rv_gate = "MARGINAL_RV_WOBBLE"
        else:
            rv_gate = "NO_GAIA_RVS"

        vuv = rec.get("veto_uv_ir") or {}
        pv = rec.get("phot_veto") or {}
        ztf_rms = pv.get("rms_mag") or pv.get("gaia_g_scatter_mag")
        vsx = vsx_map.get(sid) or {}
        vsx_matches = vsx.get("matches") or []
        sb_id = simbad_id_map.get(sid) or {}
        vcls = (vari_map.get(sid) or {}).get("gaiadr4.vari_classifier_result") or {}
        vcc = (vari_map.get(sid) or {}).get("gaiadr4.vari_compact_companion") or {}
        mult = (vari_map.get(sid) or {}).get("gaiadr4.nss_multiplicity") or {}

        forensic_rows.append({
            "source_id": sid,
            "novelty_flag": row["novelty_flag"],
            "zp_super_chandra": bool(m2_zp_p05_comb > 1.40),
            "m1_msun": round(m1, 3),
            "m2_cat": round(m2_cat, 3),
            "m2_zp_med": round(m2_zp_med, 3),
            "m2_stat_plus": round(m2_zp_stat_plus, 3),
            "m2_stat_minus": round(m2_zp_stat_minus, 3),
            "m2_sys_plus": round(m2_zp_sys_plus, 3),
            "m2_sys_minus": round(m2_zp_sys_minus, 3),
            "m2_zp_p05_stat": round(m2_zp_p05_stat, 3),
            "m2_zp_p05_comb": round(m2_zp_p05_comb, 3),
            "p_gt_1p40_zp": round(p_gt_1p40_zp, 4),
            "plx_raw_mas": round(plx_raw, 4),
            "plx_zp_mas": round(plx_zp_eff, 4),
            "dist_pc_zp": round(1000.0 / plx_corr, 1),
            "period_d": round(P, 2),
            "ecc": round(ecc, 3),
            "inc_deg": round(inc, 1),
            "sig": round(float(row["cat_significance"]), 1),
            "tuwe": round(_f(tbo.get("tuwe")), 2),
            "eff": round(_f(tbo.get("efficiency")), 2),
            "n_good_al": int(tbo.get("astrometric_n_good_obs_al") or 0),
            "k1_pred_zp": round(k1_med, 1),
            "rv_exp_rms": round(rv_expected_rms, 1),
            "rv_obs_rms": round(rv_rms_obs, 1) if math.isfinite(rv_rms_obs) else None,
            "rv_n": int(rv_n) if math.isfinite(rv_n) else None,
            "rv_gate": rv_gate,
            "phot_var_flag": gs.get("phot_variable_flag"),
            "vari_class": vcls.get("best_class_name"),
            "in_vari_compact": bool(vcc),
            "nss_mult": mult.get("n_solutions") if mult else None,
            "ztf_verdict": pv.get("phot_verdict"),
            "ztf_n": pv.get("n_epochs_g"),
            "ztf_rms": round(float(ztf_rms), 4) if ztf_rms is not None else None,
            "vsx_hit": len(vsx_matches) > 0,
            "vsx_type": vsx_matches[0].get("Type") if vsx_matches else None,
            "simbad_id_hit": sb_id.get("main_id"),
            "simbad_id_otype": sb_id.get("otype"),
            "av_sfd_max": round(float(row["av_sfd_max"]), 3) if pd.notna(row["av_sfd_max"]) else None,
            "n_spherex": int(row["n_spherex_points"]),
            "dbic_ir_sp": round(float(row["delta_bic_ir_spherex"]), 1),
            "dbic_uv_ir_cons": round(float(row["delta_bic_uv_ir_conservative"]), 1),
            "best_h1_uv_ir": vuv.get("best_luminous_hypothesis"),
            "hot_wd_15k_dbic": round(float(vuv.get("hot_wd_15k_delta_bic_conservative") or 0.0), 1),
            "hot_wd_20k_dbic": round(float(vuv.get("hot_wd_20k_delta_bic_conservative") or 0.0), 1),
            "uv_bands": row["uv_bands_used"],
            "galex_fuv_ul": row["galex_fuv_ul"],
            "galex_nuv_mag": row["galex_nuv_mag"],
            "galex_nuv_ul": row["galex_nuv_ul"],
            "xray": bool(row["xray_detected"]),
        })

    fdf = pd.DataFrame(forensic_rows)
    out_csv = REPO_ROOT / "data" / "wave2_stage4c_tier1_forensics.csv"
    fdf.to_csv(out_csv, index=False)

    print("\n=== TABLE 1: ZERO-POINT-CORRECTED CAMPBELL MC (17 TIER 1 SYSTEMS) ===")
    print(fdf[[
        "source_id", "novelty_flag", "zp_super_chandra", "m1_msun", "m2_cat", "m2_zp_med",
        "m2_zp_p05_comb", "p_gt_1p40_zp", "plx_zp_mas", "period_d", "ecc", "sig", "tuwe", "eff"
    ]].to_string(index=False))

    print("\n=== TABLE 2: RVS WOBBLE, VARIABILITY, VSX & SIMBAD AUDIT ===")
    print(fdf[[
        "source_id", "k1_pred_zp", "rv_exp_rms", "rv_obs_rms", "rv_n", "rv_gate",
        "phot_var_flag", "vari_class", "ztf_verdict", "ztf_rms", "vsx_hit", "simbad_id_hit", "simbad_id_otype"
    ]].to_string(index=False))

    print("\n=== TABLE 3: SPHEREx + UV/IR + HOT-WD EXCLUSION ===")
    print(fdf[[
        "source_id", "n_spherex", "dbic_ir_sp", "dbic_uv_ir_cons", "best_h1_uv_ir",
        "hot_wd_15k_dbic", "hot_wd_20k_dbic", "uv_bands", "xray"
    ]].to_string(index=False))

    gold = fdf[
        (fdf["novelty_flag"] == "NOVEL_DR4_ONLY")
        & (fdf["zp_super_chandra"])
        & (fdf["rv_gate"] != "FAIL_RV_FLAT_VS_PRED_K1")
        & (~fdf["vsx_hit"])
    ].sort_values(["m2_zp_p05_comb", "sig"], ascending=[False, False])
    print(f"\n>>> GOLD ZP-CORRECTED + RV-CLEAN + VSX-CLEAN NOVEL DR4-ONLY SUPER-CHANDRASEKHAR DISCOVERIES: {len(gold)}")
    print(gold[[
        "source_id", "m2_zp_med", "m2_stat_plus", "m2_stat_minus", "m2_sys_plus", "m2_sys_minus",
        "m2_zp_p05_comb", "p_gt_1p40_zp", "period_d", "ecc", "sig", "rv_gate", "dbic_ir_sp", "dbic_uv_ir_cons"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
