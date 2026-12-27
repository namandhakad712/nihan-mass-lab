#!/usr/bin/env python3
"""Stage B2 Finalizer: overlay live Gaia DR4 rvs_two_body_orbit + nss_two_body_orbit,
run live Gate 6 15-star matched controls (valid DR4 astrometric_matched_transits >= 20),
re-evaluate NED/VSX Gate 7 cleanly, and save canonical critic_audit_results.json & CSV.
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

socket.setdefaulttimeout(30)

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nihan_mass_lab.archive_client import evaluate_novelty_gate
from nihan_mass_lab.critic import (
    evaluate_rv_gate,
    run_gaia_blend_cone,
    run_neighbor_control_audit,
)
from nihan_mass_lab.gaia_client import query_gaia_dr4_catalog_batch


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _safe_float(v: Any, default: float = float("nan")) -> float:
    try:
        if v is None:
            return default
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def main() -> None:
    t0 = time.perf_counter()
    in_path = ROOT / "data" / "critic_audit_results.json"
    payload = json.loads(in_path.read_text())
    recs: List[Dict[str, Any]] = payload["candidates"]
    disc_df = pd.read_parquet(ROOT / "data" / "discovery_scored.parquet")
    disc_map = {str(r["bench_id"]): r for _, r in disc_df.iterrows()}
    print(f"[Stage B2] Loaded {len(recs)} records from critic_audit_results.json.")

    # 1. Batch-fetch live gaiadr4.rvs_two_body_orbit & gaiadr4.nss_two_body_orbit for ALL 262 source_ids
    all_sids = sorted({int(r["source_id"]) for r in recs})
    rvs_res = query_gaia_dr4_catalog_batch(
        "gaiadr4.rvs_two_body_orbit",
        all_sids,
        columns="source_id, period, period_error, eccentricity, semi_amplitude_primary, semi_amplitude_primary_error, center_of_mass_velocity, rv_nb_combined_transits",
        chunk_size=135,
        timeout=45,
    )
    nss_res = query_gaia_dr4_catalog_batch(
        "gaiadr4.nss_two_body_orbit",
        all_sids,
        columns="source_id, solution_type, period, eccentricity, significance, gof, semi_amplitude_primary, semi_amplitude_primary_error, semi_amplitude_secondary, mass_function, mass_ratio, g_luminosity_ratio, rv_used, bootstrap_probability",
        chunk_size=135,
        timeout=45,
    )
    print(f"[Stage B2] rvs_two_body_orbit: status={rvs_res['status']}, n_rows={rvs_res.get('n_rows', 0)}")
    print(f"[Stage B2] nss_two_body_orbit: status={nss_res['status']}, n_rows={nss_res.get('n_rows', 0)}")

    rvs_map: Dict[int, Dict[str, Any]] = {}
    if not rvs_res["df"].empty:
        for _, rw in rvs_res["df"].iterrows():
            rvs_map[int(rw["source_id"])] = _clean_json(rw.to_dict())

    nss_map: Dict[int, Dict[str, Any]] = {}
    if not nss_res["df"].empty:
        for _, rw in nss_res["df"].iterrows():
            nss_map[int(rw["source_id"])] = _clean_json(rw.to_dict())

    payload["meta"]["tap_status"]["gaiadr4.rvs_two_body_orbit"] = {"status": rvs_res["status"], "n_rows": int(rvs_res.get("n_rows", 0))}
    payload["meta"]["tap_status"]["gaiadr4.nss_two_body_orbit"] = {"status": nss_res["status"], "n_rows": int(nss_res.get("n_rows", 0))}

    # 2. Overlay live RV & NSS entries and re-evaluate Gate 2 + Gate 7 across all 262
    ctrl_target_bids: List[str] = []
    for r in recs:
        sid = int(r["source_id"])
        row_d = disc_map[r["bench_id"]]
        if sid in nss_map:
            r["nss_orbit_entry"] = nss_map[sid]
        if sid in rvs_map:
            r["rvs_orbit_entry"] = rvs_map[sid]

        # Priority order for live orbital RV solution: rvs_two_body_orbit -> bh_two_body_orbit -> nss_two_body_orbit
        rv_entry = None
        for cand_src in (rvs_map.get(sid), r.get("bh_catalog_entry"), nss_map.get(sid)):
            if isinstance(cand_src, dict) and cand_src.get("semi_amplitude_primary") is not None:
                rv_entry = cand_src
                break

        # Check if nss_two_body_orbit directly flags SB2 (semi_amplitude_secondary present)
        nss_sb2 = bool(
            isinstance(nss_map.get(sid), dict)
            and nss_map[sid].get("semi_amplitude_secondary") is not None
        )
        rv_sb2_flag = bool(row_d.get("rv_assumed_sb2", False)) or nss_sb2

        r["rv_audit"] = _clean_json(
            evaluate_rv_gate(
                r["mcmc"],
                radial_velocity=_safe_float(row_d.get("radial_velocity")),
                radial_velocity_error=_safe_float(row_d.get("radial_velocity_error")),
                rv_nb_transits=_safe_float(row_d.get("rv_nb_transits")),
                rv_renormalised_gof=_safe_float(row_d.get("rv_renormalised_gof")),
                rv_assumed_sb2=rv_sb2_flag,
                rv_orbit_entry=rv_entry,
            )
        )
        if rv_entry is not None:
            r["rv_audit"]["rv_orbit_source"] = (
                "rvs_two_body_orbit" if sid in rvs_map else ("bh_two_body_orbit" if r.get("bh_catalog_entry") and r["bh_catalog_entry"].get("semi_amplitude_primary") is not None else "nss_two_body_orbit")
            )

        # Re-evaluate Gate 7 cleanly with fixed NED extragalactic & VSX ROT logic
        r["novelty"] = _clean_json(
            evaluate_novelty_gate(
                channel=r["channel"],
                archives=r.get("archives", {"status": "skipped"}),
                skydex_check=r.get("skydex"),
                cat_solution_type=r["cat_solution_type"],
                bh_catalog_entry=r.get("bh_catalog_entry"),
            )
        )

        # Select finalists needing live Gate 6 (15 matched controls) + retry missing blend cones
        mc = r["mcmc"]
        bt = r["boot_audit"]
        lo = r["loto"]
        ir = r["ir_audit"]
        ok_mc = bool(mc.get("ok"))
        m2_p05 = _safe_float(mc.get("m2_msun", {}).get("p05")) if ok_mc else float("nan")
        g1_ns = ok_mc and np.isfinite(m2_p05) and (m2_p05 >= 1.2) and (_safe_float(mc.get("prob_m2_gt_1_2"), 0.0) >= 0.90)
        g4_ok = bool(bt.get("boot_pass", False)) and bool(lo.get("loto_pass", False))
        sed_st = str(ir.get("sed_status", "SED_UNCONSTRAINED"))

        if g1_ns and g4_ok and sed_st == "DARK_CONFIRMED":
            ctrl_target_bids.append(r["bench_id"])
        elif r["channel"] == "channel_0" and g1_ns and g4_ok and sed_st != "REFUTED_LUMINOUS_EXCESS":
            ctrl_target_bids.append(r["bench_id"])

    # Also add top 5 clean (blend != 1) GOLD_JOINT_ASTRO_RV_CONFIRMED / RV_CONSISTENT channel_b_bh finalists
    bh_candidates = []
    for r in recs:
        if r["channel"] == "channel_b_bh" and r["bench_id"] not in ctrl_target_bids:
            mc = r["mcmc"]
            ok_mc = bool(mc.get("ok"))
            m2_p05 = _safe_float(mc.get("m2_msun", {}).get("p05")) if ok_mc else float("nan")
            g4_ok = bool(r["boot_audit"].get("boot_pass", False)) and bool(r["loto"].get("loto_pass", False))
            is_gold = r["rv_audit"].get("rv_verdict") == "GOLD_JOINT_ASTRO_RV_CONFIRMED"
            is_cons = r["rv_audit"].get("rv_verdict") == "RV_CONSISTENT"
            blend_flag = r.get("gaia_blend_cone", {}).get("bright_blend_6arcsec")
            if ok_mc and g4_ok and m2_p05 >= 4.0 and (is_gold or is_cons) and blend_flag is not True:
                bh_candidates.append((is_gold, m2_p05, r["bench_id"]))
    bh_candidates.sort(reverse=True)
    for _, _, bid_bh in bh_candidates[:5]:
        ctrl_target_bids.append(bid_bh)

    ctrl_target_set = set(ctrl_target_bids)
    cache_path = Path(os.environ.get("NIHAN_CACHE_DIR", ROOT / "cache")) / "stage_b2_ctrl_cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ctrl_cache: Dict[str, Any] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    print(f"[Stage B2] Running live Gate 6 (15 matched field-star controls + blend retry) on {len(ctrl_target_set)} finalists (cached={len(ctrl_cache)})...")
    for idx_c, r in enumerate([x for x in recs if x["bench_id"] in ctrl_target_set], 1):
        bid = r["bench_id"]
        sid = int(r["source_id"])
        if bid in ctrl_cache and ctrl_cache[bid].get("neighbor_controls", {}).get("status") == "ok":
            r["neighbor_controls"] = ctrl_cache[bid]["neighbor_controls"]
            if ctrl_cache[bid].get("gaia_blend_cone", {}).get("status") == "ok":
                r["gaia_blend_cone"] = ctrl_cache[bid]["gaia_blend_cone"]
            print(f"  [{idx_c:02d}/{len(ctrl_target_set)}] {bid}: loaded from cache (n={r['neighbor_controls'].get('n_controls_fetched')}, pass={r['neighbor_controls'].get('controls_pass')})")
            continue

        if r.get("gaia_blend_cone", {}).get("status") != "ok":
            r["gaia_blend_cone"] = _clean_json(
                run_gaia_blend_cone(sid, float(r["ra"]), float(r["dec"]), float(r["phot_g_mean_mag"]), radius_arcsec=15.0)
            )
        p_orb = _safe_float(r["mcmc"].get("period_d", {}).get("median"), 500.0) if r["mcmc"].get("ok") else 500.0
        c_res = run_neighbor_control_audit(
            sid,
            float(r["ra"]),
            float(r["dec"]),
            float(r["phot_g_mean_mag"]),
            p_cand=p_orb,
            cand_dchi2_scan=float(r["v2_dchi2_scan"]),
            n_controls=15,
            bp_rp=float(r["bp_rp"]),
        )
        r["neighbor_controls"] = _clean_json(c_res)
        ctrl_cache[bid] = {
            "neighbor_controls": r["neighbor_controls"],
            "gaia_blend_cone": r["gaia_blend_cone"],
        }
        cache_path.write_text(json.dumps(ctrl_cache))
        print(
            f"  [{idx_c:02d}/{len(ctrl_target_set)}] {bid}: "
            f"ctrl_status={c_res.get('status')}, n={c_res.get('n_controls_fetched')}, "
            f"pass={c_res.get('controls_pass')}, max_ctrl={c_res.get('control_max_dchi2_vs_scan')}, "
            f"blend={r['gaia_blend_cone'].get('bright_blend_6arcsec')}, rv={r['rv_audit'].get('rv_verdict')}"
        )

    # 3. Recompute final 7-gate verdicts & write canonical JSON + CSV
    summary_rows: List[Dict[str, Any]] = []
    for r in recs:
        mc = r["mcmc"]
        rv = r["rv_audit"]
        ph = r["phot_audit"]
        bt = r["boot_audit"]
        lo = r["loto"]
        ir = r["ir_audit"]
        bl = r["gaia_blend_cone"]
        ct = r["neighbor_controls"]
        nv = r["novelty"]
        bh_cat = r.get("bh_catalog_entry") or {}
        nss_cat = r.get("nss_orbit_entry") or {}

        ok_mc = bool(mc.get("ok"))
        m2_med = _safe_float(mc.get("m2_msun", {}).get("median")) if ok_mc else float("nan")
        m2_p05 = _safe_float(mc.get("m2_msun", {}).get("p05")) if ok_mc else float("nan")
        m2_iso_p05 = _safe_float(mc.get("m2_msun_iso_cosi", {}).get("p05")) if ok_mc else float("nan")
        rhat_max = _safe_float(mc.get("rhat_max")) if ok_mc else float("nan")
        p_med = _safe_float(mc.get("period_d", {}).get("median")) if ok_mc else float("nan")
        e_med = _safe_float(mc.get("ecc", {}).get("median")) if ok_mc else float("nan")
        inc_med = _safe_float(mc.get("inc_deg", {}).get("median")) if ok_mc else float("nan")
        k1_pred = _safe_float(mc.get("K1_pred_kms", {}).get("median")) if ok_mc else float("nan")

        g1_pass = ok_mc and np.isfinite(m2_p05) and (m2_p05 >= 1.2) and (_safe_float(mc.get("prob_m2_gt_1_2"), 0.0) >= 0.90)
        g1_conv = bool(mc.get("converged_rhat_lt_1_05", False)) if ok_mc else False
        g1_bh = g1_pass and (m2_p05 >= 3.0) and (_safe_float(mc.get("prob_m2_gt_3_0"), 0.0) >= 0.90)
        g2_pass = bool(rv.get("rv_pass", True))
        g3_pass = bool(ph.get("phot_pass", True))
        g4_boot = bool(bt.get("boot_pass", False))
        g4_sh = bool(bt.get("splithalf_pass", True))
        g4_loto = bool(lo.get("loto_pass", False))
        g4_pass = bool(g4_boot and g4_loto and g4_sh)
        sed_st = str(ir.get("sed_status", "SED_UNCONSTRAINED"))
        # Also check Gaia DR4 direct optical fluxratio / g_luminosity_ratio > 0.15 -> luminous companion!
        cat_fr = _safe_float(bh_cat.get("fluxratio", nss_cat.get("g_luminosity_ratio")))
        g5_gaia_luminous = bool(np.isfinite(cat_fr) and cat_fr > 0.15)
        g5_dark = bool((sed_st == "DARK_CONFIRMED") and (not g5_gaia_luminous))
        g5_not_lum = bool((sed_st != "REFUTED_LUMINOUS_EXCESS") and (not g5_gaia_luminous))
        max_edge = _safe_float(ir.get("max_edge_excess_ratio"), 0.0)
        blend_is_true = bl.get("bright_blend_6arcsec") in (True, 1)
        g6_blend = (not blend_is_true) and (max_edge < 0.35)
        ctrl_is_true = ct.get("controls_pass") in (True, 1)
        ctrl_is_false = ct.get("controls_pass") in (False, 0)
        g6_ctrl = not ctrl_is_false
        g6_pass = bool(g6_blend and g6_ctrl)
        g7_clean = bool(nv.get("gate7_clean_of_impostors", True))
        rv_verdict_str = str(rv.get("rv_verdict", ""))
        rv_has_tension = rv_verdict_str == "RV_TENSION_WEAK_SIGNAL"

        kill_reasons: List[str] = []
        if not g1_pass:
            kill_reasons.append("GATE1_M2_BELOW_1_2")
        if not g2_pass:
            kill_reasons.append(f"GATE2_{rv.get('rv_verdict', 'RV_REFUTED')}")
        if not g3_pass:
            kill_reasons.append("GATE3_REFUTED_ECLIPSING_TRIPLE")
        if not g4_boot:
            kill_reasons.append("GATE4_REFUTED_BAD_BOOTSTRAP")
        if not g4_loto:
            kill_reasons.append("GATE4_LOTO_INSTABILITY")
        if not g4_sh:
            kill_reasons.append("GATE4_SPLITHALF_INSTABILITY")
        if sed_st == "REFUTED_LUMINOUS_EXCESS":
            kill_reasons.append("GATE5_REFUTED_LUMINOUS_EXCESS")
        if g5_gaia_luminous:
            kill_reasons.append(f"GATE5_GAIA_OPTICAL_FLUXRATIO_{cat_fr:.2f}")
        if not g6_blend:
            kill_reasons.append("GATE6_OPTICAL_BLEND_OR_EDGE")
        if not g6_ctrl:
            kill_reasons.append("GATE6_FAILED_NEIGHBOR_CONTROLS")
        if not g7_clean:
            kill_reasons.append(f"GATE7_{nv.get('novelty_status', 'ARCHIVE_IMPOSTOR')}")

        if kill_reasons:
            final_tier = "REFUTED"
        elif g5_dark and ctrl_is_true and (ph.get("phot_verdict") in ("PHOT_CLEAN", "VARIABLE_PRIMARY_FLAG")):
            if r["channel"] == "channel_0":
                final_tier = "CL2_INDEPENDENTLY_CONFIRMED_DARK_BH" if g1_bh else "CL2_INDEPENDENTLY_CONFIRMED_DARK_NS"
            elif rv_has_tension:
                final_tier = "DARK_SURVIVOR_RV_TENSION_CAVEAT"
            elif g1_conv:
                final_tier = "UNDEFEATED_7GATE_DARK_BH" if g1_bh else "UNDEFEATED_7GATE_DARK_NS"
            else:
                final_tier = "DARK_SURVIVOR_MCMC_BIMODAL"
        elif g5_dark:
            final_tier = "DARK_CANDIDATE_PENDING_CTRL"
        else:
            final_tier = "ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED"

        r["gates"] = {
            "gate1_mcmc_pass": g1_pass,
            "gate1_rhat_lt_1_05": g1_conv,
            "gate1_bh_p05_gt_3": g1_bh,
            "gate2_rv_pass": g2_pass,
            "gate3_phot_pass": g3_pass,
            "gate4_boot_pass": g4_boot,
            "gate4_loto_pass": g4_loto,
            "gate4_splithalf_pass": g4_sh,
            "gate4_all_pass": g4_pass,
            "gate5_dark_confirmed": g5_dark,
            "gate5_not_luminous_excess": g5_not_lum,
            "gate5_gaia_fluxratio": cat_fr if np.isfinite(cat_fr) else None,
            "gate6_blend_ok": g6_blend,
            "gate6_controls_ok": g6_ctrl,
            "gate6_all_pass": g6_pass,
            "gate7_clean_of_impostors": g7_clean,
            "overall_survivor": final_tier in (
                "UNDEFEATED_7GATE_DARK_BH",
                "UNDEFEATED_7GATE_DARK_NS",
                "CL2_INDEPENDENTLY_CONFIRMED_DARK_BH",
                "CL2_INDEPENDENTLY_CONFIRMED_DARK_NS",
            ),
            "final_tier": final_tier,
            "kill_reasons": kill_reasons,
        }

        summary_rows.append({
            "bench_id": r["bench_id"],
            "source_id": r["source_id"],
            "channel": r["channel"],
            "name": r["name"],
            "ra": r["ra"],
            "dec": r["dec"],
            "phot_g_mean_mag": r["phot_g_mean_mag"],
            "bp_rp": r["bp_rp"],
            "m1_msun": r["m1_msun"],
            "v1_score": r["v1_score"],
            "v2_score": r["v2_score"],
            "period_med_d": p_med,
            "ecc_med": e_med,
            "inc_med_deg": inc_med,
            "m2_med_msun": m2_med,
            "m2_p05_msun": m2_p05,
            "m2_iso_p05_msun": m2_iso_p05,
            "rhat_max": rhat_max,
            "k1_pred_kms": k1_pred,
            "k1_obs_kms": rv.get("k1_obs_kms"),
            "rv_verdict": rv.get("rv_verdict"),
            "rv_orbit_source": rv.get("rv_orbit_source"),
            "phot_verdict": ph.get("phot_verdict"),
            "phot_n_epochs": ph.get("n_epochs_g"),
            "phot_max_dip_mag": ph.get("max_eclipse_dip_mag"),
            "boot_drift_frac": bt.get("boot_drift_frac"),
            "boot_collapse_frac": bt.get("boot_collapse_frac"),
            "loto_max_dp_frac": lo.get("loto_max_dp_frac"),
            "loto_pass": g4_loto,
            "splithalf_pass": g4_sh,
            "sed_status": sed_st,
            "delta_bic_ir": ir.get("delta_bic_ir"),
            "gaia_fluxratio": cat_fr if np.isfinite(cat_fr) else None,
            "max_edge_excess": max_edge,
            "is_giant_primary": ir.get("is_giant_primary"),
            "companion_ir_flux_frac": ir.get("companion_ir_flux_frac"),
            "bright_blend_6arcsec": bl.get("bright_blend_6arcsec"),
            "n_neighbors_15arcsec": bl.get("n_neighbors_15arcsec"),
            "n_controls_fetched": ct.get("n_controls_fetched"),
            "controls_pass": ct.get("controls_pass"),
            "control_max_dchi2": ct.get("control_max_dchi2_vs_scan"),
            "novelty_status": nv.get("novelty_status"),
            "archive_hits": ";".join(nv.get("archive_hits", [])),
            "archive_notes": ";".join(nv.get("archive_notes", [])),
            "pending_archives": ";".join(nv.get("pending_archives", [])),
            "final_tier": final_tier,
            "kill_reasons": ";".join(kill_reasons),
            "overall_survivor": r["gates"]["overall_survivor"],
        })

    payload["meta"]["live_controls_audited"] = sum(1 for r in recs if r["neighbor_controls"].get("status") == "ok")
    payload["meta"]["stage_b2_elapsed_s"] = round(time.perf_counter() - t0, 2)
    payload["candidates"] = _clean_json(recs)
    in_path.write_text(json.dumps(payload, indent=2))
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(ROOT / "data" / "critic_audit_summary.csv", index=False)

    print(f"\n[Stage B2] COMPLETE in {time.perf_counter() - t0:.1f}s")
    print("\n=== FINAL 7-GATE TIER COUNTS BY CHANNEL ===")
    print(sum_df.groupby(["channel", "final_tier"]).size().unstack(fill_value=0))
    print("\n=== ALL UNDEFEATED / CONFIRMED DARK 7-GATE SURVIVORS ===")
    surv = sum_df[sum_df["overall_survivor"]].sort_values(["channel", "m2_med_msun"], ascending=[True, False])
    cols_show = [
        "bench_id", "source_id", "channel", "period_med_d", "m2_med_msun", "m2_p05_msun",
        "rhat_max", "k1_pred_kms", "k1_obs_kms", "rv_verdict", "phot_verdict",
        "delta_bic_ir", "n_controls_fetched", "controls_pass", "novelty_status", "final_tier",
    ]
    print(surv[cols_show].to_string(index=False))

    print("\n=== TOP 10 ASTROMETRIC SURVIVORS (SED_UNCONSTRAINED, RV-CONFIRMED/CONSISTENT) ===")
    unc = sum_df[sum_df["final_tier"] == "ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED"].sort_values(["rv_verdict", "m2_p05_msun"], ascending=[True, False]).head(12)
    print(unc[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
