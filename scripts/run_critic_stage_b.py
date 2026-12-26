#!/usr/bin/env python3
"""Stage B of the 7-Gate Phase 3 Adversarial Skeptic Critic Swarm.

Merges Stage A parallel compute results (data/critic_stage_a.json, all 262 promoted targets)
with live external verification:
  - Extended 4-chain x 3200-step MCMC convergence refinement for finalists with R-hat >= 1.05
  - Gate 2 (live): Gaia DR4 TAP batch cross-match against bh_two_body_orbit, nss_two_body_orbit,
    and rvs_two_body_orbit / all_source_rvs
  - Gate 3 (live): Gaia DR4 DataLink EPOCH_PHOTOMETRY phase-folded & Lomb-Scargle/box-dip eclipse scan
  - Gate 6 (live): 15 Nearby Gaia DR4 Field-Star Controls (matched G & BP-RP) + 15" blend cone
  - Gate 7 (live): HEASARC, NED, arXiv, macrogrants/skydex, SIMBAD, VizieR VSX deduplication

Saves complete audit JSON (data/critic_audit_results.json) and flat summary CSV
(data/critic_audit_summary.csv).
"""
from __future__ import annotations

import json
import math
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

socket.setdefaulttimeout(30)

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nihan_mass_lab.archive_client import (
    crossmatch_all_archives,
    evaluate_novelty_gate,
    query_arxiv_literature,
    query_skydex_findings,
)
from nihan_mass_lab.critic import (
    evaluate_epoch_photometry_gate,
    evaluate_rv_gate,
    run_campbell_mcmc,
    run_gaia_blend_cone,
    run_neighbor_control_audit,
)
from nihan_mass_lab.gaia_client import (
    fetch_epoch_photometry,
    query_gaia_dr4_catalog_batch,
)
from nihan_mass_lab.physics_solver import aggregate_clean_transits_from_ccds

PLX_ZP_OFFSET_MAS = 0.029


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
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
    stage_a_path = ROOT / "data" / "critic_stage_a.json"
    recs: List[Dict[str, Any]] = json.loads(stage_a_path.read_text())
    disc_df = pd.read_parquet(ROOT / "data" / "discovery_scored.parquet")
    disc_map = {str(r["bench_id"]): r for _, r in disc_df.iterrows()}
    print(f"[Stage B] Loaded {len(recs)} Stage A records.")

    # 1. Identify priority cohorts for live Gate 3/6/7 audits
    dark_surv_bids = set()
    c0_all_bids = set()
    c0_top_bids = set()
    ca_acc_bids = set()
    ca_dark_bids = set()
    cb_bh_unc_rows = []
    cb_ns_unc_rows = []

    for r in recs:
        bid = r["bench_id"]
        ch = r["channel"]
        mc = r["mcmc"]
        bt = r["boot_audit"]
        lo = r["loto"]
        ir = r["ir_audit"]
        rv = r["rv_audit"]
        ok_mc = bool(mc.get("ok"))
        m2_p05 = _safe_float(mc.get("m2_msun", {}).get("p05")) if ok_mc else float("nan")
        g1_ns = ok_mc and np.isfinite(m2_p05) and (m2_p05 >= 1.2) and (_safe_float(mc.get("prob_m2_gt_1_2"), 0.0) >= 0.90)
        g2_ok = bool(rv.get("rv_pass", True))
        g4_ok = bool(bt.get("boot_pass", False)) and bool(lo.get("loto_pass", False))
        sed_st = str(ir.get("sed_status", "SED_UNCONSTRAINED"))

        if ch == "channel_0":
            c0_all_bids.add(bid)
            if r["v2_score"] >= 0.50 or (g1_ns and g4_ok and sed_st == "DARK_CONFIRMED"):
                c0_top_bids.add(bid)
        if ch == "channel_a_acc":
            ca_acc_bids.add(bid)
            if sed_st == "DARK_CONFIRMED":
                ca_dark_bids.add(bid)
        if g1_ns and g2_ok and g4_ok and sed_st == "DARK_CONFIRMED":
            dark_surv_bids.add(bid)
        if ch == "channel_b_bh" and g1_ns and g2_ok and g4_ok and sed_st == "SED_UNCONSTRAINED":
            cb_bh_unc_rows.append((bid, m2_p05, rv.get("rv_verdict") == "RV_CONSISTENT", r["v2_score"]))
        if ch == "channel_b_ns" and g1_ns and g2_ok and g4_ok and sed_st == "SED_UNCONSTRAINED":
            cb_ns_unc_rows.append((bid, m2_p05, rv.get("rv_verdict") == "RV_CONSISTENT", r["v2_score"]))

    # Sort Channel B unconstrained by RV_CONSISTENT first, then m2_p05
    cb_bh_unc_rows.sort(key=lambda x: (x[2], x[1]), reverse=True)
    cb_bh_top20 = {x[0] for x in cb_bh_unc_rows[:20]}
    cb_bh_top6_ctrl = {x[0] for x in cb_bh_unc_rows[:6]}
    cb_ns_unc_rows.sort(key=lambda x: (x[2], x[1]), reverse=True)
    cb_ns_top5 = {x[0] for x in cb_ns_unc_rows[:5]}

    # Cohort for live EPOCH_PHOTOMETRY (Gate 3) + 15" blend cone + live archive dedup (Gate 7)
    live_deep_bids = dark_surv_bids | c0_all_bids | ca_acc_bids | cb_bh_top20 | cb_ns_top5
    # Cohort for 15 nearby matched field-star controls (Gate 6 — 15 DataLink fetches each!)
    live_ctrl_bids = dark_surv_bids | c0_top_bids | ca_dark_bids | cb_bh_top6_ctrl
    print(f"[Stage B] Live deep audit (G3+G6-blend+G7): {len(live_deep_bids)} targets")
    print(f"[Stage B] Live 15-neighbor control audit (G6-ctrl): {len(live_ctrl_bids)} targets")
    print(f"[Stage B] DARK_CONFIRMED Stage A survivors: {len(dark_surv_bids)} -> {sorted(dark_surv_bids)}")

    # 2. Extended MCMC convergence refinement for any finalist in live_ctrl_bids with R-hat >= 1.05
    need_mcmc_refine = [
        r for r in recs
        if r["bench_id"] in live_ctrl_bids
        and r["mcmc"].get("ok")
        and (not r["mcmc"].get("converged_rhat_lt_1_05", False))
    ]
    if need_mcmc_refine:
        print(f"[Stage B] Refining MCMC (4 chains x 3200 steps) on {len(need_mcmc_refine)} finalists with R-hat >= 1.05...")
        npz = np.load(ROOT / "data" / "discovery_epochs.npz", allow_pickle=True)
        b_ids = [str(b) for b in npz["bench_ids"]]
        bidx = {b: i for i, b in enumerate(b_ids)}
        ccd_off = np.asarray(npz["ccd_offsets"])
        t_all = np.asarray(npz["t_days"], dtype=np.float64)
        psi_all = np.asarray(npz["scan_angle_rad"], dtype=np.float64)
        pif_all = np.asarray(npz["parallax_factor_al"], dtype=np.float64)
        al_all = np.asarray(npz["centroid_al_mas"], dtype=np.float64)
        err_all = np.asarray(npz["centroid_err_al_mas"], dtype=np.float64)
        tr_off = np.asarray(npz["tr_offsets"])
        tr_t_all = np.asarray(npz["transit_t_days"], dtype=np.float64)
        tr_psi_all = np.asarray(npz["transit_scan_rad"], dtype=np.float64)
        tr_pif_all = np.asarray(npz["transit_pif_al"], dtype=np.float64)
        tr_al_all = np.asarray(npz["transit_al_mas"], dtype=np.float64)
        tr_err_all = np.asarray(npz["transit_err_mas"], dtype=np.float64)
        npz.close()

        for r in need_mcmc_refine:
            bid = r["bench_id"]
            i_ep = bidx[bid]
            sc, ec = int(ccd_off[i_ep]), int(ccd_off[i_ep + 1])
            agg = aggregate_clean_transits_from_ccds(
                t_all[sc:ec], psi_all[sc:ec], pif_all[sc:ec], al_all[sc:ec], err_all[sc:ec]
            ) if (ec - sc) >= 20 else None
            if agg and agg.get("ok"):
                tr_t, tr_psi, tr_pif, tr_al, tr_err = agg["t_days"], agg["psi_rad"], agg["pif_al"], agg["al_mas"], agg["err_mas"]
            else:
                st, et = int(tr_off[i_ep]), int(tr_off[i_ep + 1])
                tr_t, tr_psi, tr_pif, tr_al, tr_err = tr_t_all[st:et], tr_psi_all[st:et], tr_pif_all[st:et], tr_al_all[st:et], tr_err_all[st:et]
            p0 = _safe_float(r["mcmc"]["period_d"]["median"], 500.0)
            e0 = _safe_float(r["mcmc"]["ecc"]["median"], 0.35)
            mc_new = run_campbell_mcmc(
                tr_t, tr_psi, tr_pif, tr_al, tr_err,
                m1_msun=r["m1_msun"],
                parallax_cat=r["parallax_used"],
                parallax_err_cat=r["parallax_err_used"],
                p_init=p0,
                e_init=max(0.05, min(0.94, e0)),
                n_chains=4,
                n_steps=3200,
                burn_in=1000,
                seed=7777 + (r["source_id"] % 10000),
                plx_zp_offset_mas=PLX_ZP_OFFSET_MAS,
            )
            if mc_new.get("ok"):
                old_rh = _safe_float(r["mcmc"].get("rhat_max"), 99.0)
                new_rh = _safe_float(mc_new.get("rhat_max"), 99.0)
                print(f"  MCMC refine {bid}: R-hat {old_rh:.4f} -> {new_rh:.4f}, M2={mc_new['m2_msun']['median']:.3f} (p05={mc_new['m2_msun']['p05']:.3f})")
                if new_rh <= old_rh or not np.isfinite(old_rh):
                    r["mcmc"] = _clean_json(mc_new)

    # 3. Live Gaia DR4 TAP batch cross-matches across all 262 promoted source_ids
    all_sids = sorted({int(r["source_id"]) for r in recs})
    print(f"[Stage B] Batch-querying Gaia DR4 TAP catalogs for {len(all_sids)} source_ids...")
    tap_status: Dict[str, Any] = {}
    bh_cat_map: Dict[int, Dict[str, Any]] = {}
    nss_orb_map: Dict[int, Dict[str, Any]] = {}
    rv_orb_map: Dict[int, Dict[str, Any]] = {}

    for tbl, cols, target_map in [
        (
            "gaiadr4.bh_two_body_orbit",
            "source_id, gaia_black_hole_name, confidence_level, solution_type, period, eccentricity, m1, m2, m2_lower, m2_upper, semi_amplitude_primary, semi_amplitude_primary_error, rv_used, fluxratio, refute_reason, notes",
            bh_cat_map,
        ),
        (
            "gaiadr4.nss_two_body_orbit",
            "source_id, nss_solution_type, period, eccentricity, significance, goodness_of_fit, semi_amplitude_primary, semi_amplitude_primary_error, bit_index",
            nss_orb_map,
        ),
    ]:
        res = query_gaia_dr4_catalog_batch(tbl, all_sids, columns=cols, chunk_size=135, timeout=45)
        tap_status[tbl] = {"status": res["status"], "n_rows": int(res.get("n_rows", 0)), **({"error": res["error"]} if "error" in res else {})}
        print(f"  TAP {tbl}: {tap_status[tbl]}")
        if not res["df"].empty:
            for _, row_t in res["df"].iterrows():
                sid_t = int(row_t["source_id"])
                d_t = _clean_json(row_t.to_dict())
                target_map[sid_t] = d_t
                if d_t.get("semi_amplitude_primary") is not None:
                    rv_orb_map[sid_t] = d_t

    # Also attempt Gaia DR4 rvs_two_body_orbit / rv_combined_orbital_solutions (gracefully recording if schema/503)
    for rv_tbl in ["gaiadr4.rvs_two_body_orbit", "gaiadr4.rv_combined_orbital_solutions", "gaiadr4.all_source_rvs"]:
        res_rv = query_gaia_dr4_catalog_batch(rv_tbl, all_sids[:40], columns="source_id", chunk_size=40, timeout=25)
        tap_status[rv_tbl] = {"status": res_rv["status"], "n_rows": int(res_rv.get("n_rows", 0)), **({"error": res_rv.get("error", "")[:160]} if "error" in res_rv else {})}
        print(f"  TAP probe {rv_tbl}: {tap_status[rv_tbl]}")

    # Re-evaluate Gate 2 with any live orbital RV solution from bh_two_body_orbit / nss_two_body_orbit
    for r in recs:
        sid = int(r["source_id"])
        row_d = disc_map[r["bench_id"]]
        rv_entry = rv_orb_map.get(sid)
        # Check bh_two_body_orbit rv_used flag if present
        if rv_entry is None and sid in bh_cat_map and bh_cat_map[sid].get("semi_amplitude_primary") is not None:
            rv_entry = bh_cat_map[sid]
        r["rv_audit"] = _clean_json(
            evaluate_rv_gate(
                r["mcmc"],
                radial_velocity=_safe_float(row_d.get("radial_velocity")),
                radial_velocity_error=_safe_float(row_d.get("radial_velocity_error")),
                rv_nb_transits=_safe_float(row_d.get("rv_nb_transits")),
                rv_renormalised_gof=_safe_float(row_d.get("rv_renormalised_gof")),
                rv_assumed_sb2=row_d.get("rv_assumed_sb2", False),
                rv_orbit_entry=rv_entry,
            )
        )
        r["bh_catalog_entry"] = bh_cat_map.get(sid)
        r["nss_orbit_entry"] = nss_orb_map.get(sid)

    # 4. Fetch macrogrants/skydex once globally (avoids GitHub API rate-limiting per target!)
    print("[Stage B] Querying macrogrants/skydex findings catalog once...")
    skydex_global = query_skydex_findings(keywords=None)
    print(f"  Skydex status: {skydex_global.get('status')}, total_findings={skydex_global.get('total_findings')}")
    skydex_names = skydex_global.get("all_names", [])

    # 5. Live Gate 3 (EPOCH_PHOTOMETRY), Gate 6 (15" blend cone), and Gate 7 (HEASARC/NED/arXiv/SIMBAD/VSX) on live_deep_bids
    deep_recs = [r for r in recs if r["bench_id"] in live_deep_bids]
    print(f"[Stage B] Running live Gate 3 (EPOCH_PHOTOMETRY) + Gate 6 (15\" blend) + Gate 7 (archives) on {len(deep_recs)} targets...")

    def _audit_deep_one(r: Dict[str, Any]) -> Dict[str, Any]:
        sid = int(r["source_id"])
        ra = float(r["ra"])
        dec = float(r["dec"])
        gmag = float(r["phot_g_mean_mag"])
        p_orb = _safe_float(r["mcmc"].get("period_d", {}).get("median"), 500.0) if r["mcmc"].get("ok") else 500.0

        phot_raw = fetch_epoch_photometry(sid, timeout=45, max_retries=2)
        phot_gate = evaluate_epoch_photometry_gate(phot_raw, p_orb=p_orb)
        blend = run_gaia_blend_cone(sid, ra, dec, gmag, radius_arcsec=15.0)
        arch = crossmatch_all_archives(sid, ra, dec, radius_arcsec=10.0)
        kw_list = [str(sid), str(r.get("name", ""))]
        low_kw = [k.lower() for k in kw_list if k and k != "None"]
        sky_matches = [nm for nm in skydex_names if any(k in nm.lower() for k in low_kw)]
        sky_res = {
            "status": skydex_global.get("status", "unavailable"),
            "total_findings": skydex_global.get("total_findings", 0),
            "matches": sky_matches,
        }
        nov = evaluate_novelty_gate(
            channel=r["channel"],
            archives=arch,
            skydex_check=sky_res,
            cat_solution_type=r["cat_solution_type"],
            bh_catalog_entry=r.get("bh_catalog_entry"),
        )
        return {
            "bench_id": r["bench_id"],
            "phot_audit": _clean_json(phot_gate),
            "gaia_blend_cone": _clean_json(blend),
            "archives": _clean_json(arch),
            "skydex": _clean_json(sky_res),
            "novelty": _clean_json(nov),
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        deep_results = list(pool.map(_audit_deep_one, deep_recs))
    deep_by_bid = {d["bench_id"]: d for d in deep_results}
    print(f"[Stage B] Live deep audit completed for {len(deep_by_bid)} targets in {time.perf_counter() - t0:.1f}s.")

    # 6. Live Gate 6 (15 nearby matched field-star controls) on live_ctrl_bids
    ctrl_recs = [r for r in recs if r["bench_id"] in live_ctrl_bids]
    print(f"[Stage B] Running live Gate 6 (15 nearby matched Gaia DR4 controls) on {len(ctrl_recs)} finalists...")
    ctrl_by_bid: Dict[str, Any] = {}
    for idx_c, r in enumerate(ctrl_recs, 1):
        sid = int(r["source_id"])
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
        ctrl_by_bid[r["bench_id"]] = _clean_json(c_res)
        if idx_c % 5 == 0 or idx_c == len(ctrl_recs):
            print(f"  Controls progress: {idx_c}/{len(ctrl_recs)} (latest {r['bench_id']}: status={c_res.get('status')}, n={c_res.get('n_controls_fetched')}, pass={c_res.get('controls_pass')})")

    # 7. Merge all 7 gates cleanly and assign strict final verdicts
    summary_rows: List[Dict[str, Any]] = []
    for r in recs:
        bid = r["bench_id"]
        d_res = deep_by_bid.get(bid)
        if d_res:
            r["phot_audit"] = d_res["phot_audit"]
            r["gaia_blend_cone"] = d_res["gaia_blend_cone"]
            r["archives"] = d_res["archives"]
            r["skydex"] = d_res["skydex"]
            r["novelty"] = d_res["novelty"]
        else:
            r["phot_audit"] = {"phot_verdict": "NOT_RUN_BELOW_FINALIST_CUT", "phot_pass": True, "n_epochs_g": 0}
            r["gaia_blend_cone"] = {"status": "not_run", "bright_blend_6arcsec": None}
            r["archives"] = {"status": "not_run"}
            r["skydex"] = {"status": "not_run"}
            r["novelty"] = evaluate_novelty_gate(
                channel=r["channel"],
                archives={"status": "skipped"},
                skydex_check=None,
                cat_solution_type=r["cat_solution_type"],
                bh_catalog_entry=r.get("bh_catalog_entry"),
            )
        r["neighbor_controls"] = ctrl_by_bid.get(bid, {"status": "not_run", "n_controls_fetched": 0, "controls_pass": None})

        # Compute strict 7-gate verdicts
        mc = r["mcmc"]
        rv = r["rv_audit"]
        ph = r["phot_audit"]
        bt = r["boot_audit"]
        lo = r["loto"]
        ir = r["ir_audit"]
        bl = r["gaia_blend_cone"]
        ct = r["neighbor_controls"]
        nv = r["novelty"]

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
        g5_dark = bool(sed_st == "DARK_CONFIRMED")
        g5_not_lum = bool(sed_st != "REFUTED_LUMINOUS_EXCESS")
        max_edge = _safe_float(ir.get("max_edge_excess_ratio"), 0.0)
        g6_blend = (bl.get("bright_blend_6arcsec") is not True) and (max_edge < 0.35)
        g6_ctrl = ct.get("controls_pass") is not False
        g6_pass = bool(g6_blend and g6_ctrl)
        g7_clean = bool(nv.get("gate7_clean_of_impostors", True))

        # Hierarchical final classification (strict falsification first)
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
        if not g5_not_lum:
            kill_reasons.append("GATE5_REFUTED_LUMINOUS_EXCESS")
        if not g6_blend:
            kill_reasons.append("GATE6_OPTICAL_BLEND_OR_EDGE")
        if not g6_ctrl:
            kill_reasons.append("GATE6_FAILED_NEIGHBOR_CONTROLS")
        if not g7_clean:
            kill_reasons.append(f"GATE7_{nv.get('novelty_status', 'ARCHIVE_IMPOSTOR')}")

        if kill_reasons:
            final_tier = "REFUTED"
        elif g5_dark and g1_conv and (ct.get("controls_pass") is True) and (ph.get("phot_verdict") in ("PHOT_CLEAN", "VARIABLE_PRIMARY_FLAG")):
            final_tier = "UNDEFEATED_7GATE_DARK_BH" if g1_bh else "UNDEFEATED_7GATE_DARK_NS"
        elif g5_dark:
            final_tier = "DARK_CANDIDATE_PENDING_CONVERGENCE_OR_CTRL"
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
            "gate6_blend_ok": g6_blend,
            "gate6_controls_ok": g6_ctrl,
            "gate6_all_pass": g6_pass,
            "gate7_clean_of_impostors": g7_clean,
            "overall_survivor": final_tier in ("UNDEFEATED_7GATE_DARK_BH", "UNDEFEATED_7GATE_DARK_NS"),
            "final_tier": final_tier,
            "kill_reasons": kill_reasons,
        }

        summary_rows.append({
            "bench_id": bid,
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
            "rv_verdict": rv.get("rv_verdict"),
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
            "is_giant_primary": ir.get("is_giant_primary"),
            "companion_ir_flux_frac": ir.get("companion_ir_flux_frac"),
            "bright_blend_6arcsec": bl.get("bright_blend_6arcsec"),
            "n_neighbors_15arcsec": bl.get("n_neighbors_15arcsec"),
            "n_controls_fetched": ct.get("n_controls_fetched"),
            "controls_pass": ct.get("controls_pass"),
            "control_max_dchi2": ct.get("control_max_dchi2_vs_scan"),
            "novelty_status": nv.get("novelty_status"),
            "archive_hits": ";".join(nv.get("archive_hits", [])),
            "pending_archives": ";".join(nv.get("pending_archives", [])),
            "final_tier": final_tier,
            "kill_reasons": ";".join(kill_reasons),
            "overall_survivor": final_tier in ("UNDEFEATED_7GATE_DARK_BH", "UNDEFEATED_7GATE_DARK_NS"),
        })

    out_json = ROOT / "data" / "critic_audit_results.json"
    out_csv = ROOT / "data" / "critic_audit_summary.csv"
    payload = {
        "meta": {
            "total_promoted_audited": len(recs),
            "live_deep_audited": len(deep_by_bid),
            "live_controls_audited": len(ctrl_by_bid),
            "plx_zp_offset_mas": PLX_ZP_OFFSET_MAS,
            "tap_status": tap_status,
            "skydex_status": {"status": skydex_global.get("status"), "total_findings": skydex_global.get("total_findings")},
            "elapsed_total_s": round(time.perf_counter() - t0, 2),
        },
        "candidates": _clean_json(recs),
    }
    out_json.write_text(json.dumps(payload, indent=2))
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_csv, index=False)

    print(f"\n[Stage B] COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_json.name}, {out_csv.name}")
    print("\n=== FINAL 7-GATE TIER COUNTS BY CHANNEL ===")
    print(sum_df.groupby(["channel", "final_tier"]).size().unstack(fill_value=0))
    print("\n=== UNDEFEATED 7-GATE SURVIVORS & DARK CANDIDATES ===")
    top_dark = sum_df[sum_df["final_tier"].isin(["UNDEFEATED_7GATE_DARK_BH", "UNDEFEATED_7GATE_DARK_NS", "DARK_CANDIDATE_PENDING_CONVERGENCE_OR_CTRL"])].sort_values(["final_tier", "m2_med_msun"], ascending=[True, False])
    cols_show = ["bench_id", "source_id", "channel", "period_med_d", "m2_med_msun", "m2_p05_msun", "rhat_max", "rv_verdict", "phot_verdict", "delta_bic_ir", "bright_blend_6arcsec", "controls_pass", "novelty_status", "final_tier"]
    print(top_dark[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
