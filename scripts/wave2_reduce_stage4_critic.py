#!/usr/bin/env python3
"""Reduce Stage 4 Elite Critic Swarm shards into data/wave2_stage4_elite_audit.{json,csv} and print full leaderboard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-base", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())["targets"]
    shard_base = Path(args.shard_base)
    by_sid: Dict[int, Dict[str, Any]] = {}
    shard_files = sorted(shard_base.glob("*/stage4_shard_*.json"))
    print(f"Found {len(shard_files)} Stage 4 shard files in {shard_base}")
    for sf in shard_files:
        for rec in json.loads(sf.read_text()).get("results", []):
            by_sid[int(rec["source_id"])] = rec

    ordered = [by_sid[int(t["source_id"])] for t in manifest if int(t["source_id"]) in by_sid]
    out_json = REPO_ROOT / "data" / "wave2_stage4_elite_audit.json"
    out_csv = REPO_ROOT / "data" / "wave2_stage4_elite_audit.csv"
    out_json.write_text(json.dumps({"n_targets": len(ordered), "results": ordered}, indent=2))

    rows: List[Dict[str, Any]] = []
    for r in ordered:
        mc = r.get("thiele_innes_mc") or {}
        vir = r.get("veto_ir_spherex") or {}
        vuv = r.get("veto_uv_ir") or {}
        gal = r.get("galex") or {}
        sfd = r.get("sfd") or {}
        xr = r.get("xray") or {}
        pv = r.get("phot_veto") or {}
        bl = r.get("blend_cone_15arcsec") or {}
        sb = r.get("simbad") or {}
        sb_m = (sb.get("matches") or [{}])[0] if isinstance(sb, dict) and sb.get("matches") else {}
        gs_ex = r.get("gaia_source_extra") or {}
        rows.append({
            "source_id": r.get("source_id"),
            "channel": r.get("channel"),
            "elite_group": r.get("elite_group"),
            "final_tier": r.get("final_tier"),
            "novelty_flag": r.get("novelty_flag"),
            "in_gaia_dr3_tbooc": r.get("in_gaia_dr3_tbooc"),
            "ra": r.get("ra"),
            "dec": r.get("dec"),
            "phot_g_mean_mag": r.get("phot_g_mean_mag"),
            "m_g_abs": r.get("m_g_abs"),
            "bp_rp": r.get("bp_rp"),
            "parallax_mas": mc.get("parallax_mas"),
            "parallax_err_mas": mc.get("parallax_err_mas"),
            "period_d": mc.get("period_d"),
            "period_err_d": mc.get("period_err_d"),
            "ecc": mc.get("ecc"),
            "ecc_err": mc.get("ecc_err"),
            "inc_deg_med": mc.get("inc_deg_med"),
            "a0_mas_med": mc.get("a0_mas_med"),
            "fm_msun_med": mc.get("fm_msun_med"),
            "m1_msun": mc.get("m1_msun"),
            "m2_med_msun": mc.get("m2_med_msun"),
            "m2_err_stat_plus": mc.get("m2_err_stat_plus"),
            "m2_err_stat_minus": mc.get("m2_err_stat_minus"),
            "m2_err_sys_plus": mc.get("m2_err_sys_plus"),
            "m2_err_sys_minus": mc.get("m2_err_sys_minus"),
            "m2_p05_stat_msun": mc.get("m2_p05_stat_msun"),
            "m2_p05_combined_msun": mc.get("m2_p05_combined_msun"),
            "is_super_chandrasekhar": mc.get("is_super_chandrasekhar"),
            "cat_significance": r.get("cat_significance"),
            "cat_gof": r.get("cat_gof"),
            "astro_scanangle_sig35": r.get("astro_scanangle_sig35"),
            "rv_nb_transits": gs_ex.get("rv_nb_transits"),
            "rv_renormalised_gof": gs_ex.get("rv_renormalised_gof"),
            "radial_velocity_error": gs_ex.get("radial_velocity_error"),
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
            "kill_reasons": ";".join(r.get("kill_reasons") or []),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("\n=== STAGE 4 ELITE CRITIC SWARM SUMMARY ===")
    print(df["final_tier"].value_counts().to_string())
    print("\nBy novelty_flag:")
    print(df.groupby(["final_tier", "novelty_flag"]).size().unstack(fill_value=0).to_string())
    print(f"\nSPHEREx coverage: {int((df['n_spherex_points']>0).sum())}/{len(df)} | GALEX footprint: {int(df['galex_in_footprint'].fillna(False).sum())}/{len(df)}")
    print(f"DataLink live epochs recovered: {int((df['epoch_datalink_status']=='live_ok').sum())}/{len(df)}")

    surv = df[df["final_tier"].isin(["TIER_1_SUPER_CHANDRA_DARK_CONFIRMED", "TIER_2_CHANDRA_BOUNDARY_DARK_CONFIRMED"])].sort_values(
        ["in_gaia_dr3_tbooc", "is_super_chandrasekhar", "m2_p05_combined_msun", "cat_significance"],
        ascending=[True, False, False, False],
    )
    print(f"\n>>> SURVIVING WAVE 2 DARK COMPACT-OBJECT DISCOVERIES: {len(surv)}")
    if not surv.empty:
        cols_show = [
            "source_id", "final_tier", "novelty_flag", "m2_med_msun", "m2_p05_combined_msun",
            "m1_msun", "period_d", "ecc", "cat_significance", "n_spherex_points",
            "delta_bic_ir_spherex", "delta_bic_uv_ir_conservative", "uv_bands_used",
            "phot_source", "xray_detected", "simbad_otype",
        ]
        print(surv[cols_show].to_string(index=False))

    ref = df[df["final_tier"] == "REFUTED_OR_FLAGGED"]
    print(f"\n>>> REFUTED / FLAGGED ELITE TARGETS: {len(ref)}")
    if not ref.empty:
        print(ref[["source_id", "novelty_flag", "m2_med_msun", "cat_significance", "uv_excess_sigma", "kill_reasons", "simbad_main_id", "simbad_otype"]].to_string(index=False))


if __name__ == "__main__":
    main()
