#!/usr/bin/env python3
"""Reduce Wave 2 Track 3 parallel Gate 5B UV-unlock giant audit shards into data/wave2_track3_uv_giant_audit.{json,csv}."""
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
    expected_sids = {int(t["source_id"]) for t in manifest}

    shard_base = Path(args.shard_base)
    by_sid: Dict[int, Dict[str, Any]] = {}
    shard_files = sorted(shard_base.glob("*/track3_shard.json"))
    print(f"Found {len(shard_files)} Track 3 shard files under {shard_base}")
    for sf in shard_files:
        payload = json.loads(sf.read_text())
        for rec in payload.get("results", []):
            sid = int(rec["source_id"])
            by_sid[sid] = rec

    missing = expected_sids - set(by_sid.keys())
    print(f"Recovered {len(by_sid)}/{len(expected_sids)} Track 3 targets (missing={len(missing)}).")

    ordered = [by_sid[int(t["source_id"])] for t in manifest if int(t["source_id"]) in by_sid]
    out_json = REPO_ROOT / "data" / "wave2_track3_uv_giant_audit.json"
    out_csv = REPO_ROOT / "data" / "wave2_track3_uv_giant_audit.csv"
    out_json.write_text(json.dumps({"n_targets": len(ordered), "results": ordered}, indent=2))

    rows: List[Dict[str, Any]] = []
    for r in ordered:
        v = r.get("veto") or {}
        g = r.get("galex") or {}
        sfd = r.get("sfd") or {}
        xr = r.get("xray") or {}
        sb = r.get("simbad") or {}
        rows.append({
            "bench_id": r.get("bench_id"),
            "source_id": r.get("source_id"),
            "channel": r.get("channel"),
            "ra": r.get("ra"),
            "dec": r.get("dec"),
            "phot_g_mean_mag": r.get("phot_g_mean_mag"),
            "bp_rp": r.get("bp_rp"),
            "parallax": r.get("parallax"),
            "m1_msun": r.get("m1_msun"),
            "m2_med_msun": r.get("m2_med_msun"),
            "m2_p05_msun": r.get("m2_p05_msun"),
            "period_med_d": r.get("period_med_d"),
            "ecc_med": r.get("ecc_med"),
            "rv_verdict": r.get("rv_verdict"),
            "in_gaia_dr3_tbooc": r.get("in_gaia_dr3_tbooc"),
            "uv_ir_status": v.get("uv_ir_status"),
            "delta_bic_uv_ir_nominal": v.get("delta_bic_uv_ir_nominal"),
            "delta_bic_uv_ir_conservative": v.get("delta_bic_uv_ir_conservative"),
            "best_h1_template_conservative": v.get("best_h1_template_conservative"),
            "uv_excess_sigma": v.get("uv_excess_sigma"),
            "uv_obs_to_h0_ratio_max": v.get("uv_obs_to_h0_ratio_max"),
            "av_nom_mag": v.get("av_nom_mag"),
            "av_cons_mag": v.get("av_cons_mag"),
            "av_sfd_max": sfd.get("av_sfd_max"),
            "has_uv_constraint": v.get("has_uv_constraint"),
            "n_uv_detections": v.get("n_uv_detections"),
            "n_uv_upper_limits": v.get("n_uv_upper_limits"),
            "uv_bands_used": ",".join(v.get("uv_bands_used") or []),
            "galex_in_footprint": g.get("in_galex_footprint"),
            "galex_fuv_mag": g.get("fuv_mag_ab"),
            "galex_nuv_mag": g.get("nuv_mag_ab"),
            "galex_fuv_ul": g.get("fuv_ul_ab"),
            "galex_nuv_ul": g.get("nuv_ul_ab"),
            "xray_detected": xr.get("xray_detected"),
            "xray_hits_n": len(xr.get("hits") or []),
            "simbad_main_id": (sb.get("matches") or [{}])[0].get("main_id") if isinstance(sb, dict) and sb.get("matches") else None,
            "simbad_otype": (sb.get("matches") or [{}])[0].get("otype") if isinstance(sb, dict) and sb.get("matches") else None,
            "error": r.get("error"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("\n=== TRACK 3 EVOLVED-GIANT UV UNLOCK SUMMARY ===")
    print(df.groupby(["channel", "uv_ir_status"]).size().unstack(fill_value=0).to_string())
    print("\nOverall status counts:")
    print(df["uv_ir_status"].value_counts().to_string())

    unlocked = df[df["uv_ir_status"] == "DARK_UV_IR_CONFIRMED"].sort_values("m2_med_msun", ascending=False)
    print(f"\n>>> DARK_UV_IR_CONFIRMED GIANTS: {len(unlocked)}")
    if not unlocked.empty:
        cols_show = [
            "source_id", "channel", "m2_med_msun", "m2_p05_msun", "period_med_d",
            "delta_bic_uv_ir_nominal", "delta_bic_uv_ir_conservative", "av_cons_mag",
            "uv_bands_used", "in_gaia_dr3_tbooc", "xray_detected", "simbad_otype",
        ]
        print(unlocked[cols_show].head(25).to_string(index=False))

    refuted = df[df["uv_ir_status"] == "REFUTED_HOT_UV_COMPANION"].sort_values("uv_excess_sigma", ascending=False)
    print(f"\n>>> REFUTED_HOT_UV_COMPANION GIANTS: {len(refuted)}")
    if not refuted.empty:
        cols_r = [
            "source_id", "channel", "m2_med_msun", "uv_excess_sigma",
            "delta_bic_uv_ir_nominal", "uv_bands_used", "galex_fuv_mag", "galex_nuv_mag", "simbad_otype",
        ]
        print(refuted[cols_r].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
