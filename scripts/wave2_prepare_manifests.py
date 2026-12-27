#!/usr/bin/env python3
"""Prepare Wave 2 manifests for Track 3 (UV-unlock giants), Track 1 (Super-Chandrasekhar MS), and Track 2 (Remaining BH pool)."""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(30)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import query_gaia_dr3_tbooc_batch
from nihan_mass_lab.gaia_client import query_gaia_dr4_catalog_batch, tap_query

OUT_DIR = Path(os.environ.get("NIHAN_WAVE2_SCRATCH", str(Path(__file__).resolve().parent.parent / "data" / "wave2_cache")))


def _clean_val(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if pd.isna(v):
        return None
    return v


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 0. Load exclusion sets (Wave 1 568 targets + benchmark_catalog)
    # ------------------------------------------------------------------
    bench_cat = pd.read_parquet(REPO_ROOT / "harness" / "benchmark_catalog.parquet")
    wave1_cat = pd.read_parquet(REPO_ROOT / "data" / "discovery_catalog.parquet")
    bench_sids = set(bench_cat["source_id"].astype(int).tolist())
    wave1_sids = set(wave1_cat["source_id"].astype(int).tolist())
    exclude_sids = bench_sids | wave1_sids
    print(f"Exclusion pool: {len(bench_sids)} benchmark + {len(wave1_sids)} Wave 1 = {len(exclude_sids)} unique source_ids.")

    # ------------------------------------------------------------------
    # 1. Track 3: Reuse existing manifest if present, else build
    # ------------------------------------------------------------------
    t3_path = OUT_DIR / "track3_manifest.json"
    if t3_path.exists() and t3_path.stat().st_size > 1000:
        t3_targets = json.loads(t3_path.read_text())["targets"]
        print(f"Reusing existing Track 3 manifest ({len(t3_targets)} targets) from {t3_path}")
    else:
        crit = pd.read_csv(REPO_ROOT / "data" / "critic_audit_summary.csv")
        uncon = crit[crit["sed_status"] == "SED_UNCONSTRAINED"].copy()
        astrom_ok = (uncon["loto_pass"] == True) & (uncon["final_tier"] != "REFUTED")
        ch0_t3 = uncon[(uncon["channel"] == "channel_0") & astrom_ok].copy()
        forced_ch0 = uncon[uncon["source_id"].isin([4104288482014341760, 5865791558052015872])]
        ch0_t3 = pd.concat([ch0_t3, forced_ch0]).drop_duplicates(subset=["source_id"])
        bh_t3 = uncon[(uncon["channel"] == "channel_b_bh") & astrom_ok].sort_values("m2_med_msun", ascending=False).copy()
        ns_t3_all = uncon[
            (uncon["channel"] == "channel_b_ns")
            & astrom_ok
            & (uncon["m2_med_msun"] >= 1.45)
        ].copy()
        ns_t3_all["is_gold_rv"] = (ns_t3_all["rv_verdict"] == "GOLD_JOINT_ASTRO_RV_CONFIRMED").astype(int)
        ns_t3 = ns_t3_all.sort_values(["is_gold_rv", "m2_med_msun"], ascending=[False, False]).head(60).copy()
        t3_df = pd.concat([ch0_t3, bh_t3, ns_t3], ignore_index=True).drop_duplicates(subset=["source_id"])
        t3_sids = [int(x) for x in t3_df["source_id"].tolist()]
        gs_t3 = query_gaia_dr4_catalog_batch(
            "gaiadr4.gaia_source",
            t3_sids,
            columns="source_id, parallax, parallax_error, phot_g_mean_mag, bp_rp, ag_gspphot, teff_gspphot, logg_gspphot",
        ).get("df", pd.DataFrame())
        gs_t3_map = {int(r["source_id"]): r.to_dict() for _, r in gs_t3.iterrows()} if not gs_t3.empty else {}
        dr3_t3_map = query_gaia_dr3_tbooc_batch(t3_sids)
        t3_targets = []
        for _, r in t3_df.iterrows():
            sid = int(r["source_id"])
            ginfo = gs_t3_map.get(sid, {})
            t3_targets.append({
                "bench_id": str(r["bench_id"]),
                "source_id": sid,
                "channel": str(r["channel"]),
                "ra": _clean_val(r["ra"]),
                "dec": _clean_val(r["dec"]),
                "phot_g_mean_mag": _clean_val(r["phot_g_mean_mag"]),
                "bp_rp": _clean_val(r["bp_rp"]),
                "m1_msun": _clean_val(r["m1_msun"]),
                "m2_med_msun": _clean_val(r["m2_med_msun"]),
                "m2_p05_msun": _clean_val(r["m2_p05_msun"]),
                "period_med_d": _clean_val(r["period_med_d"]),
                "ecc_med": _clean_val(r["ecc_med"]),
                "rv_verdict": str(r["rv_verdict"]),
                "parallax": _clean_val(ginfo.get("parallax")),
                "parallax_error": _clean_val(ginfo.get("parallax_error")),
                "ag_gspphot": _clean_val(ginfo.get("ag_gspphot")),
                "teff_gspphot": _clean_val(ginfo.get("teff_gspphot")),
                "logg_gspphot": _clean_val(ginfo.get("logg_gspphot")),
                "in_gaia_dr3_tbooc": sid in dr3_t3_map,
            })
        t3_path.write_text(json.dumps({"targets": t3_targets}, indent=2))
        print(f"Saved Track 3 manifest ({len(t3_targets)} targets) -> {t3_path}")

    # ------------------------------------------------------------------
    # 2. Track 1 & Track 2 via clean 2-table join (nss_masses JOIN nss_two_body_orbit)
    # ------------------------------------------------------------------
    t1_cache = OUT_DIR / "raw_t1.parquet"
    if t1_cache.exists():
        df_t1 = pd.read_parquet(t1_cache)
        print(f"Loaded cached Track 1 raw Gaia DR4 rows: {len(df_t1)}")
    else:
        print("Querying ESA Gaia DR4 TAP for Track 1 (Super-Chandrasekhar pool, M2 >= 1.40)...")
        q_t1 = (
            "SELECT TOP 2500 m.source_id, m.m1, m.m2, m.fluxratio, "
            "t.solution_type, t.ra, t.dec, t.parallax, t.parallax_error, "
            "t.period, t.eccentricity, t.inclination, t.semi_major_axis, "
            "t.significance, t.gof, t.astrometric_n_obs_al, t.astrometric_n_good_obs_al, t.rv_used, "
            "t.semi_amplitude_primary, t.semi_amplitude_primary_error "
            "FROM gaiadr4.nss_masses m "
            "JOIN gaiadr4.nss_two_body_orbit t ON m.source_id = t.source_id "
            "WHERE t.solution_type IN ('Orbital', 'AstroSpectroSB1') "
            "AND t.gof < 10.0 "
            "AND t.parallax > 0.25 "
            "AND (t.parallax / t.parallax_error) > 10.0 "
            "AND m.m2 >= 1.40 "
            "AND (m.fluxratio IS NULL OR m.fluxratio < 0.05) "
            "ORDER BY m.m2 DESC, t.significance DESC"
        )
        df_t1 = tap_query(q_t1, timeout=90, max_retries=6)
        df_t1.to_parquet(t1_cache, index=False)
        print(f"Track 1 raw Gaia DR4 rows returned: {len(df_t1)}")

    t2_cache = OUT_DIR / "raw_t2.parquet"
    if t2_cache.exists():
        df_t2 = pd.read_parquet(t2_cache)
        print(f"Loaded cached Track 2 raw Gaia DR4 rows: {len(df_t2)}")
    else:
        print("Querying ESA Gaia DR4 TAP for Track 2 (Complete Remaining BH pool, M2 >= 3.0)...")
        q_t2 = (
            "SELECT TOP 1000 m.source_id, m.m1, m.m2, m.fluxratio, "
            "t.solution_type, t.ra, t.dec, t.parallax, t.parallax_error, "
            "t.period, t.eccentricity, t.inclination, t.semi_major_axis, "
            "t.significance, t.gof, t.astrometric_n_obs_al, t.astrometric_n_good_obs_al, t.rv_used, "
            "t.semi_amplitude_primary, t.semi_amplitude_primary_error "
            "FROM gaiadr4.nss_masses m "
            "JOIN gaiadr4.nss_two_body_orbit t ON m.source_id = t.source_id "
            "WHERE t.solution_type IN ('Orbital', 'AstroSpectroSB1') "
            "AND t.gof < 10.0 "
            "AND t.parallax > 0.15 "
            "AND (t.parallax / t.parallax_error) > 8.0 "
            "AND m.m2 >= 3.0 "
            "AND (m.fluxratio IS NULL OR m.fluxratio < 0.05) "
            "ORDER BY m.m2 DESC, t.significance DESC"
        )
        df_t2 = tap_query(q_t2, timeout=90, max_retries=6)
        df_t2.to_parquet(t2_cache, index=False)
        print(f"Track 2 raw Gaia DR4 rows returned: {len(df_t2)}")

    # Exclude benchmark + Wave 1 + bh_two_body_orbit cl=1/3 (note benchmark_catalog already holds cl=1/3)
    bh_cl13: set[int] = set()
    bh_cache = REPO_ROOT / "cache" / "bh_two_body_orbit_dr4.parquet"
    if bh_cache.exists():
        bh_tbl = pd.read_parquet(bh_cache)
        bh_cl13 = set(bh_tbl[bh_tbl["confidence_level"].isin([1, 3])]["source_id"].astype(int).tolist())
    else:
        try:
            bh_tbl = tap_query("SELECT source_id, confidence_level FROM gaiadr4.bh_two_body_orbit", timeout=45, max_retries=4)
            bh_cl13 = set(bh_tbl[bh_tbl["confidence_level"].isin([1, 3])]["source_id"].astype(int).tolist())
        except Exception as exc:
            print(f"WARN live bh_two_body_orbit query skipped ({exc}); benchmark_catalog.parquet already covers cl=1/3.")
    exclude_all = exclude_sids | bh_cl13

    df_t1["source_id"] = df_t1["source_id"].astype(int)
    df_t2["source_id"] = df_t2["source_id"].astype(int)
    df_t1 = df_t1[~df_t1["source_id"].isin(exclude_all)].drop_duplicates(subset=["source_id"]).copy()
    df_t2 = df_t2[~df_t2["source_id"].isin(exclude_all)].drop_duplicates(subset=["source_id"]).copy()
    print(f"After excluding Wave 1 + benchmark + cl=1/3: Track 1 pool={len(df_t1)}, Track 2 BH pool={len(df_t2)}")

    # Batch join gaiadr4.gaia_source photometry + RV across union of Track 1 & Track 2
    union_sids = sorted(set(df_t1["source_id"].tolist()) | set(df_t2["source_id"].tolist()))
    print(f"Joining gaiadr4.gaia_source for {len(union_sids)} unique candidates...")
    gs_cache = OUT_DIR / "raw_gs_t12.parquet"
    if gs_cache.exists():
        gs_df = pd.read_parquet(gs_cache)
        print(f"Loaded cached gaia_source rows: {len(gs_df)}")
    else:
        gs_res = query_gaia_dr4_catalog_batch(
            "gaiadr4.gaia_source",
            union_sids,
            columns=(
                "source_id, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, "
                "distance_gspphot, radial_velocity, radial_velocity_error, "
                "rv_nb_transits, rv_renormalised_gof, rv_assumed_sb2, unreliable_astrometry"
            ),
            chunk_size=250,
        )
        gs_df = gs_res.get("df", pd.DataFrame())
        if not gs_df.empty:
            gs_df["source_id"] = gs_df["source_id"].astype(int)
            gs_df = gs_df.drop_duplicates(subset=["source_id"])
            gs_df.to_parquet(gs_cache, index=False)
            print(f"Fetched and cached gaia_source rows: {len(gs_df)}")
    for opt_col in ("ag_gspphot", "teff_gspphot", "logg_gspphot"):
        if opt_col not in gs_df.columns:
            gs_df[opt_col] = np.nan
    df_t1 = df_t1.merge(gs_df, on="source_id", how="inner")
    df_t2 = df_t2.merge(gs_df, on="source_id", how="inner")

    # Apply Track 1 photometric & Main-Sequence/Subgiant/low-mass primary filter locally in Python
    df_t1["m_g_abs"] = df_t1["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(1e-4, df_t1["parallax"]) / 100.0)
    df_t1 = df_t1[
        (df_t1["phot_g_mean_mag"] <= 16.5)
        & ((df_t1["m_g_abs"] > 3.2) | (df_t1["m1"] <= 1.25))
        & (df_t1["unreliable_astrometry"].astype(str).str.lower() != "true")
    ].copy()
    print(f"Track 1 qualifying Super-Chandra MS/low-mass primaries (G<=16.5, M_G>3.2 or m1<=1.25): {len(df_t1)}")

    df_t2["m_g_abs"] = df_t2["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(1e-4, df_t2["parallax"]) / 100.0)
    df_t2 = df_t2[df_t2["unreliable_astrometry"].astype(str).str.lower() != "true"].copy()
    print(f"Track 2 qualifying unscanned BH-mass candidates (M2>=3.0): {len(df_t2)}")

    # Check Gaia DR3 nss_two_body_orbit membership for prioritization (prioritize ALL M2>=2.0 + DR4-only)
    all_t12_sids = sorted(set(df_t1["source_id"].tolist()) | set(df_t2["source_id"].tolist()))
    print(f"Checking Gaia DR3 nss_two_body_orbit membership across {len(all_t12_sids)} unique Track 1/2 candidates...")
    dr3_t12_map = query_gaia_dr3_tbooc_batch(all_t12_sids, chunk_size=250)
    print(f"Found {len(dr3_t12_map)} candidates already in Gaia DR3 nss_two_body_orbit; {len(all_t12_sids) - len(dr3_t12_map)} are Gaia DR4-only.")

    df_t1["in_gaia_dr3_tbooc"] = df_t1["source_id"].isin(dr3_t12_map)
    df_t1["is_mass_gap_or_bh"] = (df_t1["m2"] >= 2.0).astype(int)
    df_t1["is_dr4_only"] = (~df_t1["in_gaia_dr3_tbooc"]).astype(int)
    df_t1 = df_t1.sort_values(
        ["is_mass_gap_or_bh", "is_dr4_only", "significance", "m2"],
        ascending=[False, False, False, False],
    )
    t1_sel = df_t1.head(520).copy()
    t1_sel["channel"] = "wave2_track1_super_chandra_ms"
    t1_sids = set(t1_sel["source_id"].tolist())

    df_t2["in_gaia_dr3_tbooc"] = df_t2["source_id"].isin(dr3_t12_map)
    t2_sel = df_t2[~df_t2["source_id"].isin(t1_sids)].copy()
    t2_sel["channel"] = "wave2_track2_remaining_bh"

    comb = pd.concat([t1_sel, t2_sel], ignore_index=True)
    comb_sids = comb["source_id"].astype(int).tolist()
    sp_res = query_gaia_dr4_catalog_batch(
        "gaiadr4.spurious_signal",
        comb_sids,
        columns="source_id, astro_scanangle_sig35",
        chunk_size=200,
    )
    sp_map = {}
    if sp_res.get("df") is not None and not sp_res["df"].empty:
        sp_map = {int(r["source_id"]): _clean_val(r["astro_scanangle_sig35"]) for _, r in sp_res["df"].iterrows()}

    rvs_map = {}
    for _, r in comb.iterrows():
        rvs_map[int(r["source_id"])] = {
            "semi_amplitude_primary": _clean_val(r.get("semi_amplitude_primary")),
            "semi_amplitude_primary_error": _clean_val(r.get("semi_amplitude_primary_error")),
        }

    targets_12 = []
    for _, r in comb.iterrows():
        sid = int(r["source_id"])
        ch = str(r["channel"])
        rv_ent = rvs_map.get(sid, {})
        targets_12.append({
            "bench_id": f"{ch}_{sid}",
            "source_id": sid,
            "channel": ch,
            "cat_solution_type": str(r["solution_type"]),
            "ra": _clean_val(r["ra"]),
            "dec": _clean_val(r["dec"]),
            "parallax": _clean_val(r["parallax"]),
            "parallax_error": _clean_val(r["parallax_error"]),
            "phot_g_mean_mag": _clean_val(r["phot_g_mean_mag"]),
            "phot_bp_mean_mag": _clean_val(r["phot_bp_mean_mag"]),
            "phot_rp_mean_mag": _clean_val(r["phot_rp_mean_mag"]),
            "bp_rp": _clean_val(r["bp_rp"]),
            "m_g_abs": _clean_val(r["m_g_abs"]),
            "m1_msun": _clean_val(r["m1"]) or 1.0,
            "cat_m2_msun": _clean_val(r["m2"]),
            "gaia_fluxratio": _clean_val(r["fluxratio"]),
            "cat_period": _clean_val(r["period"]),
            "cat_ecc": _clean_val(r["eccentricity"]),
            "cat_significance": _clean_val(r["significance"]),
            "cat_gof": _clean_val(r["gof"]),
            "rv_used": _clean_val(r["rv_used"]),
            "ag_gspphot": _clean_val(r["ag_gspphot"]),
            "teff_gspphot": _clean_val(r["teff_gspphot"]),
            "logg_gspphot": _clean_val(r["logg_gspphot"]),
            "radial_velocity": _clean_val(r["radial_velocity"]),
            "radial_velocity_error": _clean_val(r["radial_velocity_error"]),
            "rv_nb_transits": _clean_val(r["rv_nb_transits"]),
            "rv_renormalised_gof": _clean_val(r["rv_renormalised_gof"]),
            "rv_assumed_sb2": _clean_val(r["rv_assumed_sb2"]),
            "astro_scanangle_sig35": sp_map.get(sid),
            "semi_amplitude_primary": rv_ent.get("semi_amplitude_primary"),
            "semi_amplitude_primary_error": rv_ent.get("semi_amplitude_primary_error"),
            "in_gaia_dr3_tbooc": bool(r["in_gaia_dr3_tbooc"]),
        })

    (OUT_DIR / "tracks12_manifest.json").write_text(json.dumps({"targets": targets_12}, indent=2))
    print("\n=== WAVE 2 MANIFEST SUMMARY ===")
    print(f"Track 1 (Super-Chandra MS): {len(t1_sel)} targets (M2>=2.0: {int((t1_sel['m2']>=2.0).sum())}, DR4-only: {int((~t1_sel['in_gaia_dr3_tbooc']).sum())})")
    print(f"Track 2 (Remaining BH >=3): {len(t2_sel)} targets (DR4-only: {int((~t2_sel['in_gaia_dr3_tbooc']).sum())})")
    print(f"Total Tracks 1+2 to fetch/score: {len(targets_12)}")
    print(f"Track 3 (Wave 1 Giant UV Unlock): {len(t3_targets)}")


if __name__ == "__main__":
    main()
