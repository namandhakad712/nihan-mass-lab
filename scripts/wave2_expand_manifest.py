#!/usr/bin/env python3
"""Complete Wave 2 Tracks 1 & 2 manifest with direct MS (m1<=1.25) query, full gaia_source recovery, and verified DR3 check."""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(30)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.gaia_client import tap_query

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


def chunked_tap_in(table: str, cols: str, sids: List[int], chunk_size: int = 150) -> pd.DataFrame:
    frames = []
    failed = 0
    for i in range(0, len(sids), chunk_size):
        chunk = sids[i : i + chunk_size]
        in_str = ",".join(str(int(s)) for s in chunk)
        q = f"SELECT {cols} FROM {table} WHERE source_id IN ({in_str})"
        ok = False
        for att in range(5):
            try:
                df = tap_query(q, timeout=45, max_retries=2)
                if not df.empty:
                    frames.append(df)
                ok = True
                break
            except Exception as exc:
                time.sleep(min(8.0, 1.5 * (att + 1)))
        if not ok:
            failed += 1
        time.sleep(0.25)
    print(f"  chunked_tap_in({table}): {len(sids)} sids -> {sum(len(f) for f in frames)} rows (failed_chunks={failed})")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bench_cat = pd.read_parquet(REPO_ROOT / "harness" / "benchmark_catalog.parquet")
    wave1_cat = pd.read_parquet(REPO_ROOT / "data" / "discovery_catalog.parquet")
    exclude_all = set(bench_cat["source_id"].astype(int).tolist()) | set(wave1_cat["source_id"].astype(int).tolist())
    bh_cache = REPO_ROOT / "cache" / "bh_two_body_orbit_dr4.parquet"
    if bh_cache.exists():
        bh_tbl = pd.read_parquet(bh_cache)
        exclude_all |= set(bh_tbl[bh_tbl["confidence_level"].isin([1, 3])]["source_id"].astype(int).tolist())

    # 1. Load cached raw_t1 (top 2500 M2>=1.40) and raw_t2 (top 1000 M2>=3.0)
    df_t1_all = pd.read_parquet(OUT_DIR / "raw_t1.parquet")
    df_t2 = pd.read_parquet(OUT_DIR / "raw_t2.parquet")

    # 2. Direct Super-Chandrasekhar Main-Sequence query (m1 <= 1.25 AND m2 >= 1.40)!
    t1_ms_cache = OUT_DIR / "raw_t1_ms.parquet"
    if t1_ms_cache.exists():
        df_t1_ms = pd.read_parquet(t1_ms_cache)
        print(f"Loaded cached Track 1 direct-MS rows (m1<=1.25, m2>=1.40): {len(df_t1_ms)}")
    else:
        print("Querying ESA Gaia DR4 TAP directly for MS/low-mass primaries (m1 <= 1.25, m2 >= 1.40)...")
        q_ms = (
            "SELECT TOP 1500 m.source_id, m.m1, m.m2, m.fluxratio, "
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
            "AND m.m1 <= 1.25 "
            "AND m.m2 >= 1.40 "
            "AND (m.fluxratio IS NULL OR m.fluxratio < 0.05) "
            "ORDER BY m.m2 DESC, t.significance DESC"
        )
        df_t1_ms = tap_query(q_ms, timeout=90, max_retries=6)
        df_t1_ms.to_parquet(t1_ms_cache, index=False)
        print(f"Fetched Track 1 direct-MS rows (m1<=1.25, m2>=1.40): {len(df_t1_ms)}")

    df_t1 = pd.concat([df_t1_ms, df_t1_all], ignore_index=True)
    df_t1["source_id"] = df_t1["source_id"].astype(int)
    df_t2["source_id"] = df_t2["source_id"].astype(int)
    df_t1 = df_t1[~df_t1["source_id"].isin(exclude_all)].drop_duplicates(subset=["source_id"]).copy()
    df_t2 = df_t2[~df_t2["source_id"].isin(exclude_all)].drop_duplicates(subset=["source_id"]).copy()
    print(f"Combined unscanned pools: Track 1={len(df_t1)} (m1<=1.25: {int((df_t1['m1']<=1.25).sum())}), Track 2 BH={len(df_t2)}")

    # 3. Prioritize gaia_source join on ALL m1<=1.25 + ALL m2>=2.5 (high-yield MS + all BH/Mass-Gap)
    t1_priority = df_t1[(df_t1["m1"] <= 1.25) | (df_t1["m2"] >= 2.2)].copy()
    union_sids = sorted(set(t1_priority["source_id"].tolist()) | set(df_t2["source_id"].tolist()))
    print(f"Priority union for gaia_source join: {len(union_sids)} unique source_ids")

    gs_cache = OUT_DIR / "raw_gs_t12.parquet"
    gs_existing = pd.read_parquet(gs_cache) if gs_cache.exists() else pd.DataFrame()
    if not gs_existing.empty:
        gs_existing["source_id"] = gs_existing["source_id"].astype(int)
        have_sids = set(gs_existing["source_id"].tolist())
    else:
        have_sids = set()
    need_sids = [s for s in union_sids if s not in have_sids]
    print(f"Already have {len(have_sids & set(union_sids))}/{len(union_sids)} gaia_source rows; fetching {len(need_sids)} missing...")
    if need_sids:
        gs_new = chunked_tap_in(
            "gaiadr4.gaia_source",
            (
                "source_id, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, "
                "distance_gspphot, radial_velocity, radial_velocity_error, "
                "rv_nb_transits, rv_renormalised_gof, rv_assumed_sb2, unreliable_astrometry"
            ),
            need_sids,
            chunk_size=150,
        )
        if not gs_new.empty:
            gs_new["source_id"] = gs_new["source_id"].astype(int)
            gs_df = pd.concat([gs_existing, gs_new], ignore_index=True).drop_duplicates(subset=["source_id"])
            gs_df.to_parquet(gs_cache, index=False)
        else:
            gs_df = gs_existing
    else:
        gs_df = gs_existing

    df_t1_j = t1_priority.merge(gs_df, on="source_id", how="inner")
    df_t2_j = df_t2.merge(gs_df, on="source_id", how="inner")

    df_t1_j["m_g_abs"] = df_t1_j["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(1e-4, df_t1_j["parallax"]) / 100.0)
    df_t1_q = df_t1_j[
        (df_t1_j["phot_g_mean_mag"] <= 16.5)
        & ((df_t1_j["m_g_abs"] > 3.2) | (df_t1_j["m1"] <= 1.25))
        & (df_t1_j["unreliable_astrometry"].astype(str).str.lower() != "true")
    ].copy()

    df_t2_j["m_g_abs"] = df_t2_j["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(1e-4, df_t2_j["parallax"]) / 100.0)
    df_t2_q = df_t2_j[df_t2_j["unreliable_astrometry"].astype(str).str.lower() != "true"].copy()
    print(f"Qualifying after photometry/reliability filter: Track 1 MS={len(df_t1_q)}, Track 2 BH={len(df_t2_q)}")

    # 4. Verified Gaia DR3 nss_two_body_orbit membership check (with explicit diagnostic!)
    all_q_sids = sorted(set(df_t1_q["source_id"].tolist()) | set(df_t2_q["source_id"].tolist()))
    print(f"Querying gaiadr3.nss_two_body_orbit across {len(all_q_sids)} qualifying targets...")
    dr3_df = chunked_tap_in("gaiadr3.nss_two_body_orbit", "source_id, nss_solution_type, period", all_q_sids, chunk_size=200)
    dr3_sids = set(dr3_df["source_id"].astype(int).tolist()) if not dr3_df.empty else set()
    print(f"Verified Gaia DR3 overlap: {len(dr3_sids)} in DR3, {len(all_q_sids) - len(dr3_sids)} Gaia DR4-only.")

    # 5. Select Track 1 (up to 480, prioritizing ALL M2>=2.0, then M_G>3.2 true MS, then DR4-only, then significance)
    df_t1_q["in_gaia_dr3_tbooc"] = df_t1_q["source_id"].isin(dr3_sids)
    df_t1_q["is_mass_gap_or_bh"] = (df_t1_q["m2"] >= 2.0).astype(int)
    df_t1_q["is_true_ms"] = (df_t1_q["m_g_abs"] > 3.2).astype(int)
    df_t1_q["is_dr4_only"] = (~df_t1_q["in_gaia_dr3_tbooc"]).astype(int)
    df_t1_q = df_t1_q.sort_values(
        ["is_mass_gap_or_bh", "is_true_ms", "is_dr4_only", "significance", "m2"],
        ascending=[False, False, False, False, False],
    )
    t1_sel = df_t1_q.head(480).copy()
    t1_sel["channel"] = "wave2_track1_super_chandra_ms"
    t1_sids = set(t1_sel["source_id"].tolist())

    # Track 2: ALL remaining qualifying BH-mass (M2 >= 3.0) not in Track 1
    df_t2_q["in_gaia_dr3_tbooc"] = df_t2_q["source_id"].isin(dr3_sids)
    t2_sel = df_t2_q[~df_t2_q["source_id"].isin(t1_sids)].copy()
    t2_sel["channel"] = "wave2_track2_remaining_bh"

    comb = pd.concat([t1_sel, t2_sel], ignore_index=True)
    comb_sids = comb["source_id"].astype(int).tolist()
    print(f"Querying gaiadr4.spurious_signal for {len(comb_sids)} selected Track 1+2 targets...")
    sp_df = chunked_tap_in("gaiadr4.spurious_signal", "source_id, astro_scanangle_sig35", comb_sids, chunk_size=200)
    sp_map = {int(r["source_id"]): _clean_val(r["astro_scanangle_sig35"]) for _, r in sp_df.iterrows()} if not sp_df.empty else {}

    targets_12 = []
    for _, r in comb.iterrows():
        sid = int(r["source_id"])
        ch = str(r["channel"])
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
            "radial_velocity": _clean_val(r.get("radial_velocity")),
            "radial_velocity_error": _clean_val(r.get("radial_velocity_error")),
            "rv_nb_transits": _clean_val(r.get("rv_nb_transits")),
            "rv_renormalised_gof": _clean_val(r.get("rv_renormalised_gof")),
            "rv_assumed_sb2": _clean_val(r.get("rv_assumed_sb2")),
            "astro_scanangle_sig35": sp_map.get(sid, 0.0) or 0.0,
            "semi_amplitude_primary": _clean_val(r.get("semi_amplitude_primary")),
            "semi_amplitude_primary_error": _clean_val(r.get("semi_amplitude_primary_error")),
            "in_gaia_dr3_tbooc": bool(r["in_gaia_dr3_tbooc"]),
        })

    (OUT_DIR / "tracks12_manifest.json").write_text(json.dumps({"targets": targets_12}, indent=2))
    print("\n=== EXPANDED WAVE 2 MANIFEST SUMMARY ===")
    print(f"Track 1 (Super-Chandra MS): {len(t1_sel)} targets | M_G>3.2: {int((t1_sel['m_g_abs']>3.2).sum())} | M2>=2.0: {int((t1_sel['m2']>=2.0).sum())} | DR4-only: {int((~t1_sel['in_gaia_dr3_tbooc']).sum())}")
    print(f"Track 2 (Remaining BH >=3): {len(t2_sel)} targets | M_G>3.2: {int((t2_sel['m_g_abs']>3.2).sum())} | DR4-only: {int((~t2_sel['in_gaia_dr3_tbooc']).sum())}")
    print(f"Total Tracks 1+2 to fetch & score: {len(targets_12)}")


if __name__ == "__main__":
    main()
