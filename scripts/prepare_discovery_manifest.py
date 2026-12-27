"""Build the Phase 2 full-sky discovery manifest across Channels 0, A, and B (strictly excluding benchmark IDs)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.gaia_client import tap_query

OUT_DIR = Path(os.environ.get("NIHAN_PHASE2_DIR", REPO_ROOT / "cache" / "phase2"))
OUT_MANIFEST = OUT_DIR / "discovery_manifest.json"

MAX_SOURCE_ID = 6917529027641081856  # 2^62 * 1.5 ~ max Gaia DR4 HEALPix*2^35 source_id


def _chunked_in_query(table: str, cols: str, sids: List[int], chunk_size: int = 200) -> pd.DataFrame:
    frames = []
    for i in range(0, len(sids), chunk_size):
        chunk = ",".join(str(int(s)) for s in sids[i : i + chunk_size])
        q = f"SELECT {cols} FROM {table} WHERE source_id IN ({chunk})"
        try:
            df = tap_query(q, timeout=45, max_retries=4)
            if not df.empty:
                frames.append(df)
        except Exception as exc:
            print(f"WARN chunked query on {table} chunk {i}: {exc}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _estimate_m1(bp_rp: float) -> float:
    if not np.isfinite(bp_rp):
        return 1.0
    return float(max(0.55, min(2.2, 1.35 - 0.35 * bp_rp)))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_cat = pd.read_parquet(REPO_ROOT / "harness" / "benchmark_catalog.parquet")
    bench_sids = set(bench_cat["source_id"].astype(int).tolist())
    print(f"Loaded {len(bench_sids)} benchmark source_ids to exclude.")

    # 1. Channel 0: All 29 confidence_level = 2 unrefuted candidates
    print("Querying Channel 0 (gaiadr4.bh_two_body_orbit confidence_level = 2)...")
    try:
        ch0 = tap_query("SELECT * FROM gaiadr4.bh_two_body_orbit WHERE confidence_level = 2", timeout=35, max_retries=4)
    except Exception as exc:
        print(f"WARN live Channel 0 failed ({exc}); using cached DR4 bh_two_body_orbit_dr4.parquet")
        bh_cache = Path(os.environ.get("NIHAN_CACHE_DIR", REPO_ROOT / "cache")) / "bh_two_body_orbit_dr4.parquet"
        bh_all = pd.read_parquet(bh_cache)
        ch0 = bh_all[bh_all["confidence_level"] == 2].copy()
    ch0["channel"] = "channel_0"
    print(f"Channel 0 rows: {len(ch0)}")

    # 2. Channel B BH + NS from nss_masses + nss_two_body_orbit
    print("Querying Channel B (BH m2 >= 3.0 & NS 1.2 <= m2 < 3.0)...")
    q_bh = (
        "SELECT m.source_id, m.m1, m.m2, m.fluxratio, t.solution_type, t.ra, t.dec, "
        "t.parallax, t.parallax_error, t.period, t.eccentricity, t.inclination, "
        "t.semi_major_axis, t.significance, t.gof, t.astrometric_n_obs_al, "
        "t.astrometric_n_good_obs_al, t.rv_used "
        "FROM gaiadr4.nss_masses m JOIN gaiadr4.nss_two_body_orbit t ON m.source_id = t.source_id "
        "WHERE m.m2 >= 3.0 AND (m.fluxratio IS NULL OR m.fluxratio < 0.05) "
        "AND t.gof < 10.0 AND t.significance > 18.0 AND t.parallax > 0.25 "
        "AND t.solution_type NOT IN ('EclipsingBinary', 'SB2', 'EclipsingSpectroSB2', 'OrbitalPoorlyConstrained')"
    )
    chb_bh = tap_query(q_bh, timeout=55, max_retries=5)
    chb_bh["channel"] = "channel_b_bh"
    print(f"Channel B BH raw rows: {len(chb_bh)}")

    q_ns = (
        "SELECT TOP 300 m.source_id, m.m1, m.m2, m.fluxratio, t.solution_type, t.ra, t.dec, "
        "t.parallax, t.parallax_error, t.period, t.eccentricity, t.inclination, "
        "t.semi_major_axis, t.significance, t.gof, t.astrometric_n_obs_al, "
        "t.astrometric_n_good_obs_al, t.rv_used "
        "FROM gaiadr4.nss_masses m JOIN gaiadr4.nss_two_body_orbit t ON m.source_id = t.source_id "
        "WHERE m.m2 >= 1.2 AND m.m2 < 3.0 AND (m.fluxratio IS NULL OR m.fluxratio < 0.05) "
        "AND t.gof < 10.0 AND t.significance > 35.0 AND t.parallax > 0.6 "
        "AND t.parallax / t.parallax_error > 15.0 "
        "AND t.solution_type NOT IN ('EclipsingBinary', 'SB2', 'EclipsingSpectroSB2', 'OrbitalPoorlyConstrained') "
        "ORDER BY t.significance DESC"
    )
    chb_ns = tap_query(q_ns, timeout=55, max_retries=5)
    chb_ns["channel"] = "channel_b_ns"
    print(f"Channel B NS raw rows: {len(chb_ns)}")

    # 3. Channel A1: nss_acceleration_astro (DPAC-missed long-period/high-e non-linear accelerations)
    print("Querying Channel A1 (nss_acceleration_astro across 8 HEALPix source_id slices)...")
    acc_frames = []
    edges = np.linspace(0, MAX_SOURCE_ID, 9, dtype=np.int64)
    for lo, hi in zip(edges[:-1], edges[1:]):
        q_acc = (
            "SELECT TOP 40 source_id, solution_type, ra, dec, parallax, parallax_error, "
            "significance, gof, ruwe, blended, tuwe "
            f"FROM gaiadr4.nss_acceleration_astro WHERE source_id BETWEEN {int(lo)} AND {int(hi)} "
            "AND significance > 40.0 AND gof < 8.0 AND parallax > 0.8 "
            "AND parallax / parallax_error > 20.0 AND blended = 0"
        )
        try:
            df_a = tap_query(q_acc, timeout=40, max_retries=3)
            if not df_a.empty:
                acc_frames.append(df_a)
        except Exception as exc:
            print(f"WARN Channel A1 slice [{lo}, {hi}] failed: {exc}")
    cha_acc = pd.concat(acc_frames, ignore_index=True) if acc_frames else pd.DataFrame()
    if not cha_acc.empty:
        cha_acc = cha_acc.sort_values("significance", ascending=False).head(180).copy()
        cha_acc["channel"] = "channel_a_acc"
    print(f"Channel A1 acceleration rows: {len(cha_acc)}")

    # 4. Channel A2: gaia_source high-RUWE bright nearby stars across 8 bounded HEALPix windows
    print("Querying Channel A2 (gaia_source high-RUWE across 8 HEALPix windows)...")
    ruwe_frames = []
    for lo in edges[:-1]:
        hi = lo + 40000000000000000  # ~5% slice per octant -> fast <10s index scan
        q_rw = (
            "SELECT TOP 35 source_id, ra, dec, parallax, parallax_over_error, ruwe, "
            "phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, "
            "astrometry_origin, unreliable_astrometry, ipd_frac_multi_peak, rv_assumed_sb2 "
            f"FROM gaiadr4.gaia_source WHERE source_id BETWEEN {int(lo)} AND {int(hi)} "
            "AND ruwe BETWEEN 2.2 AND 10.0 AND phot_g_mean_mag < 14.0 "
            "AND parallax > 1.2 AND parallax_over_error > 25.0 "
            "AND astrometry_origin = 'all_source_astrometry' "
            "AND unreliable_astrometry = 'false' AND ipd_frac_multi_peak <= 2"
        )
        try:
            df_r = tap_query(q_rw, timeout=40, max_retries=3)
            if not df_r.empty:
                ruwe_frames.append(df_r)
        except Exception as exc:
            print(f"WARN Channel A2 slice [{lo}, {hi}] failed: {exc}")
    cha_ruwe = pd.concat(ruwe_frames, ignore_index=True) if ruwe_frames else pd.DataFrame()
    if not cha_ruwe.empty:
        if "rv_assumed_sb2" in cha_ruwe.columns:
            cha_ruwe = cha_ruwe[cha_ruwe["rv_assumed_sb2"].astype(str).str.lower() != "true"]
        cha_ruwe["channel"] = "channel_a_ruwe"
    print(f"Channel A2 high-RUWE rows: {len(cha_ruwe)}")

    # Filter Channel A1 and A2 strictly against nss_two_body_orbit (must be absent from DPAC orbit catalog)
    cha_sids = sorted(
        set(
            (cha_acc["source_id"].astype(int).tolist() if not cha_acc.empty else [])
            + (cha_ruwe["source_id"].astype(int).tolist() if not cha_ruwe.empty else [])
        )
    )
    if cha_sids:
        in_tbo_df = _chunked_in_query("gaiadr4.nss_two_body_orbit", "source_id", cha_sids, chunk_size=250)
        tbo_sids = set(in_tbo_df["source_id"].astype(int).tolist()) if not in_tbo_df.empty else set()
        print(f"Channel A overlap with nss_two_body_orbit removed: {len(tbo_sids)}")
        if not cha_acc.empty:
            cha_acc = cha_acc[~cha_acc["source_id"].astype(int).isin(tbo_sids)].copy()
        if not cha_ruwe.empty:
            cha_ruwe = cha_ruwe[~cha_ruwe["source_id"].astype(int).isin(tbo_sids)].copy()

    # Combine with priority order (Channel 0 > Channel B BH > Channel B NS > Channel A Acc > Channel A RUWE)
    pool_dfs = [df for df in [ch0, chb_bh, chb_ns, cha_acc, cha_ruwe] if not df.empty]
    all_sids = sorted(
        {
            int(s)
            for df in pool_dfs
            for s in df["source_id"].astype(int).tolist()
            if int(s) not in bench_sids
        }
    )
    print(f"Unique non-benchmark candidate source_ids prior to Gaia photometry & spurious_signal join: {len(all_sids)}")

    # Join gaia_source photometry/ruwe and spurious_signal scanangle_sig35
    gs_df = _chunked_in_query(
        "gaiadr4.gaia_source",
        "source_id, ra, dec, parallax, ruwe, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, astrometry_origin, unreliable_astrometry",
        all_sids,
        chunk_size=200,
    ).drop_duplicates("source_id")
    sp_df = _chunked_in_query(
        "gaiadr4.spurious_signal",
        "source_id, astro_scanangle_sig35",
        all_sids,
        chunk_size=200,
    ).drop_duplicates("source_id")

    gs_map = gs_df.set_index("source_id").to_dict(orient="index") if not gs_df.empty else {}
    sp_map = sp_df.set_index("source_id")["astro_scanangle_sig35"].to_dict() if not sp_df.empty else {}

    seen: Dict[int, dict] = {}
    for df in pool_dfs:
        for _, r in df.iterrows():
            sid = int(r["source_id"])
            if sid in bench_sids:
                continue
            ch = str(r["channel"])
            if sid in seen:
                if ch not in seen[sid]["all_channels"]:
                    seen[sid]["all_channels"].append(ch)
                continue

            gs = gs_map.get(sid, {})
            sig35 = float(sp_map.get(sid, r.get("astro_scanangle_sig35", 0.0)))
            if not np.isfinite(sig35):
                sig35 = 0.0
            sig_nss = float(r["significance"]) if pd.notna(r.get("significance")) else 0.0
            gmag = float(gs.get("phot_g_mean_mag", r.get("phot_g_mean_mag", np.nan)))

            # Channel 0 is NEVER pre-vetoed (audit all 29 cl=2 targets)
            if ch != "channel_0":
                if not np.isfinite(gmag) or gmag > 16.5:
                    continue
                if sig35 > 12.0 and (ch.startswith("channel_a") or sig_nss < 25.0):
                    continue
                if str(gs.get("unreliable_astrometry", "false")).lower() == "true":
                    continue

            bp_mag = float(gs.get("phot_bp_mean_mag", r.get("phot_bp_mean_mag", np.nan)))
            rp_mag = float(gs.get("phot_rp_mean_mag", r.get("phot_rp_mean_mag", np.nan)))
            bp_rp = float(gs.get("bp_rp", r.get("bp_rp", np.nan)))
            if not np.isfinite(bp_rp):
                bp_rp = 1.0
            m1_val = float(r["m1"]) if pd.notna(r.get("m1")) else _estimate_m1(bp_rp)
            plx = float(gs.get("parallax", r.get("parallax", 1.0)))

            seen[sid] = {
                "bench_id": f"{ch}_{sid}",
                "source_id": sid,
                "channel": ch,
                "all_channels": [ch],
                "name": str(r.get("gaia_black_hole_name", f"DR4_{sid}")),
                "ra": float(gs.get("ra", r["ra"])),
                "dec": float(gs.get("dec", r["dec"])),
                "parallax": plx,
                "phot_g_mean_mag": gmag if np.isfinite(gmag) else 14.0,
                "phot_bp_mean_mag": bp_mag if np.isfinite(bp_mag) else float("nan"),
                "phot_rp_mean_mag": rp_mag if np.isfinite(rp_mag) else float("nan"),
                "bp_rp": bp_rp,
                "m1_msun": m1_val,
                "astro_scanangle_sig35": sig35,
                "ruwe": float(gs.get("ruwe", r.get("ruwe", 1.0))) if pd.notna(gs.get("ruwe", r.get("ruwe", 1.0))) else 1.0,
                "cat_solution_type": str(r.get("solution_type", "SingleStarHighRUWE")),
                "cat_period": float(r["period"]) if pd.notna(r.get("period")) else float("nan"),
                "cat_ecc": float(r["eccentricity"]) if pd.notna(r.get("eccentricity")) else float("nan"),
                "cat_m2": float(r["m2"]) if pd.notna(r.get("m2")) else float("nan"),
                "cat_fluxratio": float(r["fluxratio"]) if pd.notna(r.get("fluxratio")) else float("nan"),
                "cat_significance": sig_nss,
                "cat_gof": float(r["gof"]) if pd.notna(r.get("gof")) else float("nan"),
            }

    targets = list(seen.values())
    # Cap Channel B NS and Channel A to keep total discovery sweep ~500-650 high-value stars
    ch0_t = [t for t in targets if t["channel"] == "channel_0"]
    chb_bh_t = [t for t in targets if t["channel"] == "channel_b_bh"]
    chb_ns_t = sorted([t for t in targets if t["channel"] == "channel_b_ns"], key=lambda x: -x["cat_significance"])[:180]
    cha_acc_t = sorted([t for t in targets if t["channel"] == "channel_a_acc"], key=lambda x: -x["cat_significance"])[:120]
    cha_ruwe_t = sorted([t for t in targets if t["channel"] == "channel_a_ruwe"], key=lambda x: -x["ruwe"])[:120]
    final_targets = ch0_t + chb_bh_t + chb_ns_t + cha_acc_t + cha_ruwe_t

    assert len({t["source_id"] for t in final_targets} & bench_sids) == 0, "Benchmark overlap!"
    assert len(ch0_t) == 29, f"Expected 29 Channel 0 targets, got {len(ch0_t)}"

    OUT_MANIFEST.write_text(json.dumps({"targets": final_targets}, indent=2))
    print(f"Wrote {len(final_targets)} discovery targets to {OUT_MANIFEST}:")
    print(
        f"  channel_0={len(ch0_t)}, channel_b_bh={len(chb_bh_t)}, "
        f"channel_b_ns={len(chb_ns_t)}, channel_a_acc={len(cha_acc_t)}, channel_a_ruwe={len(cha_ruwe_t)}"
    )


if __name__ == "__main__":
    main()
