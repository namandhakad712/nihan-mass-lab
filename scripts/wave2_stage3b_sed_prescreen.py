import os
#!/usr/bin/env python3
"""Stage 3B: Reduce 640 Track 1/2 broad-band SEDs, run local Optical+2MASS+AllWISE dark-companion pre-screening,
and politely retry the 43 rate-limited Track 3 GALEX queries so Track 3 reaches 100/100 clean UV status."""
from __future__ import annotations

import json
import math
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(25)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import query_simbad_cone
from nihan_mass_lab.ir_veto import LAMBDA_UM, mag_to_mjy
from nihan_mass_lab.physics_solver import compute_ir_veto_physics
from nihan_mass_lab.uv_veto import (
    build_uv_sed_rows,
    compute_uv_ir_veto,
    fetch_galex_uv_photometry,
)

SHARD_BASE = Path(os.environ.get("NIHAN_WAVE2_SHARD_DIR", "data/wave2_shards"))
MANIFEST_T12 = Path("data/wave2_tracks12_manifest.json")
OUT_FINALISTS = Path("data/wave2_stage4_finalists.json")


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def retry_track3_galex_clean() -> None:
    t3_json = REPO_ROOT / "data" / "wave2_track3_uv_giant_audit.json"
    t3_csv = REPO_ROOT / "data" / "wave2_track3_uv_giant_audit.csv"
    payload = json.loads(t3_json.read_text())
    results = payload["results"]
    sed_all = pd.read_parquet(REPO_ROOT / "data" / "discovery_seds.parquet")
    sed_all["bench_id"] = sed_all["bench_id"].astype(str)

    need_idx = [i for i, r in enumerate(results) if (r.get("galex") or {}).get("status") != "ok"]
    print(f"\n[Track 3 Cleanup] Retrying {len(need_idx)} rate-limited GALEX targets politely (4 threads)...")

    def _retry_one(idx: int) -> tuple[int, Dict[str, Any]]:
        r = results[idx]
        ra, dec = float(r["ra"]), float(r["dec"])
        galex = fetch_galex_uv_photometry(ra, dec, radius_arcsec=6.0)
        r["galex"] = galex
        # Rebuild UV rows & recompute Gate 5B veto
        bid = str(r["bench_id"])
        base_sed = sed_all[sed_all["bench_id"] == bid].copy()
        if not base_sed.empty:
            base_sed["is_upper_limit"] = False
            if "edge_excess_ratio" not in base_sed.columns:
                base_sed["edge_excess_ratio"] = 0.0
        uv_rows = build_uv_sed_rows(galex=galex, uvot=r.get("uvot"), blue_u=r.get("blue_u"))
        cols = ["source", "band", "lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio", "is_upper_limit"]
        frames = []
        if not base_sed.empty:
            frames.append(base_sed[[c for c in cols if c in base_sed.columns]])
        if not uv_rows.empty:
            frames.append(uv_rows[cols])
        merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
        veto = compute_uv_ir_veto(
            sed_df=merged,
            m2_msun=float(r["m2_med_msun"]),
            m1_msun=float(r["m1_msun"]),
            parallax_mas=float(r["parallax"]),
            parallax_err_mas=float(r.get("parallax_error") or 0.05),
            bp_rp=float(r["bp_rp"]),
            g_mag=float(r["phot_g_mean_mag"]),
            ag_gspphot=float(r["ag_gspphot"]) if r.get("ag_gspphot") is not None else None,
            av_sfd_max=(r.get("sfd") or {}).get("av_sfd_max"),
        )
        r["veto"] = veto
        r["uv_sed_rows"] = uv_rows.to_dict(orient="records") if not uv_rows.empty else []
        if veto.get("uv_ir_status") in ("DARK_UV_IR_CONFIRMED", "REFUTED_HOT_UV_COMPANION") and r.get("simbad") is None:
            r["simbad"] = query_simbad_cone(ra, dec, radius_arcsec=6.0)
        return idx, _clean(r)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_retry_one, i) for i in need_idx]
        for f in as_completed(futs):
            idx, rec = f.result()
            results[idx] = rec

    t3_json.write_text(json.dumps({"n_targets": len(results), "results": results}, indent=2))
    rows = []
    for r in results:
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
            "galex_status": g.get("status"),
            "galex_in_footprint": g.get("in_galex_footprint"),
            "galex_fuv_mag": g.get("fuv_mag_ab"),
            "galex_nuv_mag": g.get("nuv_mag_ab"),
            "galex_fuv_ul": g.get("fuv_ul_ab"),
            "galex_nuv_ul": g.get("nuv_ul_ab"),
            "xray_detected": xr.get("xray_detected"),
            "xray_hits_n": len(xr.get("hits") or []),
            "simbad_main_id": (sb.get("matches") or [{}])[0].get("main_id") if isinstance(sb, dict) and sb.get("matches") else None,
            "simbad_otype": (sb.get("matches") or [{}])[0].get("otype") if isinstance(sb, dict) and sb.get("matches") else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(t3_csv, index=False)
    print("Track 3 GALEX status after polite retry:", df["galex_status"].value_counts().to_dict())
    print("Track 3 GALEX footprint:", df["galex_in_footprint"].value_counts().to_dict())
    print("Track 3 uv_ir_status counts:", df["uv_ir_status"].value_counts().to_dict())
    print("Track 3 strong UV excess (>=5 sigma):", int((df["uv_excess_sigma"] >= 5.0).sum()))
    if (df["uv_excess_sigma"] >= 5.0).any():
        print(df[df["uv_excess_sigma"] >= 5.0][["source_id", "channel", "m2_med_msun", "uv_excess_sigma", "delta_bic_uv_ir_nominal", "galex_fuv_mag", "galex_nuv_mag", "av_sfd_max"]].to_string(index=False))


def prescreen_tracks12() -> None:
    manifest = json.loads(MANIFEST_T12.read_text())["targets"]
    meta_map = {t["bench_id"]: dict(t) for t in manifest}

    fetched: Dict[str, Dict[str, Any]] = {}
    for sf in sorted(SHARD_BASE.glob("*/shard_*.json")):
        for rec in json.loads(sf.read_text()).get("results", []):
            bid = rec.get("bench_id")
            if bid and bid != "unknown":
                fetched[bid] = rec
    print(f"\n[Track 1/2 SED Pre-Screen] Loaded {len(fetched)}/{len(meta_map)} photometry shards.")

    cat_rows = []
    sed_rows = []
    t0 = time.time()
    for bid, m in meta_map.items():
        f = fetched.get(bid, {})
        tm = f.get("tmass") or {}
        aw = f.get("allwise") or {}
        pts = []
        for band, col in [("G", "phot_g_mean_mag"), ("BP", "phot_bp_mean_mag"), ("RP", "phot_rp_mean_mag")]:
            mv = m.get(col)
            if mv is not None and np.isfinite(mv):
                fl, fe = mag_to_mjy(float(mv), band, 0.02)
                pts.append({"bench_id": bid, "source": "Gaia", "band": band, "lambda_um": LAMBDA_UM[band], "dlambda_um": 0.1, "flux_mjy": fl, "flux_err_mjy": fe, "edge_excess_ratio": 0.0})
        for band in ("J", "H", "Ks"):
            if f"{band}_mag" in tm and np.isfinite(tm[f"{band}_mag"]):
                err = tm.get(f"{band}_err", 0.04)
                if not np.isfinite(err) or err <= 0:
                    err = 0.04
                fl, fe = mag_to_mjy(float(tm[f"{band}_mag"]), band, float(err))
                pts.append({"bench_id": bid, "source": "2MASS", "band": band, "lambda_um": LAMBDA_UM[band], "dlambda_um": 0.2, "flux_mjy": fl, "flux_err_mjy": fe, "edge_excess_ratio": 0.0})
        for band in ("W1", "W2"):
            if f"{band}_mag" in aw and np.isfinite(aw[f"{band}_mag"]):
                err = aw.get(f"{band}_err", 0.05)
                if not np.isfinite(err) or err <= 0:
                    err = 0.05
                fl, fe = mag_to_mjy(float(aw[f"{band}_mag"]), band, float(err))
                pts.append({"bench_id": bid, "source": "AllWISE", "band": band, "lambda_um": LAMBDA_UM[band], "dlambda_um": 0.5, "flux_mjy": fl, "flux_err_mjy": fe, "edge_excess_ratio": 0.0})
        sed_rows.extend(pts)
        sed_sub = pd.DataFrame(pts)

        veto = compute_ir_veto_physics(
            sed_df=sed_sub,
            m2_msun=float(m.get("cat_m2_msun") or 1.5),
            m1_msun=float(m.get("m1_msun") or 1.0),
            parallax_mas=float(m.get("parallax") or 1.0),
            bp_rp=float(m.get("bp_rp") or 1.0),
            g_mag=float(m.get("phot_g_mean_mag") or 14.0),
            parallax_err_mas=float(m.get("parallax_error") or 0.05),
        )
        rec = dict(m)
        rec["n_broad_sed_pts"] = len(pts)
        rec["has_2mass"] = len(tm) > 0
        rec["has_allwise"] = len(aw) > 0
        rec["broad_sed_status"] = veto.get("sed_status")
        rec["broad_delta_bic_ir"] = veto.get("delta_bic_ir")
        rec["broad_best_h1"] = veto.get("best_h1_template")
        rec["broad_teff1_k"] = veto.get("teff1_k")
        rec["broad_r1_rsun"] = veto.get("r1_rsun")
        rec["broad_av_mag"] = veto.get("av_mag")
        rec["is_giant_cmd"] = veto.get("is_giant_primary")
        cat_rows.append(rec)

    cat_df = pd.DataFrame(cat_rows)
    sed_df = pd.DataFrame(sed_rows)
    data_dir = REPO_ROOT / "data"
    cat_df.to_parquet(data_dir / "wave2_tracks12_catalog.parquet", index=False)
    sed_df.to_parquet(data_dir / "wave2_tracks12_seds_broad.parquet", index=False)
    cat_df.to_csv(data_dir / "wave2_tracks12_broad_prescreen.csv", index=False)
    print(f"Screened all {len(cat_df)} Track 1/2 targets in {time.time() - t0:.1f}s!")

    print("\n=== TRACK 1 & TRACK 2 BROAD-BAND (Gaia+2MASS+AllWISE) SED PRE-SCREEN ===")
    print(cat_df.groupby(["channel", "broad_sed_status"]).size().unstack(fill_value=0).to_string())

    dark_t1 = cat_df[
        (cat_df["channel"] == "wave2_track1_super_chandra_ms")
        & (cat_df["broad_sed_status"] == "DARK_CONFIRMED")
    ].sort_values(["cat_m2_msun", "broad_delta_bic_ir"], ascending=[False, False])
    print(f"\n>>> TRACK 1 BROAD-BAND DARK_CONFIRMED SUPER-CHANDRA MS CANDIDATES: {len(dark_t1)} (DR4-only: {int((~dark_t1['in_gaia_dr3_tbooc']).sum())})")
    cols_p = ["source_id", "cat_m2_msun", "m1_msun", "m_g_abs", "cat_period", "cat_ecc", "cat_significance", "cat_gof", "broad_delta_bic_ir", "in_gaia_dr3_tbooc", "cat_solution_type", "astro_scanangle_sig35"]
    if not dark_t1.empty:
        print(dark_t1[cols_p].head(35).to_string(index=False))

    dark_t2 = cat_df[
        (cat_df["channel"] == "wave2_track2_remaining_bh")
        & (cat_df["broad_sed_status"] == "DARK_CONFIRMED")
    ].sort_values(["cat_m2_msun", "broad_delta_bic_ir"], ascending=[False, False])
    print(f"\n>>> TRACK 2 BROAD-BAND DARK_CONFIRMED BH CANDIDATES: {len(dark_t2)}")
    if not dark_t2.empty:
        print(dark_t2[cols_p].head(20).to_string(index=False))

    # Build Stage 4 Finalist Shortlist (~80-96 targets for deep SPHEREx + UV/SFD/X-ray + Gaia TAP/DataLink + ZTF + SIMBAD Critic Swarm!):
    # 1. ALL broad DARK_CONFIRMED across Track 1 & Track 2 (excluding extreme scan-angle sig35 > 15 unless AstroSpectroSB1)
    # 2. Plus top Track 1 SED_UNCONSTRAINED with cat_m2_msun >= 2.0 & m_g_abs > 3.2 (true MS mass-gap/BH that might unlock with SPHEREx+UV)
    # 3. Plus top Track 2 SED_UNCONSTRAINED with highest significance & lowest scan-angle (for Gate 5B UV unlock check!)
    clean_dark = cat_df[
        (cat_df["broad_sed_status"] == "DARK_CONFIRMED")
        & ((cat_df["astro_scanangle_sig35"].fillna(0) < 15.0) | (cat_df["cat_solution_type"] == "AstroSpectroSB1"))
    ].copy()
    clean_dark["prio_group"] = "1_BROAD_DARK_CONFIRMED"
    clean_dark = clean_dark.sort_values(
        ["in_gaia_dr3_tbooc", "cat_m2_msun", "broad_delta_bic_ir"],
        ascending=[True, False, False],
    ).head(64)

    t1_mg_unc = cat_df[
        (cat_df["channel"] == "wave2_track1_super_chandra_ms")
        & (cat_df["broad_sed_status"] == "SED_UNCONSTRAINED")
        & (cat_df["cat_m2_msun"] >= 2.0)
        & (cat_df["m_g_abs"] > 3.0)
        & (cat_df["astro_scanangle_sig35"].fillna(0) < 12.0)
    ].sort_values(["in_gaia_dr3_tbooc", "cat_m2_msun", "cat_significance"], ascending=[True, False, False]).head(16)
    t1_mg_unc["prio_group"] = "2_TRACK1_MS_MASSGAP_UNCONSTRAINED"

    t2_bh_unc = cat_df[
        (cat_df["channel"] == "wave2_track2_remaining_bh")
        & (cat_df["broad_sed_status"] == "SED_UNCONSTRAINED")
        & (cat_df["astro_scanangle_sig35"].fillna(0) < 10.0)
    ].sort_values(["in_gaia_dr3_tbooc", "cat_significance", "cat_m2_msun"], ascending=[True, False, False]).head(16)
    t2_bh_unc["prio_group"] = "3_TRACK2_BH_GIANT_UV_CHECK"

    fin_df = pd.concat([clean_dark, t1_mg_unc, t2_bh_unc], ignore_index=True).drop_duplicates(subset=["bench_id"])
    OUT_FINALISTS.write_text(json.dumps({"targets": json.loads(fin_df.to_json(orient="records"))}, indent=2))
    print(f"\n>>> SAVED {len(fin_df)} STAGE 4 FINALISTS -> {OUT_FINALISTS}")
    print(fin_df["prio_group"].value_counts().to_string())


if __name__ == "__main__":
    retry_track3_galex_clean()
    prescreen_tracks12()
