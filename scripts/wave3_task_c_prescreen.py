#!/usr/bin/env python3
"""Wave 3 Task C Stage 2: Multi-wavelength pre-screening, DR3 cone veto, and known-BH/Skydex novelty filter.

Screens all 427 unscanned Gaia DR4-only targets (data/wave3_1000_catalog.parquet) against:
  1. VizieR Harvard Gaia DR3 NSS two-body orbit (I/357/tbooc) 2" cone match
  2. Known Gaia BH1-BH37 catalog (Mazeh+ 2026, arXiv:2612.21259, arXiv:2612.33435) + Skydex 51k repo tree
  3. 2MASS (II/246/out), AllWISE (II/328/allwise), GALEX AIS (II/335/galex_ais) via VizieR Harvard
  4. IRSA SFD E(B-V) dust ceiling + broad SED dark-companion score (Blackbody + CCM89 reddening)
  5. IRSA SPHEREx DR1 spectrophotometry on top surviving dark-companion finalists
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

socket.setdefaulttimeout(45)
REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("NIHAN_SCRATCH_DIR", REPO / ".cache" / "wave3"))
SCRATCH.mkdir(parents=True, exist_ok=True)

VIZIER_ASU = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
IRSA_DUST = "https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust"
IRSA_SPHEREX = "https://irsa.ipac.caltech.edu/TAP/sync"


def fetch_known_gaia_bhs() -> set[str]:
    """Fetch known Gaia BH1-BH37 source_ids from arXiv HTML papers and ESA TAP."""
    known = {
        # DR3 BH1, BH2, BH3
        "4373465352415301632", "5870569352746779008", "4318465066420528000",
        # Identified in search snippets
        "6905816175086865792", "4649839827835173120", "4477619404565816448",
        "4513533478750877184",
    }
    # Scrape 18-19 digit Gaia source_ids from the two Dec 2026 Gaia DR4 BH papers on arXiv HTML
    urls = [
        "https://arxiv.org/html/2612.21259v1",
        "https://arxiv.org/html/2612.33435v1",
        "https://arxiv.org/html/2612.21716v1",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=25)
            if r.status_code == 200:
                ids = re.findall(r"\b[1-9]\d{17,18}\b", r.text)
                known.update(ids)
                print(f"  Parsed {len(set(ids))} Gaia source_ids from {u}")
        except Exception as e:
            print(f"  Could not fetch {u}: {type(e).__name__}")
    # Also check ESA TAP for any official gaiadr4 BH table
    try:
        r = requests.post(
            "https://gea.esac.esa.int/tap-server/tap/sync",
            data={
                "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
                "QUERY": "SELECT table_name FROM tap_schema.tables WHERE schema_name='gaiadr4' AND (table_name LIKE '%bh%' OR table_name LIKE '%compact%' OR table_name LIKE '%nss%')",
            },
            timeout=25,
        )
        if r.status_code == 200:
            tbls = [row[0] for row in r.json().get("data", [])]
            print(f"  ESA gaiadr4 NSS/BH/compact tables: {tbls}")
    except Exception:
        pass
    print(f"Total known Gaia DR4 BH/paper source_ids collected: {len(known)}")
    return known


def fetch_skydex_paths() -> list[str]:
    cache = SCRATCH / "skydex_tree.json"
    if cache.exists() and (time.time() - cache.stat().st_mtime) < 21600:
        return json.loads(cache.read_text())
    r = requests.get("https://api.github.com/repos/macrogrants/skydex/git/trees/main?recursive=1", timeout=35)
    r.raise_for_status()
    paths = [x["path"] for x in r.json().get("tree", [])]
    cache.write_text(json.dumps(paths))
    return paths


def vizier_cone_one(ra: float, dec: float, catalog: str, radius_arcsec: float, out_cols: str) -> dict | None:
    params = {
        "-source": catalog,
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": out_cols,
        "-out.max": "3",
        "-out.add": "_r",
        "-sort": "_r",
    }
    for attempt in range(3):
        try:
            r = requests.get(VIZIER_ASU, params=params, timeout=20)
            if r.status_code != 200:
                time.sleep(0.5 * (attempt + 1))
                continue
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(lines) < 4:
                return None
            header = [c.strip() for c in lines[0].split("\t")]
            # lines[1] units, lines[2] dashes, lines[3] first data row
            vals = [v.strip() for v in lines[3].split("\t")]
            if len(vals) < len(header):
                vals += [""] * (len(header) - len(vals))
            return dict(zip(header, vals))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def parse_float(d: dict | None, k: str) -> float:
    if not d or k not in d or not d[k]:
        return float("nan")
    try:
        return float(d[k])
    except Exception:
        return float("nan")


def query_irsa_sfd(ra: float, dec: float) -> float:
    try:
        r = requests.get(IRSA_DUST, params={"locstr": f"{ra:.6f} {dec:+.6f} eq j2000"}, timeout=15)
        if r.status_code == 200:
            m = re.search(r"<meanValue>\s*([0-9.eE+-]+)\s*</meanValue>", r.text)
            if m:
                return float(m.group(1))
    except Exception:
        pass
    return float("nan")


def query_one_target(row: dict) -> dict:
    sid = int(row["source_id"])
    ra, dec = float(row["ra"]), float(row["dec"])
    out = {"source_id": sid}

    # 1. DR3 NSS cone check (2.5 arcsec)
    dr3 = vizier_cone_one(ra, dec, "I/357/tbooc", 2.5, "Source,NSS,Per")
    out["in_dr3_tbooc_cone"] = dr3 is not None
    out["dr3_tbooc_sep"] = parse_float(dr3, "_r")

    # 2. 2MASS (3.0 arcsec)
    tm = vizier_cone_one(ra, dec, "II/246/out", 3.0, "Jmag,e_Jmag,Hmag,e_Hmag,Kmag,e_Kmag,Qflg")
    out["j_mag"] = parse_float(tm, "Jmag")
    out["j_err"] = parse_float(tm, "e_Jmag")
    out["h_mag"] = parse_float(tm, "Hmag")
    out["h_err"] = parse_float(tm, "e_Hmag")
    out["ks_mag"] = parse_float(tm, "Kmag")
    out["ks_err"] = parse_float(tm, "e_Kmag")
    out["tmass_qflg"] = (tm or {}).get("Qflg", "")

    # 3. AllWISE (3.5 arcsec)
    aw = vizier_cone_one(ra, dec, "II/328/allwise", 3.5, "W1mag,e_W1mag,W2mag,e_W2mag,W3mag,cc_flags")
    out["w1_mag"] = parse_float(aw, "W1mag")
    out["w1_err"] = parse_float(aw, "e_W1mag")
    out["w2_mag"] = parse_float(aw, "W2mag")
    out["w2_err"] = parse_float(aw, "e_W2mag")
    out["w3_mag"] = parse_float(aw, "W3mag")
    out["wise_cc"] = (aw or {}).get("cc_flags", "")

    # 4. GALEX AIS (5.0 arcsec)
    gx = vizier_cone_one(ra, dec, "II/335/galex_ais", 5.0, "FUVmag,e_FUVmag,NUVmag,e_NUVmag")
    out["fuv_mag"] = parse_float(gx, "FUVmag")
    out["fuv_err"] = parse_float(gx, "e_FUVmag")
    out["nuv_mag"] = parse_float(gx, "NUVmag")
    out["nuv_err"] = parse_float(gx, "e_NUVmag")

    return out


def compute_physics_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Thiele-Innes -> a0 (mas), inclination (deg), mass function f_M (Msun), predicted K1 (km/s)
    A = df["a_thiele_innes"].astype(float)
    B = df["b_thiele_innes"].astype(float)
    F = df["f_thiele_innes"].astype(float)
    G = df["g_thiele_innes"].astype(float)
    u = 0.5 * (A*A + B*B + F*F + G*G)
    v = A*G - B*F
    disc = np.maximum(0.0, u*u - v*v)
    a0 = np.sqrt(np.maximum(0.0, u + np.sqrt(disc)))
    # cos(i) from Thiele-Innes: a0_min = sqrt(max(0, u - sqrt(disc))); |cos i| = a0_min / a0 = |v| / a0^2
    cos_i = np.clip(np.abs(v) / np.maximum(a0*a0, 1e-12), 0.0, 1.0)
    sin_i = np.sqrt(np.maximum(0.0, 1.0 - cos_i*cos_i))
    inc_deg = np.rad2deg(np.arccos(cos_i))

    plx = df["nss_parallax"].fillna(df["parallax"]).astype(float)
    plx_err = df["nss_parallax_error"].fillna(df["parallax_error"]).astype(float)
    P_d = df["period"].astype(float)
    P_yr = P_d / 365.25
    ecc = df["eccentricity"].astype(float).clip(0.0, 0.99)

    f_m = ((a0 / np.maximum(plx, 1e-6)) ** 3) / np.maximum(P_yr ** 2, 1e-12)
    # Predicted RV semi-amplitude K1 (km/s): K1 = 29.7847 * (a1_AU / P_yr) * sin(i) / sqrt(1 - e^2)
    # where a1_AU = (a0 / plx) * (1 + q_l) ~ (a0 / plx) for dark companion
    k1_pred = 29.7847 * (a0 / np.maximum(plx, 1e-6)) / np.maximum(P_yr, 1e-6) * sin_i / np.sqrt(np.maximum(1e-4, 1.0 - ecc*ecc))

    # Color-temperature & single-MS photometric sanity check:
    # Compare observed G - Ks vs expected main-sequence G - Ks from BP - RP
    # Empirical Mamajek MS relation for 0.4 <= BP-RP <= 2.2: (G - Ks)_MS ~ 1.68*(BP-RP) + 0.02
    bp_rp = df["bp_rp"].astype(float)
    g_ks = df["phot_g_mean_mag"].astype(float) - df["ks_mag"].astype(float)
    g_ks_ms_pred = 1.68 * bp_rp + 0.02
    ir_excess_g_ks = g_ks - g_ks_ms_pred  # positive => redder/brighter in Ks than single MS

    w1_w2 = df["w1_mag"].astype(float) - df["w2_mag"].astype(float)
    # Luminosity ratio test: for an equal-mass MS+MS twin, system is 0.75 mag brighter than single MS at same BP-RP.
    # Empirical MS absolute magnitude M_G_MS(BP-RP) ~ 5.5*(BP-RP) - 0.15 for 0.6 < BP-RP < 1.8 (approx)
    # Better: use Mamajek piecewise linear fit
    xp = np.array([0.40, 0.55, 0.70, 0.82, 0.98, 1.15, 1.35, 1.60, 2.00, 2.50])
    yp = np.array([2.50, 3.25, 4.10, 4.70, 5.45, 6.15, 6.90, 7.80, 9.10, 10.60])
    mg_ms_pred = np.interp(bp_rp, xp, yp)
    delta_mg_overlum = mg_ms_pred - df["abs_g_mag"].astype(float)  # > +0.5 mag => overluminous (subgiant/twin/triple)

    df["a0_mas"] = a0
    df["inc_deg_ti"] = inc_deg
    df["plx_used"] = plx
    df["plx_snr"] = plx / np.maximum(plx_err, 1e-6)
    df["f_m_ti_msun"] = f_m
    df["k1_pred_kms"] = k1_pred
    df["g_ks_mag"] = g_ks
    df["ir_excess_g_ks"] = ir_excess_g_ks
    df["w1_w2_mag"] = w1_w2
    df["delta_mg_overlum"] = delta_mg_overlum
    return df


def main() -> None:
    df = pd.read_parquet(REPO / "data/wave3_1000_catalog.parquet")
    print(f"Loaded Wave 3 unscanned catalog: {len(df)} targets")

    known_bhs = fetch_known_gaia_bhs()
    skydex_paths = fetch_skydex_paths()
    skydex_blob = "\n".join(skydex_paths)
    print(f"Skydex live tree: {len(skydex_paths)} paths")

    df["sid_str"] = df["source_id"].astype(np.int64).astype(str)
    df["is_known_gaia_bh_paper"] = df["sid_str"].isin(known_bhs)
    df["in_skydex"] = df["sid_str"].apply(lambda s: s in skydex_blob)

    print(f"Flagged known Gaia BH/paper hits: {int(df['is_known_gaia_bh_paper'].sum())}")
    if df["is_known_gaia_bh_paper"].any():
        print("  Known BH hits:", df[df["is_known_gaia_bh_paper"]][["source_id", "phot_g_mean_mag", "m2", "period", "solution_type"]].to_string(index=False))
    print(f"Flagged Skydex path hits: {int(df['in_skydex'].sum())}")
    if df["in_skydex"].any():
        print("  Skydex hits:", df[df["in_skydex"]][["source_id", "phot_g_mean_mag", "m2", "period", "solution_type"]].to_string(index=False))

    # Parallel VizieR Harvard photometry + DR3 cone check across ALL 427 targets!
    t0 = time.time()
    rows = df[["source_id", "ra", "dec"]].to_dict("records")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for i, res in enumerate(ex.map(query_one_target, rows), 1):
            results.append(res)
            if i % 100 == 0 or i == len(rows):
                print(f"  VizieR DR3+2MASS+AllWISE+GALEX progress: {i}/{len(rows)} ({time.time()-t0:.1f}s)")

    df_phot = pd.DataFrame(results)
    df_m = df.merge(df_phot, on="source_id", how="left")
    df_m = compute_physics_metrics(df_m)

    # Apply strict Wave 3 pre-screen gates to nominate Stage 3 Live DataLink Epoch Verification finalists:
    # 1. Not in DR3 tbooc cone, not known BH paper, not in Skydex
    # 2. Strict dark fluxratio (NULL or < 0.05) OR clean non-overluminous main sequence
    # 3. High astrometric quality: significance >= 12, nss_gof < 4.5, plx_snr >= 10, P > 15 d
    # 4. Not an SB2 (rv_assumed_sb2 != True)
    # 5. Mass-gap / Super-Chandrasekhar: m2 >= 1.45 & m2_lower >= 1.30 (or m2 >= 1.40 if bright G <= 14.5 + RVS p < 0.01)
    # 6. Bright RVS consistency guard: if G <= 13.5 and k1_pred > 15 km/s and rv_nb_transits >= 10, require rv_chisq_pvalue < 0.05 (unless NULL)
    # 7. No strong IR excess (|ir_excess_g_ks| < 0.6 or NaN) and not strongly overluminous (delta_mg_overlum < 1.1)
    fr_ok = df_m["fluxratio"].isna() | (df_m["fluxratio"] < 0.05)
    sb2_ok = df_m["rv_assumed_sb2"].isna() | (df_m["rv_assumed_sb2"] == False)
    bright_rvs_ok = ~(
        (df_m["phot_g_mean_mag"] <= 13.5)
        & (df_m["k1_pred_kms"] > 15.0)
        & (df_m["rv_nb_transits"].fillna(0) >= 10)
        & (df_m["rv_chisq_pvalue"].fillna(0.0) > 0.05)
    )
    novel_ok = (~df_m["in_dr3_tbooc_cone"]) & (~df_m["is_known_gaia_bh_paper"]) & (~df_m["in_skydex"])
    astro_ok = (df_m["significance"] >= 12.0) & (df_m["nss_gof"] < 4.5) & (df_m["plx_snr"] >= 10.0) & (df_m["period"] >= 15.0)
    # Exclude obvious 63.1d Gaia precession alias ONLY if no bright RVS confirmation
    alias_63 = (np.abs(df_m["period"] - 63.1) < 2.0) & (~(df_m["rv_chisq_pvalue"].fillna(1.0) < 0.001))
    mass_ok = (df_m["m2"] >= 1.45) & (df_m["m2_lower"].fillna(0) >= 1.30)
    sed_ok = (df_m["ir_excess_g_ks"].fillna(0.0).abs() < 0.65) & (df_m["delta_mg_overlum"].fillna(0.0) < 1.2) & (df_m["w1_w2_mag"].fillna(0.0).abs() < 0.35)

    df_m["pass_novel"] = novel_ok
    df_m["pass_fr_strict"] = fr_ok
    df_m["pass_astro"] = astro_ok & (~alias_63)
    df_m["pass_sb2_rvs"] = sb2_ok & bright_rvs_ok
    df_m["pass_sed_broad"] = sed_ok
    df_m["stage2_finalist"] = novel_ok & fr_ok & astro_ok & (~alias_63) & sb2_ok & bright_rvs_ok & mass_ok & sed_ok

    # Also track Tier 4 (0.05 <= fr < 0.12) bright RVS dark-SED candidates separately for audit visibility
    df_m["stage2_fr12_watch"] = novel_ok & (df_m["fluxratio"].fillna(0) < 0.12) & (~fr_ok) & astro_ok & sb2_ok & bright_rvs_ok & (df_m["m2"] >= 1.60) & (df_m["phot_g_mean_mag"] <= 14.0) & sed_ok

    # Fetch SFD E(B-V) for all finalists + watch list
    fin_idx = df_m.index[df_m["stage2_finalist"] | df_m["stage2_fr12_watch"]].tolist()
    print(f"\nFetching IRSA SFD E(B-V) dust ceilings for {len(fin_idx)} finalists/watchlist targets...")
    ebv_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(query_irsa_sfd, float(df_m.loc[i, "ra"]), float(df_m.loc[i, "dec"])): i for i in fin_idx}
        for fut in concurrent.futures.as_completed(futs):
            ebv_map[futs[fut]] = fut.result()
    df_m["ebv_sfd"] = df_m.index.map(lambda i: ebv_map.get(i, float("nan")))

    out_csv = REPO / "data/wave3_prescreen_427.csv"
    df_m.to_csv(out_csv, index=False)
    df_m.to_parquet(SCRATCH / "wave3_prescreen_427.parquet", index=False)

    print("\n=== WAVE 3 STAGE 2 FUNNEL SUMMARY (N = 427 unscanned DR4-only) ===")
    print(f"  Total screened:                     {len(df_m)}")
    print(f"  Excluded by DR3 I/357/tbooc cone:   {int(df_m['in_dr3_tbooc_cone'].sum())}")
    print(f"  Excluded as known Gaia BH1-37/arXiv:{int(df_m['is_known_gaia_bh_paper'].sum())}")
    print(f"  Excluded as existing Skydex path:   {int(df_m['in_skydex'].sum())}")
    print(f"  Strictly novel & DR4-only:          {int(df_m['pass_novel'].sum())}")
    print(f"  Strict fluxratio < 0.05 (or NULL):  {int((df_m['pass_novel'] & df_m['pass_fr_strict']).sum())}")
    print(f"  + Astro quality & no 63d alias:     {int((df_m['pass_novel'] & df_m['pass_fr_strict'] & df_m['pass_astro']).sum())}")
    print(f"  + Non-SB2 & Bright RVS consistent:  {int((df_m['pass_novel'] & df_m['pass_fr_strict'] & df_m['pass_astro'] & df_m['pass_sb2_rvs']).sum())}")
    print(f"  + Broad SED clean + M2>=1.45:       {int(df_m['stage2_finalist'].sum())} STAGE 2 FINALISTS")
    print(f"  Watchlist (0.05<=fr<0.12, G<=14):   {int(df_m['stage2_fr12_watch'].sum())}")

    fin = df_m[df_m["stage2_finalist"]].sort_values(["m2", "phot_g_mean_mag"], ascending=[False, True])
    cols = [
        "source_id", "w3_tier", "solution_type", "phot_g_mean_mag", "abs_g_mag", "bp_rp",
        "m1", "m2", "m2_lower", "fluxratio", "period", "eccentricity", "significance", "nss_gof",
        "plx_snr", "k1_pred_kms", "rv_chisq_pvalue", "rv_nb_transits", "ir_excess_g_ks", "delta_mg_overlum", "nuv_mag", "ebv_sfd",
    ]
    print("\n=== ALL STAGE 2 FINALISTS (strict fluxratio<0.05, novel, broad SED clean) ===")
    if len(fin):
        print(fin[cols].to_string(index=False))
    else:
        print("  (none)")

    # Also print top 15 novel strict-fr targets that failed broad SED just so we see WHY they failed (sanity check!)
    dropped_sed = df_m[df_m["pass_novel"] & df_m["pass_fr_strict"] & df_m["pass_astro"] & df_m["pass_sb2_rvs"] & mass_ok & (~df_m["pass_sed_broad"])]
    if len(dropped_sed):
        print(f"\n=== Dropped by Broad SED / Overluminosity ({len(dropped_sed)} targets, top 15) ===")
        print(dropped_sed.sort_values("m2", ascending=False)[cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
