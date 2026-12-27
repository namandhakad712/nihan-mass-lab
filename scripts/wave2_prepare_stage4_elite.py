#!/usr/bin/env python3
"""Prepare Stage 4 Elite Critic Swarm manifest from Track 1 & Track 2 broad-band pre-screen.

Selects up to 36 highest-priority DARK_CONFIRMED candidates (all high-significance
sig >= 15 DR4-only Super-Chandrasekhar MS candidates, the 3 DR3 validation anchors,
Track 2 dark BH candidate, and top clean DR4-only mass-gap candidates), enriches them
with full gaiadr4.nss_two_body_orbit, gaiadr4.nss_masses, gaiadr4.gaia_source flags
(cached locally), and 15-arcsec optical neighbor blend cones via VizieR I/355/gaiadr3.
"""
from __future__ import annotations

import io
import json
import math
import socket
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

socket.setdefaulttimeout(30)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.gaia_client import tap_query

OUT_DIR = Path(str(Path(__file__).resolve().parent.parent / "data" / "wave2_cache"))
OUT_MANIFEST = OUT_DIR / "stage4_elite_manifest.json"
CACHE_DIR = OUT_DIR / "stage4_prep_cache"


def _clean(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        seq = v.tolist() if isinstance(v, np.ndarray) else list(v)
        return [_clean(x) for x in seq]
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return v


def _cached_tap(name: str, adql: str) -> Dict[int, Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.json"
    if p.exists() and p.stat().st_size > 10:
        raw = json.loads(p.read_text())
        return {int(k): v for k, v in raw.items()}
    df = tap_query(adql, timeout=60, max_retries=8)
    out = {int(r["source_id"]): {k: _clean(r[k]) for k in df.columns} for _, r in df.iterrows()} if not df.empty else {}
    p.write_text(json.dumps({str(k): v for k, v in out.items()}))
    return out


def _fetch_vizier_gaia_cone(row_dict: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
    sid = int(row_dict["source_id"])
    ra, dec = float(row_dict["ra"]), float(row_dict["dec"])
    gmag = float(row_dict["phot_g_mean_mag"])
    params = urllib.parse.urlencode({
        "-source": "I/355/gaiadr3",
        "-c": f"{ra:.7f} {dec:+.7f}",
        "-c.rs": "15",
        "-out": "Source,RA_ICRS,DE_ICRS,Gmag",
        "-out.max": "200",
        "-out.form": "Tab-Separated-Values",
    })
    url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}"
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-mass-lab/2.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]
            # Strip header + unit + dashed lines
            data_rows = []
            header = None
            for ln in lines:
                parts = ln.split("\t")
                if header is None:
                    if "Source" in parts and "Gmag" in parts:
                        header = [c.strip() for c in parts]
                    continue
                if parts[0].strip().startswith("-") or parts[0].strip() in ("", "deg", "mag"):
                    continue
                if len(parts) == len(header):
                    row = dict(zip(header, [x.strip() for x in parts]))
                    try:
                        r_sid = int(row["Source"])
                        r_ra = float(row["RA_ICRS"])
                        r_dec = float(row["DE_ICRS"])
                        r_g = float(row["Gmag"]) if row["Gmag"] else float("nan")
                        if r_sid != sid:
                            data_rows.append((r_sid, r_ra, r_dec, r_g))
                    except Exception:
                        continue
            if data_rows:
                cosd = math.cos(math.radians(dec))
                seps = [math.hypot((r_ra - ra) * cosd, r_dec - dec) * 3600.0 for _, r_ra, r_dec, _ in data_rows]
                dgs = [(r_g - gmag) if math.isfinite(r_g) else 99.0 for _, _, _, r_g in data_rows]
                # Exclude exact self-match within 0.3 arcsec in case DR4 source_id changed slightly
                filtered = [(s, dg) for s, dg in zip(seps, dgs) if s > 0.3]
            else:
                filtered = []
            if filtered:
                min_sep = min(s for s, _ in filtered)
                in6 = [dg for s, dg in filtered if s < 6.0 and dg < 50.0]
                bright_4 = [1 for s, dg in filtered if s < 4.0 and dg < 3.0]
                ir_6 = [1 for s, dg in filtered if s < 6.0 and dg < 2.0]
                return sid, {
                    "status": "ok",
                    "cone_catalog": "VizieR_I/355/gaiadr3_15arcsec",
                    "n_neighbors_15arcsec": len(filtered),
                    "min_sep_arcsec": round(min_sep, 3),
                    "min_delta_g_within_6arcsec": round(min(in6), 3) if in6 else None,
                    "n_bright_within_4arcsec": len(bright_4),
                    "n_ir_contaminants_6arcsec": len(ir_6),
                    "blend_clean": bool(len(bright_4) == 0),
                }
            return sid, {
                "status": "ok",
                "cone_catalog": "VizieR_I/355/gaiadr3_15arcsec",
                "n_neighbors_15arcsec": 0,
                "min_sep_arcsec": None,
                "min_delta_g_within_6arcsec": None,
                "n_bright_within_4arcsec": 0,
                "n_ir_contaminants_6arcsec": 0,
                "blend_clean": True,
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return sid, {"status": "error", "cone_catalog": "VizieR_I/355/gaiadr3_15arcsec", "error": last_err, "blend_clean": None}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(REPO_ROOT / "data" / "wave2_tracks12_broad_prescreen.csv")
    dark = df[df["broad_sed_status"] == "DARK_CONFIRMED"].copy()

    # 1. ALL high-significance (sig >= 15) DARK_CONFIRMED systems (27 DR4-only + 3 DR3 validation anchors)
    #    excluding extreme scan-angle sig35 > 15
    elite_hi = dark[
        (dark["cat_significance"] >= 15.0)
        & (dark["astro_scanangle_sig35"].fillna(0.0) < 15.0)
    ].sort_values(["in_gaia_dr3_tbooc", "cat_m2_msun"], ascending=[True, False]).copy()
    elite_hi["elite_group"] = np.where(
        elite_hi["in_gaia_dr3_tbooc"], "DR3_VALIDATION_ANCHOR", "DR4_ONLY_HIGH_SIG_SUPER_CHANDRA"
    )

    # 2. Plus Track 2 BH dark candidate & top 5 clean DR4-only DARK_CONFIRMED with M2 >= 1.60
    rem = dark[~dark["source_id"].isin(elite_hi["source_id"])].copy()
    rem_bh = rem[rem["channel"] == "wave2_track2_remaining_bh"].copy()
    rem_bh["elite_group"] = "TRACK2_DARK_BH_CANDIDATE"
    rem_mg = rem[
        (rem["channel"] == "wave2_track1_super_chandra_ms")
        & (rem["cat_m2_msun"] >= 1.60)
        & (rem["astro_scanangle_sig35"].fillna(0.0) < 8.0)
    ].sort_values("cat_significance", ascending=False).head(5).copy()
    rem_mg["elite_group"] = "DR4_ONLY_MASSGAP_DARK"

    elite = pd.concat([elite_hi, rem_bh, rem_mg], ignore_index=True).drop_duplicates(subset=["source_id"]).head(36)
    sids = [int(x) for x in elite["source_id"].tolist()]
    in_str = ",".join(str(s) for s in sids)
    print(f"Selected {len(elite)} Elite Stage 4 targets:")
    print(elite["elite_group"].value_counts().to_string())

    print("Querying full gaiadr4.nss_two_body_orbit, gaiadr4.nss_masses, gaiadr4.gaia_source (cached)...")
    tbo_map = _cached_tap("tbo_full", f"SELECT * FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({in_str})")
    time.sleep(0.5)
    mass_map = _cached_tap("masses_full", f"SELECT * FROM gaiadr4.nss_masses WHERE source_id IN ({in_str})")
    time.sleep(0.5)
    gs_map = _cached_tap(
        "gaia_source_extra",
        f"SELECT source_id, phot_g_mean_mag, phot_g_mean_flux_over_error, phot_g_n_obs, "
        f"ipd_frac_multi_peak, ipd_gof_harmonic_amplitude, ruwe, "
        f"astrometric_excess_noise, unreliable_astrometry, phot_variable_flag, "
        f"radial_velocity, radial_velocity_error, rv_nb_transits, rv_renormalised_gof, rv_assumed_sb2 "
        f"FROM gaiadr4.gaia_source WHERE source_id IN ({in_str})",
    )
    print(f"Joined full TAP tables: tbo={len(tbo_map)}, masses={len(mass_map)}, gaia_source={len(gs_map)}")

    print("Querying 15-arcsec VizieR Gaia DR3 (I/355/gaiadr3) neighbor blend cones (4 threads)...")
    blend_map: Dict[int, Dict[str, Any]] = {}
    rows_for_cones = elite[["source_id", "ra", "dec", "phot_g_mean_mag"]].to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_vizier_gaia_cone, rd) for rd in rows_for_cones]
        done = 0
        for fut in as_completed(futs):
            sid, res = fut.result()
            blend_map[sid] = res
            done += 1
            if done % 9 == 0 or done == len(rows_for_cones):
                print(f"  cones done: {done}/{len(rows_for_cones)}")

    broad_sed = pd.read_parquet(REPO_ROOT / "data" / "wave2_tracks12_seds_broad.parquet")
    sed_by_bid = {k: g.to_dict(orient="records") for k, g in broad_sed.groupby("bench_id")}

    targets = []
    for _, r in elite.iterrows():
        sid = int(r["source_id"])
        bid = str(r["bench_id"])
        rec = {k: _clean(r[k]) for k in elite.columns}
        rec["tbo_full"] = tbo_map.get(sid, {})
        rec["masses_full"] = mass_map.get(sid, {})
        rec["gaia_source_extra"] = gs_map.get(sid, {})
        rec["blend_cone_15arcsec"] = blend_map.get(sid, {})
        rec["broad_sed_rows"] = sed_by_bid.get(bid, [])
        targets.append(rec)

    OUT_MANIFEST.write_text(json.dumps({"targets": targets}, indent=2))
    n_ok = sum(1 for t in targets if (t.get("blend_cone_15arcsec") or {}).get("status") == "ok")
    n_clean_blend = sum(1 for t in targets if (t.get("blend_cone_15arcsec") or {}).get("blend_clean") is True)
    print(f"Saved {len(targets)} Elite Stage 4 targets -> {OUT_MANIFEST} (cone_ok={n_ok}/{len(targets)}, blend_clean={n_clean_blend}/{len(targets)})")


if __name__ == "__main__":
    main()
