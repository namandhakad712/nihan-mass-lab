#!/usr/bin/env python3
"""Parallel worker for Wave 2 Track 3: Gate 5B UV+Optical+IR & X-ray audit of Wave 1 SED_UNCONSTRAINED giants."""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(25)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import query_simbad_cone
from nihan_mass_lab.uv_veto import (
    build_uv_sed_rows,
    compute_uv_ir_veto,
    fetch_blue_u_photometry,
    fetch_galex_uv_photometry,
    fetch_sfd_extinction,
    fetch_swift_uvot_photometry,
    fetch_xray_counterparts,
)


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


def process_target(t: Dict[str, Any], sed_all: pd.DataFrame) -> Dict[str, Any]:
    t0 = time.time()
    sid = int(t["source_id"])
    ra = float(t["ra"])
    dec = float(t["dec"])
    m1 = float(t.get("m1_msun") or 1.2)
    m2 = float(t.get("m2_med_msun") or 2.0)
    plx = float(t.get("parallax") or 0.5)
    plx_err = float(t.get("parallax_error") or 0.05)
    bp_rp = float(t.get("bp_rp") or 1.2)
    gmag = float(t.get("phot_g_mean_mag") or 13.0)
    ag = t.get("ag_gspphot")

    # 1. Fetch live SFD dust, GALEX AIS/MIS + MAST coverage, Swift-UVOT, SkyMapper/SDSS u, and X-ray
    sfd = fetch_sfd_extinction(ra, dec)
    galex = fetch_galex_uv_photometry(ra, dec, radius_arcsec=6.0)
    uvot = fetch_swift_uvot_photometry(ra, dec, radius_arcsec=5.0)
    blue_u = fetch_blue_u_photometry(ra, dec, radius_arcsec=4.0)
    xray = fetch_xray_counterparts(ra, dec, radius_arcsec=15.0)

    # 2. Merge existing Wave 1 optical+IR SED (Gaia + 2MASS + AllWISE + SPHEREx) with live UV/u rows
    bid = str(t["bench_id"])
    base_sed = sed_all[sed_all["bench_id"] == bid].copy()
    if not base_sed.empty:
        base_sed["is_upper_limit"] = False
        if "edge_excess_ratio" not in base_sed.columns:
            base_sed["edge_excess_ratio"] = 0.0
    uv_rows = build_uv_sed_rows(galex=galex, uvot=uvot, blue_u=blue_u)
    cols = ["source", "band", "lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio", "is_upper_limit"]
    frames = []
    if not base_sed.empty:
        frames.append(base_sed[[c for c in cols if c in base_sed.columns]])
    if not uv_rows.empty:
        frames.append(uv_rows[cols])
    merged_sed = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)

    # 3. Compute Gate 5B UV+Optical+IR veto at nominal + conservative A_V
    veto = compute_uv_ir_veto(
        sed_df=merged_sed,
        m2_msun=m2,
        m1_msun=m1,
        parallax_mas=plx,
        parallax_err_mas=plx_err,
        bp_rp=bp_rp,
        g_mag=gmag,
        ag_gspphot=float(ag) if ag is not None else None,
        av_sfd_max=sfd.get("av_sfd_max"),
    )

    # 4. If unlocked to DARK_UV_IR_CONFIRMED or REFUTED_HOT_UV_COMPANION (or channel_0), also run SIMBAD check
    simbad = None
    if veto.get("uv_ir_status") in ("DARK_UV_IR_CONFIRMED", "REFUTED_HOT_UV_COMPANION") or t.get("channel") == "channel_0":
        simbad = query_simbad_cone(ra, dec, radius_arcsec=6.0)

    return _clean({
        "bench_id": bid,
        "source_id": sid,
        "channel": t["channel"],
        "ra": ra,
        "dec": dec,
        "phot_g_mean_mag": gmag,
        "bp_rp": bp_rp,
        "parallax": plx,
        "parallax_error": plx_err,
        "m1_msun": m1,
        "m2_med_msun": m2,
        "m2_p05_msun": t.get("m2_p05_msun"),
        "period_med_d": t.get("period_med_d"),
        "ecc_med": t.get("ecc_med"),
        "rv_verdict": t.get("rv_verdict"),
        "in_gaia_dr3_tbooc": t.get("in_gaia_dr3_tbooc"),
        "ag_gspphot": ag,
        "teff_gspphot": t.get("teff_gspphot"),
        "logg_gspphot": t.get("logg_gspphot"),
        "n_base_sed_pts": int(len(base_sed)),
        "sfd": sfd,
        "galex": galex,
        "uvot": uvot,
        "blue_u": blue_u,
        "xray": xray,
        "veto": veto,
        "simbad": simbad,
        "uv_sed_rows": uv_rows.to_dict(orient="records") if not uv_rows.empty else [],
        "elapsed_s": round(time.time() - t0, 2),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "/tmp/wave2_t3_shard"))
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = json.loads(Path(args.manifest).read_text())["targets"]
    mine = targets[idx * len(targets) // total : (idx + 1) * len(targets) // total]

    sed_all = pd.read_parquet(REPO_ROOT / "data" / "discovery_seds.parquet")
    sed_all["bench_id"] = sed_all["bench_id"].astype(str)

    t0 = time.time()
    results = []
    for t in mine:
        try:
            results.append(process_target(t, sed_all))
        except Exception as exc:
            results.append({
                "bench_id": t.get("bench_id"),
                "source_id": int(t["source_id"]),
                "channel": t.get("channel"),
                "error": str(exc),
                "veto": {"uv_ir_status": "ERROR"},
            })

    out_path = out_dir / "track3_shard.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "worker": idx,
                "total_workers": total,
                "n_targets": len(mine),
                "seconds": round(time.time() - t0, 2),
                "results": results,
            },
            f,
        )
    st_counts: Dict[str, int] = {}
    for r in results:
        st = (r.get("veto") or {}).get("uv_ir_status", "ERROR")
        st_counts[st] = st_counts.get(st, 0) + 1
    print(f"worker {idx}: {len(mine)} giants done in {time.time() - t0:.1f}s | {st_counts}")


if __name__ == "__main__":
    main()
