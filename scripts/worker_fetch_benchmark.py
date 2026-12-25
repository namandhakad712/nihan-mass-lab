"""Parallel worker for fetching Gaia DR4 EPOCH_ASTROMETRY + SPHEREx DR1 + 2MASS + AllWISE."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import fetch_2mass_irsa, fetch_allwise_vizier
from nihan_mass_lab.gaia_client import fetch_epoch_astrometry
from nihan_mass_lab.spherex_client import fetch_spherex_spectrum


def process_target(row: dict) -> dict:
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])
    out = {"source_id": sid, "bench_id": row["bench_id"], "ok": False}

    # 1. Gaia DR4 EPOCH_ASTROMETRY
    try:
        ep = fetch_epoch_astrometry(sid, timeout=120, max_retries=4)
        out["n_transits"] = int(ep.get("n_transits", 0))
        out["n_ccd_valid"] = int(ep.get("n_ccd_valid", 0))
        if out["n_ccd_valid"] > 0:
            out["epoch_data"] = {
                k: ep[k].tolist() if isinstance(ep[k], np.ndarray) else ep[k]
                for k in (
                    "n_transits",
                    "n_ccd_valid",
                    "t_ref_tcb_days",
                    "t_days",
                    "scan_angle_rad",
                    "parallax_factor_al",
                    "centroid_al_mas",
                    "centroid_err_al_mas",
                    "multipeak",
                    "blended",
                    "transit_t_days",
                    "transit_scan_rad",
                    "transit_pif_al",
                    "transit_al_mas",
                    "transit_err_mas",
                    "transit_multipeak",
                    "transit_blended",
                )
            }
    except Exception as exc:
        out["gaia_err"] = str(exc)

    # 2. SPHEREx DR1 forced photometry (2 representative frames per detector = up to 12 frames)
    try:
        sp_df = fetch_spherex_spectrum(ra, dec, max_per_detector=2, cutout_arcsec=30, timeout=25)
        if not sp_df.empty:
            out["spherex_points"] = sp_df[
                ["detector", "lambda_um", "dlambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio"]
            ].to_dict(orient="records")
        else:
            out["spherex_points"] = []
    except Exception as exc:
        out["spherex_points"] = []
        out["spherex_err"] = str(exc)

    # 3. 2MASS & AllWISE
    try:
        out["tmass"] = fetch_2mass_irsa(ra, dec)
    except Exception as exc:
        out["tmass"] = {}
        out["tmass_err"] = str(exc)
    try:
        out["allwise"] = fetch_allwise_vizier(ra, dec)
    except Exception as exc:
        out["allwise"] = {}
        out["wise_err"] = str(exc)

    out["ok"] = out.get("n_ccd_valid", 0) >= 15
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    idx = int(os.environ["VMPARALLEL_INSTANCE_INDEX"])
    total = int(os.environ["VMPARALLEL_TOTAL_INSTANCES"])
    out_dir = Path(os.environ["VMPARALLEL_INSTANCE_DIR"])

    manifest = json.loads(Path(args.manifest).read_text())
    pieces = manifest["targets"]
    mine = pieces[idx * len(pieces) // total : (idx + 1) * len(pieces) // total]

    t0 = time.time()
    results = [process_target(p) for p in mine]
    out_path = out_dir / f"shard_{idx:03d}.json"
    with open(out_path, "w") as f:
        json.dump({"worker": idx, "seconds": time.time() - t0, "results": results}, f)
    n_ok = sum(1 for r in results if r.get("ok"))
    print(f"worker {idx}: {n_ok}/{len(results)} ok in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
