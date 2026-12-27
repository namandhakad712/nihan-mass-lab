#!/usr/bin/env python3
"""Stage 3A parallel worker for Wave 2 Tracks 1 & 2: fast concurrent Gaia DR4 EPOCH_ASTROMETRY + 2MASS + AllWISE."""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

socket.setdefaulttimeout(25)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.archive_client import fetch_2mass_irsa, fetch_allwise_vizier
from nihan_mass_lab.gaia_client import fetch_epoch_astrometry


def process_target(row: dict) -> dict:
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])
    out = {"source_id": sid, "bench_id": row["bench_id"], "channel": row["channel"], "ok": False}

    # 1. Gaia DR4 EPOCH_ASTROMETRY
    try:
        ep = fetch_epoch_astrometry(sid, timeout=30, max_retries=3)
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

    # 2. Fast 2MASS & AllWISE broad-band IR (SPHEREx DR1 + UV/X-ray runs in Stage 4 on shortlisted finalists)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "/tmp/wave2_t12_shard"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text())
    pieces = manifest["targets"]
    mine = pieces[idx * len(pieces) // total : (idx + 1) * len(pieces) // total]

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(process_target, p) for p in mine]
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception as exc:
                results.append({"bench_id": "unknown", "ok": False, "err": str(exc)})

    out_path = out_dir / f"shard_{idx:03d}.json"
    with open(out_path, "w") as f:
        json.dump({"worker": idx, "seconds": round(time.time() - t0, 2), "results": results}, f)
    n_ok = sum(1 for r in results if r.get("ok"))
    n_tm = sum(1 for r in results if len(r.get("tmass") or {}) > 0)
    print(f"worker {idx}: {n_ok}/{len(results)} ep_ok | {n_tm} w/2MASS in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
