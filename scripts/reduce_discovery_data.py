"""Reduce parallel Phase 2 discovery shards into data/discovery_* CSR datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from nihan_mass_lab.ir_veto import LAMBDA_UM, mag_to_mjy
from scripts.build_benchmark import _pack_csr_epochs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--shard-base", required=True)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    meta_rows = {t["bench_id"]: dict(t) for t in manifest["targets"]}
    shard_base = Path(args.shard_base)
    shard_files = sorted(shard_base.glob("*/shard_*.json"))
    print(f"Found {len(shard_files)} shard files in {shard_base}")

    fetched: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        payload = json.loads(sf.read_text())
        for rec in payload["results"]:
            fetched[rec["bench_id"]] = rec

    print(f"Fetched {len(fetched)}/{len(meta_rows)} targets.")

    catalog_records: List[Dict[str, Any]] = []
    epoch_map: Dict[str, Dict[str, Any]] = {}
    sed_records: List[Dict[str, Any]] = []

    for bid in sorted(meta_rows.keys()):
        m = dict(meta_rows[bid])
        f = fetched.get(bid)
        if not f or not f.get("ok") or "epoch_data" not in f:
            print(f"Skipping {bid}: {f.get('gaia_err', 'missing_or_short') if f else 'missing_shard'}")
            continue

        ep = {k: np.asarray(v) if isinstance(v, list) else v for k, v in f["epoch_data"].items()}
        m["all_channels"] = ",".join(m.get("all_channels", [m["channel"]]))
        m["n_transits"] = int(ep["n_transits"])
        m["n_ccd_valid"] = int(ep["n_ccd_valid"])
        m["n_spherex"] = len(f.get("spherex_points", []))
        m["has_2mass"] = len(f.get("tmass", {})) > 0
        m["has_allwise"] = len(f.get("allwise", {})) > 0
        catalog_records.append(m)
        epoch_map[bid] = ep

        for sp in f.get("spherex_points", []):
            sed_records.append(
                {
                    "bench_id": bid,
                    "source": "SPHEREx",
                    "band": f"D{int(sp['detector'])}",
                    "lambda_um": float(sp["lambda_um"]),
                    "dlambda_um": float(sp["dlambda_um"]),
                    "flux_mjy": float(sp["flux_mjy"]),
                    "flux_err_mjy": float(sp["flux_err_mjy"]),
                    "edge_excess_ratio": float(sp.get("edge_excess_ratio", 0.0)),
                }
            )
        for band, col in [("G", "phot_g_mean_mag"), ("BP", "phot_bp_mean_mag"), ("RP", "phot_rp_mean_mag")]:
            mv = m.get(col, np.nan)
            if np.isfinite(mv):
                fl, fe = mag_to_mjy(float(mv), band, 0.02)
                sed_records.append(
                    {
                        "bench_id": bid,
                        "source": "Gaia",
                        "band": band,
                        "lambda_um": LAMBDA_UM[band],
                        "dlambda_um": 0.1,
                        "flux_mjy": fl,
                        "flux_err_mjy": fe,
                        "edge_excess_ratio": 0.0,
                    }
                )
        tm = f.get("tmass", {})
        for band in ("J", "H", "Ks"):
            if f"{band}_mag" in tm:
                fl, fe = mag_to_mjy(float(tm[f"{band}_mag"]), band, float(tm.get(f"{band}_err", 0.04)))
                sed_records.append(
                    {
                        "bench_id": bid,
                        "source": "2MASS",
                        "band": band,
                        "lambda_um": LAMBDA_UM[band],
                        "dlambda_um": 0.2,
                        "flux_mjy": fl,
                        "flux_err_mjy": fe,
                        "edge_excess_ratio": 0.0,
                    }
                )
        aw = f.get("allwise", {})
        for band in ("W1", "W2"):
            if f"{band}_mag" in aw:
                fl, fe = mag_to_mjy(float(aw[f"{band}_mag"]), band, float(aw.get(f"{band}_err", 0.04)))
                sed_records.append(
                    {
                        "bench_id": bid,
                        "source": "AllWISE",
                        "band": band,
                        "lambda_um": LAMBDA_UM[band],
                        "dlambda_um": 0.5,
                        "flux_mjy": fl,
                        "flux_err_mjy": fe,
                        "edge_excess_ratio": 0.0,
                    }
                )

    cat_df = pd.DataFrame(catalog_records)
    sed_df = pd.DataFrame(sed_records)
    ordered_ids = cat_df["bench_id"].tolist()
    packed = _pack_csr_epochs(ordered_ids, epoch_map)

    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cat_df.to_parquet(data_dir / "discovery_catalog.parquet", index=False)
    np.savez_compressed(data_dir / "discovery_epochs.npz", **packed)
    sed_df.to_parquet(data_dir / "discovery_seds.parquet", index=False)

    print("Discovery dataset reduced:")
    print(cat_df["channel"].value_counts())
    print(f"Total discovery stars={len(cat_df)}, SED pts={len(sed_df)}, mean SPHEREx={cat_df['n_spherex'].mean():.1f}")


if __name__ == "__main__":
    main()
