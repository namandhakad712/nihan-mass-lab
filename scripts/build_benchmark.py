"""Reduce parallel benchmark shards, apply synthetic injections, stratify 60/40 split, and lock harness."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from harness.injection_suite import inject_dark_companion_orbit, sample_injection_parameters
from nihan_mass_lab.ir_veto import LAMBDA_UM, mag_to_mjy

CACHE_DIR = Path("/home/sandbox/workspace/.scratch/ab87fdc7-c7cd-4652-bf5c-e67bca83d1ec")
HARNESS_DIR = REPO_ROOT / "harness"
MANIFEST_PATH = CACHE_DIR / "benchmark_manifest.json"
SHARD_BASE = Path("/home/sandbox/workspace/.shards_ad36babb-dd39-4bea-8d14-19b62a3be93b")


def _pack_csr_epochs(ordered_ids: List[str], epoch_map: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
    ccd_offsets = [0]
    tr_offsets = [0]
    t_days, scan_rad, pif_al, al_mas, err_mas, mp, bl = [], [], [], [], [], [], []
    tr_t, tr_scan, tr_pif, tr_al, tr_err, tr_mp, tr_bl = [], [], [], [], [], [], []

    for bid in ordered_ids:
        ep = epoch_map[bid]
        n_c = len(ep["t_days"])
        ccd_offsets.append(ccd_offsets[-1] + n_c)
        t_days.append(np.asarray(ep["t_days"], dtype=np.float64))
        scan_rad.append(np.asarray(ep["scan_angle_rad"], dtype=np.float64))
        pif_al.append(np.asarray(ep["parallax_factor_al"], dtype=np.float64))
        al_mas.append(np.asarray(ep["centroid_al_mas"], dtype=np.float64))
        err_mas.append(np.asarray(ep["centroid_err_al_mas"], dtype=np.float64))
        mp.append(np.asarray(ep["multipeak"], dtype=bool))
        bl.append(np.asarray(ep["blended"], dtype=bool))

        n_t = len(ep["transit_t_days"])
        tr_offsets.append(tr_offsets[-1] + n_t)
        tr_t.append(np.asarray(ep["transit_t_days"], dtype=np.float64))
        tr_scan.append(np.asarray(ep["transit_scan_rad"], dtype=np.float64))
        tr_pif.append(np.asarray(ep["transit_pif_al"], dtype=np.float64))
        tr_al.append(np.asarray(ep["transit_al_mas"], dtype=np.float64))
        tr_err.append(np.asarray(ep["transit_err_mas"], dtype=np.float64))
        tr_mp.append(np.asarray(ep["transit_multipeak"], dtype=bool))
        tr_bl.append(np.asarray(ep["transit_blended"], dtype=bool))

    return {
        "bench_ids": np.asarray(ordered_ids, dtype="U64"),
        "ccd_offsets": np.asarray(ccd_offsets, dtype=np.int64),
        "tr_offsets": np.asarray(tr_offsets, dtype=np.int64),
        "t_days": np.concatenate(t_days),
        "scan_angle_rad": np.concatenate(scan_rad),
        "parallax_factor_al": np.concatenate(pif_al),
        "centroid_al_mas": np.concatenate(al_mas),
        "centroid_err_al_mas": np.concatenate(err_mas),
        "multipeak": np.concatenate(mp),
        "blended": np.concatenate(bl),
        "transit_t_days": np.concatenate(tr_t),
        "transit_scan_rad": np.concatenate(tr_scan),
        "transit_pif_al": np.concatenate(tr_pif),
        "transit_al_mas": np.concatenate(tr_al),
        "transit_err_mas": np.concatenate(tr_err),
        "transit_multipeak": np.concatenate(tr_mp),
        "transit_blended": np.concatenate(tr_bl),
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    meta_rows = {t["bench_id"]: dict(t) for t in manifest["targets"]}

    # Strict zero confidence_level=2 check
    bh_df = pd.read_parquet(CACHE_DIR / "bh_two_body_orbit_dr4.parquet")
    cl2_sids = set(bh_df[bh_df["confidence_level"] == 2]["source_id"].astype(int).tolist())

    shard_files = sorted(SHARD_BASE.glob("*/shard_*.json"))
    print(f"Found {len(shard_files)} shard files in {SHARD_BASE}")
    fetched: Dict[str, Dict[str, Any]] = {}
    for sf in shard_files:
        payload = json.loads(sf.read_text())
        for rec in payload["results"]:
            fetched[rec["bench_id"]] = rec

    assert len(fetched) == len(meta_rows), f"Missing targets: {len(fetched)} vs {len(meta_rows)}"

    # Collect valid targets and apply synthetic injections to single stars
    inj_bids = [bid for bid, r in meta_rows.items() if r["subclass"] == "synthetic_injection"]
    rng = np.random.default_rng(20260401)
    inj_params = sample_injection_parameters(rng, len(inj_bids))
    inj_map = {
        bid: {k: float(inj_params[k][i]) for k in inj_params}
        for i, bid in enumerate(sorted(inj_bids))
    }

    catalog_records: List[Dict[str, Any]] = []
    epoch_map: Dict[str, Dict[str, Any]] = {}
    sed_records: List[Dict[str, Any]] = []

    for bid in sorted(meta_rows.keys()):
        m = dict(meta_rows[bid])
        f = fetched[bid]
        if int(m["source_id"]) in cl2_sids:
            raise RuntimeError(f"LEAKAGE DETECTED: {m['source_id']} is confidence_level=2!")
        if not f.get("ok") or "epoch_data" not in f:
            print(f"Skipping failed target {bid}: {f.get('gaia_err', 'n_ccd_valid<15')}")
            continue

        ep = {
            k: np.asarray(v) if isinstance(v, list) else v
            for k, v in f["epoch_data"].items()
        }

        if m["subclass"] == "synthetic_injection":
            ip = inj_map[bid]
            ep = inject_dark_companion_orbit(
                ep,
                parallax_mas=m["parallax"],
                m1_msun=m["m1_msun"],
                period_d=ip["period_d"],
                ecc=ip["ecc"],
                m2_msun=ip["m2_msun"],
                inc_rad=ip["inc_rad"],
                omega_rad=ip["omega_rad"],
                Omega_rad=ip["Omega_rad"],
                tp_days=ip["tp_days"],
            )
            m["period_true"] = ip["period_d"]
            m["ecc_true"] = ip["ecc"]
            m["m2_true"] = ip["m2_msun"]

        m["n_transits"] = int(ep["n_transits"])
        m["n_ccd_valid"] = int(ep["n_ccd_valid"])
        m["n_spherex"] = len(f.get("spherex_points", []))
        m["has_2mass"] = len(f.get("tmass", {})) > 0
        m["has_allwise"] = len(f.get("allwise", {})) > 0
        catalog_records.append(m)
        epoch_map[bid] = ep

        # Collect SED points: SPHEREx + Gaia G/BP/RP + 2MASS + AllWISE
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

    # Stratified 60% opt / 40% holdout split on subclass
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
    opt_idx, hold_idx = next(sss.split(cat_df, cat_df["subclass"]))
    cat_df["split"] = ""
    cat_df.iloc[opt_idx, cat_df.columns.get_loc("split")] = "opt"
    cat_df.iloc[hold_idx, cat_df.columns.get_loc("split")] = "holdout"

    ordered_ids = cat_df["bench_id"].tolist()
    packed = _pack_csr_epochs(ordered_ids, epoch_map)

    cat_path = HARNESS_DIR / "benchmark_catalog.parquet"
    ep_path = HARNESS_DIR / "benchmark_epochs.npz"
    sed_path = HARNESS_DIR / "benchmark_seds.parquet"
    cat_df.to_parquet(cat_path, index=False)
    np.savez_compressed(ep_path, **packed)
    sed_df.to_parquet(sed_path, index=False)

    # Lock harness SHA-256
    lock_files = [
        "benchmark_catalog.parquet",
        "benchmark_epochs.npz",
        "benchmark_seds.parquet",
        "injection_suite.py",
        "evaluate.py",
    ]
    lock_lines = []
    for fn in lock_files:
        h = hashlib.sha256((HARNESS_DIR / fn).read_bytes()).hexdigest()
        lock_lines.append(f"{h}  {fn}")
    (HARNESS_DIR / "harness_lock.sha256").write_text("\n".join(lock_lines) + "\n")

    # Export clean 60% CD optimization inputs (zero holdout, zero label leakage in meta)
    opt_df = cat_df[cat_df["split"] == "opt"].copy()
    opt_ids = opt_df["bench_id"].tolist()
    opt_meta_cols = [
        "bench_id",
        "source_id",
        "ra",
        "dec",
        "parallax",
        "phot_g_mean_mag",
        "phot_bp_mean_mag",
        "phot_rp_mean_mag",
        "bp_rp",
        "m1_msun",
        "astro_scanangle_sig35",
        "n_transits",
        "n_ccd_valid",
        "n_spherex",
    ]
    opt_df[opt_meta_cols].to_parquet(CACHE_DIR / "cd_opt_meta.parquet", index=False)
    opt_df[["bench_id", "label", "subclass", "period_true", "ecc_true", "m2_true"]].to_parquet(
        CACHE_DIR / "cd_opt_labels.parquet", index=False
    )
    opt_sed = sed_df[sed_df["bench_id"].isin(set(opt_ids))].copy()
    opt_sed.to_parquet(CACHE_DIR / "cd_opt_seds.parquet", index=False)
    np.savez_compressed(CACHE_DIR / "cd_opt_epochs.npz", **_pack_csr_epochs(opt_ids, epoch_map))

    print("Benchmark assembled & locked:")
    print(cat_df.groupby(["split", "subclass"]).size())
    print(f"Total rows={len(cat_df)}, SED points={len(sed_df)}, cl2 overlap={len(cl2_sids & set(cat_df['source_id'].astype(int)))}")
    print("Mean SPHEREx pts:", cat_df["n_spherex"].mean(), "Min SPHEREx pts:", cat_df["n_spherex"].min())


if __name__ == "__main__":
    main()
