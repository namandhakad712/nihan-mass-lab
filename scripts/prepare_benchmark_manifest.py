"""Build the benchmark target manifest (strictly excluding confidence_level == 2)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.environ.get("NIHAN_CACHE_DIR", REPO_ROOT / "cache"))
OUT_MANIFEST = CACHE_DIR / "benchmark_manifest.json"


def main():
    bh = pd.read_parquet(CACHE_DIR / "bh_two_body_orbit_dr4.parquet")
    cb = pd.read_parquet(CACHE_DIR / "channel_b_top500.parquet")
    single = pd.read_parquet(CACHE_DIR / "clean_single_candidates.parquet")
    cov = pd.read_parquet(CACHE_DIR / "spherex_coverage_probe.parquet")

    # Verify zero confidence_level == 2 leakage
    cl1 = bh[bh["confidence_level"] == 1].copy()
    cl3 = bh[bh["confidence_level"] == 3].copy()
    assert set(cl1["confidence_level"]) == {1}
    assert set(cl3["confidence_level"]) == {3}

    # Filter single stars confirmed to have SPHEREx DR1 frames (take 65 so >=60 succeed DataLink)
    sp_ok_single = set(cov[(cov["cls"] == "single") & (cov["n_spherex"] > 0)]["source_id"].tolist())
    single_sel = single[single["source_id"].isin(sp_ok_single)].head(65).copy()

    # Select 20 EclipsingBinary / SB2 / EclipsingSpectroSB2 / EclipsingSpectroSB1 impostors with SPHEREx DR1
    sp_ok_eb = set(cov[(cov["cls"] == "eb_sb2") & (cov["n_spherex"] > 0)]["source_id"].tolist())
    eb_sel = cb[
        cb["source_id"].isin(sp_ok_eb)
        & cb["solution_type"].isin(["EclipsingBinary", "SB2", "EclipsingSpectroSB2", "EclipsingSpectroSB1"])
    ].head(20).copy()

    targets = []
    for _, r in cl1.iterrows():
        targets.append(
            {
                "bench_id": f"cl1_{int(r['source_id'])}",
                "subclass": "cl1_bh",
                "label": 1,
                "source_id": int(r["source_id"]),
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "name": str(r.get("gaia_black_hole_name", "")),
                "refute_reason": "",
                "solution_type": str(r.get("solution_type", "")),
                "period_true": float(r["period"]),
                "ecc_true": float(r["eccentricity"]),
                "m1_msun": float(r["m1"]) if pd.notna(r.get("m1")) else 1.0,
                "m2_true": float(r["m2"]) if pd.notna(r.get("m2")) else 5.0,
                "parallax": float(r["parallax"]),
                "phot_g_mean_mag": float(r["phot_g_mean_mag"]),
                "phot_bp_mean_mag": float(r["phot_bp_mean_mag"]) if pd.notna(r.get("phot_bp_mean_mag")) else float("nan"),
                "phot_rp_mean_mag": float(r["phot_rp_mean_mag"]) if pd.notna(r.get("phot_rp_mean_mag")) else float("nan"),
                "bp_rp": float(r["bp_rp"]) if pd.notna(r.get("bp_rp")) else 1.0,
                "ruwe": float(r["ruwe"]) if pd.notna(r.get("ruwe")) else 1.0,
                "significance": float(r["significance"]) if pd.notna(r.get("significance")) else 0.0,
                "gof": float(r["gof"]) if pd.notna(r.get("gof")) else 0.0,
                "astro_scanangle_sig35": float(r["astro_scanangle_sig35"]) if pd.notna(r.get("astro_scanangle_sig35")) else 0.0,
            }
        )

    for _, r in single_sel.iterrows():
        bp_rp = float(r["bp_rp"]) if pd.notna(r.get("bp_rp")) else 0.9
        m1_est = float(max(0.55, min(1.5, 1.35 - 0.35 * bp_rp)))
        targets.append(
            {
                "bench_id": f"inj_{int(r['source_id'])}",
                "subclass": "synthetic_injection",
                "label": 1,
                "source_id": int(r["source_id"]),
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "name": f"Inj_{int(r['source_id'])}",
                "refute_reason": "",
                "solution_type": "SingleStar+SyntheticDarkOrbit",
                "period_true": float("nan"),
                "ecc_true": float("nan"),
                "m1_msun": m1_est,
                "m2_true": float("nan"),
                "parallax": float(r["parallax"]),
                "phot_g_mean_mag": float(r["phot_g_mean_mag"]),
                "phot_bp_mean_mag": float(r["phot_bp_mean_mag"]) if pd.notna(r.get("phot_bp_mean_mag")) else float("nan"),
                "phot_rp_mean_mag": float(r["phot_rp_mean_mag"]) if pd.notna(r.get("phot_rp_mean_mag")) else float("nan"),
                "bp_rp": bp_rp,
                "ruwe": float(r["ruwe"]) if pd.notna(r.get("ruwe")) else 1.0,
                "significance": 0.0,
                "gof": 1.0,
                "astro_scanangle_sig35": float(r["astro_scanangle_sig35"]) if pd.notna(r.get("astro_scanangle_sig35")) else 1.0,
            }
        )

    for _, r in cl3.iterrows():
        targets.append(
            {
                "bench_id": f"cl3_{int(r['source_id'])}",
                "subclass": "real_impostor",
                "label": 0,
                "source_id": int(r["source_id"]),
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "name": str(r.get("gaia_black_hole_name", "")),
                "refute_reason": str(r.get("refute_reason", "")),
                "solution_type": str(r.get("solution_type", "")),
                "period_true": float(r["period"]) if pd.notna(r.get("period")) else float("nan"),
                "ecc_true": float(r["eccentricity"]) if pd.notna(r.get("eccentricity")) else float("nan"),
                "m1_msun": float(r["m1"]) if pd.notna(r.get("m1")) else 1.0,
                "m2_true": float(r["m2"]) if pd.notna(r.get("m2")) else float("nan"),
                "parallax": float(r["parallax"]),
                "phot_g_mean_mag": float(r["phot_g_mean_mag"]),
                "phot_bp_mean_mag": float(r["phot_bp_mean_mag"]) if pd.notna(r.get("phot_bp_mean_mag")) else float("nan"),
                "phot_rp_mean_mag": float(r["phot_rp_mean_mag"]) if pd.notna(r.get("phot_rp_mean_mag")) else float("nan"),
                "bp_rp": float(r["bp_rp"]) if pd.notna(r.get("bp_rp")) else 1.0,
                "ruwe": float(r["ruwe"]) if pd.notna(r.get("ruwe")) else 1.0,
                "significance": float(r["significance"]) if pd.notna(r.get("significance")) else 0.0,
                "gof": float(r["gof"]) if pd.notna(r.get("gof")) else 0.0,
                "astro_scanangle_sig35": float(r["astro_scanangle_sig35"]) if pd.notna(r.get("astro_scanangle_sig35")) else 0.0,
            }
        )

    for _, r in eb_sel.iterrows():
        bp_rp = float(r["bp_rp"]) if pd.notna(r.get("bp_rp")) else 1.0
        targets.append(
            {
                "bench_id": f"eb_{int(r['source_id'])}",
                "subclass": "real_impostor",
                "label": 0,
                "source_id": int(r["source_id"]),
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "name": f"Impostor_{int(r['source_id'])}",
                "refute_reason": str(r.get("solution_type", "")),
                "solution_type": str(r.get("solution_type", "")),
                "period_true": float(r["period"]) if pd.notna(r.get("period")) else float("nan"),
                "ecc_true": float(r["eccentricity"]) if pd.notna(r.get("eccentricity")) else float("nan"),
                "m1_msun": float(r["m1"]) if pd.notna(r.get("m1")) else 1.0,
                "m2_true": float(r["m2"]) if pd.notna(r.get("m2")) else float("nan"),
                "parallax": float(r["parallax"]),
                "phot_g_mean_mag": float(r["phot_g_mean_mag"]),
                "phot_bp_mean_mag": float("nan"),
                "phot_rp_mean_mag": float("nan"),
                "bp_rp": bp_rp,
                "ruwe": float(r["ruwe"]) if pd.notna(r.get("ruwe")) else 1.0,
                "significance": float(r["significance"]) if pd.notna(r.get("significance")) else 0.0,
                "gof": float(r["gof"]) if pd.notna(r.get("gof")) else 0.0,
                "astro_scanangle_sig35": float(r["astro_scanangle_sig35"]) if pd.notna(r.get("astro_scanangle_sig35")) else 0.0,
            }
        )

    # Assert strictly zero confidence_level=2 source_ids
    cl2_sids = set(bh[bh["confidence_level"] == 2]["source_id"].astype(int).tolist())
    manifest_sids = {t["source_id"] for t in targets}
    assert len(cl2_sids & manifest_sids) == 0, "LEAKAGE: confidence_level=2 found in manifest!"

    OUT_MANIFEST.write_text(json.dumps({"targets": targets}, indent=2))
    print(f"Wrote {len(targets)} benchmark targets to {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
