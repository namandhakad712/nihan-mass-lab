#!/usr/bin/env python3
"""Standalone verification script for Wave 2B Super-Chandrasekhar UNVERIFIED_EPOCH_CANDIDATE bundle."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    cat = pd.read_csv(HERE / "catalog.csv")
    top3 = cat[cat["wave2b_tier"].isin(["UNVERIFIED_EPOCH_CANDIDATE", "HIGH_RISK_UNVERIFIED_EPOCH_CANDIDATE"])]
    print(f"Loaded {len(cat)} novel Wave 2B dark binary candidates ({len(top3)} Super-Chandrasekhar top-3, epoch-pending) from {HERE.name}")
    cols = [
        "source_id", "wave2b_tier", "m2_corr_mc_med_msun", "m2_p05_comb_msun", "period_d",
        "astrometric_gof_al", "astro_scanangle_sig35", "rv_gate_wave2b", "tess_mad_pct", "delta_bic_uv_ir_cons",
    ]
    print("\nWave 2B Forensic Scorecard (All 3 HELD pending ESA Gaia DataLink epoch bootstrap):")
    print(top3[cols].to_string(index=False))
    sed = pd.read_csv(HERE / "lead_sed.csv")
    print(f"\nCleanest SED (2244790053399892608) rows: {len(sed)} bands ({sed['lambda_um'].min():.3f}-{sed['lambda_um'].max():.3f} um)")
    summary = json.loads((HERE / "summary.json").read_text())
    assert len(top3) == 3, "Expected 3 top Super-Chandrasekhar candidates"
    assert (top3["m2_p05_comb_msun"] > 1.40).all(), "All 3 must exceed 1.40 Msun at combined 5th percentile"
    assert summary["submission_status"] == "HOLD_PENDING_GAIA_DATALINK_EPOCH_BOOTSTRAP"
    assert (top3["rv_gate_wave2b"] != "CONFIRMED_RV_WOBBLE").all(), "No faint star may be claimed CONFIRMED_RV_WOBBLE"
    print("\nVerified Wave 2B assertions: 0 faint-star RVS overclaims; 3/3 honestly held as UNVERIFIED_EPOCH_CANDIDATE pending DataLink.")


if __name__ == "__main__":
    main()
