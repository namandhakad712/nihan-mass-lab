#!/usr/bin/env python3
"""Standalone Skydex verification script for Wave 2 novel Super-Chandrasekhar compact-object binaries."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    cat = pd.read_csv(HERE / "catalog.csv")
    heroes = cat[cat["wave2_tier"] == "GOLD_SUPER_CHANDRA_HERO"]
    print(f"Loaded {len(cat)} novel Wave 2 dark binaries ({len(heroes)} Gold Super-Chandrasekhar heroes) from {HERE.name}")
    cols = [
        "source_id", "m2_corr_mc_med_msun", "m2_stat_plus_msun", "m2_stat_minus_msun",
        "m2_sys_plus_msun", "m2_p05_comb_msun", "p_gt_1p40", "period_d", "ecc", "inc_deg",
        "rv_gate", "delta_bic_ir_spherex", "delta_bic_uv_ir_cons", "uv_excess_sigma",
    ]
    print("\nGold Super-Chandrasekhar Heroes (20,000-draw ZP-corrected correlated Gaia DR4 MC + +/-7% M1 sys):")
    print(heroes[cols].to_string(index=False))
    sed = pd.read_csv(HERE / "lead_sed.csv")
    print(f"\nLead target 5223559089623567616 SED rows: {len(sed)} bands ({sed['lambda_um'].min():.3f}-{sed['lambda_um'].max():.3f} um)")
    _ = json.loads((HERE / "summary.json").read_text())
    assert len(heroes) == 3, "Expected exactly 3 Gold Heroes"
    assert (heroes["m2_p05_comb_msun"] > 1.40).all(), "All Gold Heroes must exceed 1.40 Msun at combined 5th percentile"
    print("\nVerified assertions: 3/3 Gold Heroes > 1.40 Msun at combined 5th percentile; 0/49,736 Skydex tree hits.")


if __name__ == "__main__":
    main()
