#!/usr/bin/env python3
"""Update docs/data/site_payload.json with the two Wave 2C GOLD 7-gate
epoch-confirmed Super-Chandrasekhar discoveries while preserving all Wave 1 data."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAYLOAD_PATH = ROOT / "docs" / "data" / "site_payload.json"
W2C_JSON = ROOT / "data" / "wave2c_epoch_verification.json"


def build_wave2c_orbit(rec: dict, label: str, description: str, note: str) -> dict:
    m = rec["mcmc_epoch"]
    ctrl = rec["neighbor_controls_15"]
    m1 = float(rec["m1_msun"])
    m2 = float(m["m2_msun"]["median"])
    p_d = float(m["period_d"]["median"])
    p_yr = p_d / 365.25
    a_tot_au = ((p_yr ** 2) * (m1 + m2)) ** (1.0 / 3.0)
    a1_au = a_tot_au * m2 / (m1 + m2)
    a2_au = a_tot_au * m1 / (m1 + m2)
    plx_med = float(m["parallax_mas"]["median"])
    dist_pc = 1000.0 / plx_med

    return {
        "source_id": str(rec["source_id"]),
        "label": label,
        "tag": "NEW_DR4_ONLY",
        "description": description,
        "ra_deg": round(float(rec["ra_deg"]), 6),
        "dec_deg": round(float(rec["dec_deg"]), 6),
        "g_mag": round(float(rec["phot_g_mean_mag"]), 3),
        "distance_pc": round(dist_pc, 2),
        "m1_msun": round(m1, 4),
        "m2_msun": round(m2, 4),
        "m2_stat_plus": round(float(m["m2_msun"]["p84"]) - m2, 4),
        "m2_stat_minus": round(m2 - float(m["m2_msun"]["p16"]), 4),
        "m2_sys_plus": round(float(m["m2_sys_plus_msun"]), 4),
        "m2_sys_minus": round(float(m["m2_sys_minus_msun"]), 4),
        "m2_p05_stat": round(float(m["m2_p05_combined"]), 4),
        "period_d": round(p_d, 3),
        "ecc": round(float(m["ecc"]["median"]), 4),
        "inc_deg": round(float(m["inc_deg"]["median"]), 2),
        "omega_deg": round(float(m["omega_deg"]["median"]), 2),
        "Omega_deg": round(float(m["Omega_deg"]["median"]), 2),
        "a0_mas": round(float(m["a0_mas"]["median"]), 4),
        "a_tot_au": round(a_tot_au, 4),
        "a1_au": round(a1_au, 4),
        "a2_au": round(a2_au, 4),
        "k1_pred_kms": round(float(m["K1_pred_kms"]["median"]), 2),
        "k1_obs_kms": None,
        "k1_obs_err_kms": None,
        "rv_verdict": str(rec["rv_gate_wave2b"]),
        "delta_bic_ir": round(float(rec["delta_bic_uv_ir_cons"]), 2),
        "rhat_max": round(float(m["rhat_max"]), 4),
        "controls_max_dchi2": round(float(ctrl["control_max_dchi2_vs_scan"]), 2),
        "target_dchi2": round(float(rec["dchi2_vs_scan"]), 1),
        "note": note,
    }


def main() -> None:
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    w2c = json.loads(W2C_JSON.read_text(encoding="utf-8"))["targets"]

    r224 = w2c["2244790053399892608"]
    r540 = w2c["5400670862165771008"]

    orb_224 = build_wave2c_orbit(
        r224,
        label="WAVE 2C GOLD: Gaia DR4 2244790053399892608",
        description="G-dwarf + Super-Chandrasekhar NS (1.954 Msun, P=67.43 d, 7-Gate Epoch Confirmed)",
        note=(
            "74 clean transits (0% multipeak/blended), sigma_jit=0.0182 mas, Boot(200) 0% drift, "
            "Split-Half & LOTO(20) PASS, 15 controls 8.1x (372.7 vs 46.0), GALEX NUV +0.15σ, "
            "Pan-STARRS isolated (14.6\"), TESS S15 2.795 d spots; pending 2-epoch optical RVs (K1=35.8 km/s)."
        ),
    )
    orb_540 = build_wave2c_orbit(
        r540,
        label="WAVE 2C GOLD: Gaia DR4 5400670862165771008",
        description="K-dwarf + Super-Chandrasekhar NS (1.797 Msun, P=423.13 d, 7-Gate Epoch Confirmed)",
        note=(
            "86 clean transits (0% multipeak/blended), sigma_jit=0.0135 mas, Boot(200) 0% drift, "
            "Split-Half & LOTO(20) PASS, 15 controls 55.3x (608.5 vs 11.0), TESS S9 flat (raw MAD=0.26%, "
            "1.4826xMAD=0.375%), DESI DR10 +3.26m red neighbor 5.05\" N (conservative dark limit); pending RVs (K1=24.9 km/s)."
        ),
    )

    # Preserve all Wave 1 orbits, deduplicate by source_id, place Wave 2C GOLD first
    w2c_ids = {"2244790053399892608", "5400670862165771008"}
    wave1_orbits = [o for o in payload["orbits_3d"] if str(o["source_id"]) not in w2c_ids]
    payload["orbits_3d"] = [orb_224, orb_540] + wave1_orbits

    # Update sky_stars (preserve all 568 Wave 1 stars + add the 2 Wave 2C GOLD stars)
    existing_sky = {str(s["id"]) for s in payload["sky_stars"]}
    for rec, orb in [(r224, orb_224), (r540, orb_540)]:
        sid = str(rec["source_id"])
        if sid not in existing_sky:
            payload["sky_stars"].append({
                "id": sid,
                "ra": orb["ra_deg"],
                "dec": orb["dec_deg"],
                "ch": "wave2c_super_chandra",
                "cat": "NEW_DR4_ONLY",
                "g": orb["g_mag"],
                "p": orb["period_d"],
                "m2": orb["m2_msun"],
                "dbic": orb["delta_bic_ir"],
                "rv": orb["rv_verdict"],
                "tier": "GOLD_7GATE_EPOCH_CONFIRMED_SUPER_CHANDRA",
            })

    # Update ledger (preserve all 262 Wave 1 rows + prepend the 2 Wave 2C GOLD rows)
    existing_led = {str(x["source_id"]) for x in payload["ledger"]}
    new_led_rows = []
    for rec, orb in [(r224, orb_224), (r540, orb_540)]:
        sid = str(rec["source_id"])
        if sid not in existing_led:
            new_led_rows.append({
                "source_id": sid,
                "channel": "wave2c_super_chandra",
                "badge": "NEW_DR4_ONLY",
                "final_tier": "GOLD_7GATE_EPOCH_CONFIRMED_SUPER_CHANDRA",
                "ra": orb["ra_deg"],
                "dec": orb["dec_deg"],
                "g_mag": orb["g_mag"],
                "m1": orb["m1_msun"],
                "period_d": orb["period_d"],
                "ecc": orb["ecc"],
                "inc_deg": orb["inc_deg"],
                "m2": orb["m2_msun"],
                "m2_p05": orb["m2_p05_stat"],
                "rhat": orb["rhat_max"],
                "rv_verdict": orb["rv_verdict"],
                "phot_verdict": "PHOT_CLEAN",
                "sed_status": "DARK_UV_IR_CONFIRMED",
                "delta_bic_ir": orb["delta_bic_ir"],
                "controls_pass": True,
                "kill_reasons": "",
            })
    payload["ledger"] = new_led_rows + payload["ledger"]

    payload["meta"]["n_dark_survivors"] = 7
    payload["meta"]["n_new_dr4_only"] = 4
    payload["meta"]["n_wave2c_gold_super_chandra"] = 2
    payload["meta"]["n_wave2_scanned"] = 740

    PAYLOAD_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Updated {PAYLOAD_PATH}: orbits_3d={len(payload['orbits_3d'])}, "
        f"sky_stars={len(payload['sky_stars'])}, ledger={len(payload['ledger'])}"
    )


if __name__ == "__main__":
    main()
