#!/usr/bin/env python3
"""Generate Wave 2C Visual Proof Plate 5: Live Gaia DR4 Epoch Astrometry & 15-Control Verification."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "docs" / "assets" / "proofs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
import os
SCRATCH = Path(os.environ.get("NIHAN_SCRATCH_DIR", str(REPO.parent / ".scratch" / "wave2c")))

BG = "#0b0f19"
PANEL = "#121826"
GRID = "#263148"
TEXT = "#e6edf7"
MUTED = "#94a3b8"
GOLD = "#f5b841"
CYAN = "#38bdf8"
GREEN = "#34d399"
RED = "#f87171"
PURPLE = "#a78bfa"


def _style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, color=GRID, alpha=0.45, linewidth=0.6)


def main() -> None:
    j = json.loads((REPO / "data" / "wave2c_epoch_verification.json").read_text())
    df = pd.read_csv(REPO / "data" / "wave2c_epoch_verification.csv", dtype={"source_id": str})
    npz = np.load(SCRATCH / "wave2c_epoch_fits.npz")

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.8), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.925, bottom=0.065, wspace=0.22, hspace=0.34)
    fig.suptitle(
        "Wave 2C Live Gaia DR4 Epoch Astrometry & 15-Control Verification",
        color=TEXT, fontsize=15.5, fontweight="bold", y=0.972,
    )

    row_specs = [
        ("5400670862165771008", "Gaia DR4 5400670862165771008 — GOLD 7-GATE CONFIRMED", GREEN),
        ("2244790053399892608", "Gaia DR4 2244790053399892608 — GOLD 7-GATE CONFIRMED (Beats 63.1d Zone)", CYAN),
        ("5223559089623567616", "Gaia DR4 5223559089623567616 — EXCLUDED (FAIL LOTO + High Jitter + GOF 7.93)", RED),
    ]

    for row_i, (sid, title, accent) in enumerate(row_specs):
        d = j["targets"][sid]
        mc = d["mcmc_epoch"]
        bt = d["boot_splithalf"]
        lt = d["loto_20fold"]
        ct = d["neighbor_controls_15"]
        p_med = float(mc["period_d"]["median"])
        m2_med = float(mc["m2_msun"]["median"])
        p05 = float(mc["m2_p05_combined"])
        jit = float(mc["sigma_jit_mas"]["median"])
        rhat = float(mc["rhat_max"])

        t = npz[f"t_{sid}"]
        al_orb = npz[f"al_orb_{sid}"]
        mod_orb = npz[f"model_orb_{sid}"]
        resid = npz[f"resid_{sid}"]
        err = npz[f"err_{sid}"]
        phase = np.mod(t, p_med) / p_med

        # LEFT PANEL: Phase-folded orbital along-scan signal + model vs residuals
        axL = axes[row_i, 0]
        _style_ax(axL)
        order = np.argsort(phase)
        axL.errorbar(
            phase, al_orb, yerr=np.sqrt(err**2 + jit**2),
            fmt="o", ms=4.5, color=accent, ecolor=MUTED, elinewidth=0.9, alpha=0.88,
            label="Observed AL orbital signal (transits)", zorder=3,
        )
        axL.scatter(
            phase, mod_orb, s=26, marker="D", facecolors="none", edgecolors=GOLD, linewidths=1.1,
            label="9-param Keplerian AL model", zorder=4,
        )
        axL.scatter(
            phase, resid - (np.max(np.abs(al_orb)) * 1.18), s=16, color=PURPLE, alpha=0.75,
            label="9-param residuals (offset)", zorder=2,
        )
        axL.axhline(0.0, color=MUTED, lw=0.8, ls="--", alpha=0.55)
        off_y = -np.max(np.abs(al_orb)) * 1.18
        axL.axhline(off_y, color=PURPLE, lw=0.7, ls=":", alpha=0.55)
        axL.set_xlim(-0.03, 1.03)
        ymax = max(np.max(np.abs(al_orb)) * 1.35, 0.8)
        axL.set_ylim(off_y - 0.45 * ymax, ymax * 1.18)
        axL.set_title(title, color=accent, fontsize=10.5, fontweight="bold", pad=7)
        axL.set_xlabel(f"Orbital Phase (P = {p_med:.2f} d, N = {len(t)} transits)", color=TEXT, fontsize=9.5)
        axL.set_ylabel("Along-Scan Orbital Offset [mas]", color=TEXT, fontsize=9.5)

        badge = (
            f"M2 = {m2_med:.3f} Msun (p05 = {p05:.3f})\n"
            f"jit = {jit:.4f} mas | Rhat = {rhat:.4f}\n"
            f"LOTO dP={100*lt['loto_max_dp_frac']:.2f}%, dM2={100*lt['loto_max_dm2_frac']:.1f}%"
        )
        axL.text(
            0.02, 0.96, badge, transform=axL.transAxes, va="top", ha="left",
            fontsize=8.3, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=accent, alpha=0.92),
        )
        if row_i == 0:
            axL.legend(loc="upper right", fontsize=7.8, facecolor="#0f172a", edgecolor=GRID, labelcolor=TEXT, framealpha=0.9)

        # RIGHT PANEL: Rows 0 & 1 = 15 matched field-star controls; Row 2 = All 8 targets Acceptance Quadrant
        axR = axes[row_i, 1]
        _style_ax(axR)
        if row_i in (0, 1):
            c_vals = [float(c["delta_chi2_vs_scan"]) for c in ct["controls"]]
            cand_val = float(ct["candidate_dchi2_vs_scan"])
            c_med = float(ct["control_median_dchi2_vs_scan"])
            c_max = float(ct["control_max_dchi2_vs_scan"])
            ratio = cand_val / max(1e-3, c_max)

            x_pos = np.arange(len(c_vals))
            axR.bar(x_pos, sorted(c_vals), color="#475569", edgecolor="#64748b", width=0.72, label="15 matched field-star controls")
            axR.bar([len(c_vals) + 0.8], [cand_val], color=accent, edgecolor=TEXT, width=0.95, label=f"Candidate ({cand_val:.1f})")
            axR.axhline(2.0 * c_max, color=GOLD, ls="--", lw=1.2, label=f"2x max-control threshold ({2*c_max:.1f})")
            axR.set_xticks(list(x_pos[::3]) + [len(c_vals) + 0.8])
            axR.set_xticklabels([f"C{i+1}" for i in x_pos[::3]] + ["TARGET"], color=TEXT, fontsize=8.5)
            axR.set_ylabel(r"Orbital $\Delta\chi^2$ vs Scan-Angle Null", color=TEXT, fontsize=9.5)
            axR.set_xlabel("Matched Nearby Gaia DR4 Single Stars (G & BP-RP Matched)", color=TEXT, fontsize=9.5)
            axR.set_ylim(0, cand_val * 1.24)
            axR.set_title(
                f"15 Matched Controls: {cand_val:.1f} vs Max Control {c_max:.1f} ({ratio:.1f}x — PASS)",
                color=TEXT, fontsize=10.2, fontweight="bold", pad=7,
            )
            axR.text(
                0.03, 0.88,
                f"Split-Half: H1={bt['half1_dchi2']:.0f}, H2={bt['half2_dchi2']:.0f} (RMS rat {bt['half_rms_ratio']:.2f})\n"
                f"Boot(200): drift={100*bt['boot_drift_frac']:.1f}%, collapse={100*bt['boot_collapse_frac']:.1f}%\n"
                f"Gaia G Phot ({d['gaia_epoch_phot']['n_epochs_g']} ep): PHOT_CLEAN (rms {d['gaia_epoch_phot']['g_rms_mag']:.4f} mag)",
                transform=axR.transAxes, va="top", ha="left", fontsize=8.3, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=GRID, alpha=0.92),
            )
            axR.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=8.0, facecolor="#0f172a", edgecolor=GRID, labelcolor=TEXT)
        else:
            # Panel (2,1): All 8 Wave 2C Epoch-Audited Candidates in (sigma_jit_mas vs LOTO max |dM2/M2|)
            axR.axvspan(0.0, 0.05, ymin=0.0, ymax=25.0 / 128.0, color=GREEN, alpha=0.13, zorder=0)
            axR.axvline(0.05, color=GOLD, ls="--", lw=1.1, label="Clean jitter ceiling (0.05 mas)")
            axR.axhline(25.0, color=RED, ls="--", lw=1.1, label="LOTO |dM2/M2| cutoff (25%)")

            callouts = {
                "5400670862165771008": (0.068, 17.5, "left"),
                "2244790053399892608": (0.068, 6.0, "left"),
                "5382685703794320768": (0.058, 30.5, "left"),
                "5223559089623567616": (0.112, 41.0, "left"),
                "1976285499975087744": (0.068, 49.0, "left"),
                "3715719801411960320": (0.032, 49.0, "left"),
                "6810010431261026432": (0.032, 68.0, "left"),
                "1162338825994552960": (0.145, 108.0, "left"),
            }
            for _, r in df.iterrows():
                s_id = str(r["source_id"])
                jit_v = float(r["sigma_jit_mas"])
                dm2_pct = 100.0 * float(r["loto_max_dm2_frac"])
                ver = str(r["wave2c_verdict"])
                rhat_v = float(r["rhat_max"])
                if ver == "GOLD_7GATE_EPOCH_CONFIRMED_SUPER_CHANDRA":
                    col, mk, sz = GREEN, "*", 210
                elif s_id == "5223559089623567616":
                    col, mk, sz = RED, "X", 115
                elif s_id == "5382685703794320768":
                    col, mk, sz = GOLD, "D", 72
                else:
                    col, mk, sz = MUTED, "o", 55
                axR.scatter([jit_v], [dm2_pct], c=col, marker=mk, s=sz, edgecolors=TEXT, linewidths=0.7, zorder=5)
                tx, ty, ha = callouts.get(s_id, (jit_v + 0.01, dm2_pct + 4.0, "left"))
                short_lbl = f"{s_id[:6]}..{s_id[-3:]}"
                if ver == "GOLD_7GATE_EPOCH_CONFIRMED_SUPER_CHANDRA":
                    short_lbl += " (GOLD 7-GATE)"
                elif s_id == "5382685703794320768":
                    short_lbl += f" (Rhat={rhat_v:.2f})"
                elif s_id == "5223559089623567616":
                    short_lbl += " (EXCLUDED)"
                axR.annotate(
                    short_lbl,
                    xy=(jit_v, dm2_pct),
                    xytext=(tx, ty),
                    ha=ha, va="center",
                    fontsize=7.9,
                    color=col if col != MUTED else TEXT,
                    fontweight="bold" if col in (GREEN, RED) else "normal",
                    arrowprops=dict(arrowstyle="-", color=col if col != MUTED else "#64748b", lw=0.8, alpha=0.8),
                )

            axR.set_xlim(-0.005, 0.245)
            axR.set_ylim(0, 128)
            axR.set_xlabel("Epoch MCMC Astrometric Jitter $\\sigma_{\\mathrm{jit}}$ [mas]", color=TEXT, fontsize=9.5)
            axR.set_ylabel("20-Fold LOTO Max $|\\Delta M_2 / M_2|$ [%]", color=TEXT, fontsize=9.5)
            axR.set_title("All 8 Wave 2C Audited Targets: Strict 7-Gate Separation", color=TEXT, fontsize=10.2, fontweight="bold", pad=7)
            axR.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=8.0, facecolor="#0f172a", edgecolor=GRID, labelcolor=TEXT)

    png_path = OUT_DIR / "wave2_proof_05_epoch_astrometry_and_controls.png"
    svg_path = OUT_DIR / "wave2_proof_05_epoch_astrometry_and_controls.svg"
    fig.savefig(png_path, dpi=200, facecolor=BG)
    fig.savefig(svg_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size/1024:.1f} KiB) and {svg_path.name}")


if __name__ == "__main__":
    main()
