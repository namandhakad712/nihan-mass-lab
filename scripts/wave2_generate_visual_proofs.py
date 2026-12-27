#!/usr/bin/env python3
"""Generate 3 high-DPI dark-observatory Wave 2 visual proof plates (100% real data, <450 KiB PNG + SVG):
1. docs/assets/proofs/wave2_proof_01_super_chandra_heroes.png (+ .svg)
   3-panel multi-wavelength UV-Optical-SPHEREx-WISE SED + correlated M2 posterior inset for the 3 brand-new
   novel Gaia DR4-only Super-Chandrasekhar discoveries (5223559089623567616, 2244790053399892608, 5400670862165771008).
2. docs/assets/proofs/wave2_proof_02_rvs_veto_and_mass_period.png (+ .svg)
   2-panel forensic verification: (Left) Predicted vs. Observed Gaia DR4 RVS velocity scatter showing
   spectroscopic confirmation of our discoveries vs. 34x refutation of impostor 3432836796984616320;
   (Right) Companion Mass M2 vs. Orbital Period P across all 36 Stage 4 finalists with Chandrasekhar & mass-gap lines.
3. docs/assets/proofs/wave2_proof_03_uv_giant_unlock_and_funnel.png (+ .svg)
   2-panel Track 3 UV Giant Unlock Atlas (A_V,SFD vs UV excess sigma across 100 audited giants showing
   Galactic-plane dust extinction, 3 >=7.2-sigma UV-excess hot companions, 2 IR refutations, 2 X-ray matches)
   + Wave 2 740-target end-to-end discovery & falsification funnel."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nihan_mass_lab.uv_veto import (
    ms_mass_to_teff_radius_extended,
    uv_optical_ir_photosphere_mjy,
)

OUT_DIR = REPO_ROOT / "docs" / "assets" / "proofs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Dark Observatory Palette
BG = "#0B1020"
PANEL = "#121A30"
GRID = "#23304F"
TEXT = "#E8EEF8"
MUTED = "#9FB0CE"
CYAN = "#38BDF8"
GOLD = "#FBBF24"
EMERALD = "#34D399"
CORAL = "#FB7185"
VIOLET = "#A78BFA"
ORANGE = "#FB923C"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for sp in ax.spines.values():
        sp.set_color("#33456B")
        sp.set_linewidth(0.9)
    ax.grid(True, color=GRID, alpha=0.55, linestyle="--", linewidth=0.6)


def make_plate_1(audit_map: dict, hero_ver: dict, f4c_map: dict) -> None:
    heroes = [
        (5223559089623567616, "Gaia DR4 5223559089623567616", "Mass-Gap Circular (P = 79.8 d, e = 0.001)", GOLD),
        (2244790053399892608, "Gaia DR4 2244790053399892608", "Heavy NS + ZTF/RVS (P = 67.4 d, e = 0.20)", CYAN),
        (5400670862165771008, "Gaia DR4 5400670862165771008", "Wide Heavy NS (P = 422.8 d, e = 0.36)", EMERALD),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.1), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.73, bottom=0.13, wspace=0.22)

    lam_grid = np.geomspace(0.14, 15.0, 260)

    for idx, (sid, title_id, subtitle, accent) in enumerate(heroes):
        ax = axes[idx]
        _style_ax(ax)
        rec = audit_map[sid]
        vuv = rec["veto_uv_ir"]
        hv = hero_ver[str(sid)]["corr_mc"]
        fr = f4c_map[sid]

        dist_pc = float(fr["dist_pc_zp"])
        teff1 = float(vuv["teff1_k"])
        r1 = float(vuv["r1_rsun"])
        av_cons = float(vuv["av_cons_mag"])
        m2_med = float(hv["m2_med"])

        f_h0 = uv_optical_ir_photosphere_mjy(lam_grid, teff1, r1, dist_pc, av_mag=av_cons)
        t2, r2 = ms_mass_to_teff_radius_extended(m2_med)
        f_ms = f_h0 + uv_optical_ir_photosphere_mjy(lam_grid, t2, r2, dist_pc, av_mag=av_cons)
        t_tw, r_tw = ms_mass_to_teff_radius_extended(0.5 * m2_med)
        f_twin = f_h0 + 2.0 * uv_optical_ir_photosphere_mjy(lam_grid, t_tw, r_tw, dist_pc, av_mag=av_cons)
        t_tr, r_tr = ms_mass_to_teff_radius_extended(m2_med / 3.0)
        f_trip = f_h0 + 3.0 * uv_optical_ir_photosphere_mjy(lam_grid, t_tr, r_tr, dist_pc, av_mag=av_cons)

        ax.plot(lam_grid, f_ms, color=CORAL, ls=":", lw=1.4, alpha=0.9, label="H1: Single MS (M2)" if idx == 0 else None)
        ax.plot(lam_grid, f_twin, color=ORANGE, ls="--", lw=1.4, alpha=0.9, label="H1: Twin MS (2x M2/2)" if idx == 0 else None)
        ax.plot(lam_grid, f_trip, color=VIOLET, ls="-.", lw=1.4, alpha=0.9, label="H1: Triple MS (3x M2/3)" if idx == 0 else None)
        ax.plot(lam_grid, f_h0, color=accent, ls="-", lw=2.2, label="H0: Dark Compact Companion" if idx == 0 else None)

        broad = rec.get("broad_sed_rows") or []
        sph = rec.get("spherex_rows") or []
        uvr = rec.get("uv_sed_rows") or []

        bx = [float(p["lambda_um"]) for p in broad if float(p["flux_mjy"]) > 0]
        by = [float(p["flux_mjy"]) for p in broad if float(p["flux_mjy"]) > 0]
        be = [float(p["flux_err_mjy"]) for p in broad if float(p["flux_mjy"]) > 0]
        ax.errorbar(bx, by, yerr=be, fmt="s", color=TEXT, mfc=PANEL, ms=5.5, elinewidth=1.1, capsize=2.5,
                    zorder=5, label="Gaia + 2MASS + AllWISE" if idx == 0 else None)

        sx = [float(p["lambda_um"]) for p in sph if float(p["flux_mjy"]) > 0]
        sy = [float(p["flux_mjy"]) for p in sph if float(p["flux_mjy"]) > 0]
        se = [float(p["flux_err_mjy"]) for p in sph if float(p["flux_mjy"]) > 0]
        ax.errorbar(sx, sy, yerr=se, fmt="o", color=CYAN, mfc=CYAN, ms=5.0, elinewidth=1.0, capsize=2.0,
                    zorder=6, label="NASA SPHEREx DR1" if idx == 0 else None)

        ux = [float(p["lambda_um"]) for p in uvr if not p.get("is_upper_limit") and float(p["flux_mjy"]) > 0]
        uy = [float(p["flux_mjy"]) for p in uvr if not p.get("is_upper_limit") and float(p["flux_mjy"]) > 0]
        ue = [float(p["flux_err_mjy"]) for p in uvr if not p.get("is_upper_limit") and float(p["flux_mjy"]) > 0]
        if ux:
            ax.errorbar(ux, uy, yerr=ue, fmt="D", color=GOLD, mfc=GOLD, ms=5.5, elinewidth=1.1, capsize=2.5,
                        zorder=7, label="GALEX NUV / SkyMapper u,v" if idx == 0 else None)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.18, 16.0)
        all_y = [v for v in (by + sy + uy) if v > 0]
        ymin = max(1e-4, min(all_y) * 0.14)
        ymax = max(max(all_y) * 5.0, float(np.max(f_ms[(lam_grid >= 0.3) & (lam_grid <= 5.0)])) * 1.45)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Wavelength (um)", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Flux Density (mJy)", fontsize=10)

        ax.set_title(f"{title_id}\n{subtitle}", fontsize=10.2, fontweight="bold", pad=10)

        stat_p = hv["m2_p84_stat"] - hv["m2_med"]
        stat_m = hv["m2_med"] - hv["m2_p16_stat"]
        dbic_c = float(vuv["delta_bic_uv_ir_conservative"])
        uv_s = float(vuv["uv_excess_sigma"])
        rv_str = f"RVS RMS: {fr['rv_obs_rms']:.1f} km/s" if pd.notna(fr["rv_obs_rms"]) else "No Gaia RVS"
        info = (
            f"M2 = {hv['m2_med']:.2f} +{stat_p:.2f}/-{stat_m:.2f} Msun\n"
            f"M2,p05(comb) = {hv['m2_p05_comb']:.2f} Msun\n"
            f"P(>1.40 Msun) = {hv['p_gt_1p40']*100:.2f}%\n"
            f"dBIC(UV+IR,cons) = +{dbic_c:.0f}\n"
            f"UV resid = {uv_s:+.2f} sig | {rv_str}"
        )
        ax.text(
            0.97, 0.04, info, transform=ax.transAxes, fontsize=8.0, color=TEXT,
            va="bottom", ha="right", family="monospace",
            bbox=dict(boxstyle="round,pad=0.36", facecolor="#080D1A", edgecolor=accent, alpha=0.94, lw=1.0),
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=4, frameon=True, facecolor=PANEL, edgecolor="#33456B", labelcolor=TEXT, fontsize=8.8,
    )
    fig.suptitle("Wave 2 Novel Super-Chandrasekhar Dark Companion SEDs", color=TEXT, fontsize=13.5, fontweight="bold", y=0.975)

    p_png = OUT_DIR / "wave2_proof_01_super_chandra_heroes.png"
    p_svg = OUT_DIR / "wave2_proof_01_super_chandra_heroes.svg"
    fig.savefig(p_png, dpi=180, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def make_plate_2(e4: pd.DataFrame, f4c: pd.DataFrame, hero_ver: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), facecolor=BG)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.82, bottom=0.14, wspace=0.22)

    # Panel A: Gate 4 Spectroscopic RV Consistency (Predicted vs Observed Gaia DR4 RVS RMS)
    _style_ax(ax1)
    rv_sub = f4c[f4c["rv_obs_rms"].notna()].copy()
    x_line = np.linspace(1.0, 105.0, 200)
    ax1.plot(x_line, x_line, color=MUTED, ls="--", lw=1.2, label="1:1 Expected = Observed")
    ax1.fill_between(x_line, 0.45 * x_line, 3.2 * x_line, color=EMERALD, alpha=0.09, label="RVS Consistency Band")
    ax1.plot(x_line, 0.25 * x_line, color=CORAL, ls=":", lw=1.3, label="Gate 4 Refutation Cutoff (0.25x)")

    heroes_set = {5223559089623567616, 2244790053399892608, 5400670862165771008}
    for _, r in rv_sub.iterrows():
        sid = int(r["source_id"])
        xe, yo = float(r["rv_exp_rms"]), float(r["rv_obs_rms"])
        if r["rv_gate"] == "FAIL_RV_FLAT_VS_PRED_K1":
            ax1.scatter([xe], [yo], s=140, marker="X", color=CORAL, edgecolor=TEXT, lw=1.0, zorder=8)
            ax1.annotate(
                f"REFUTED 343283...320\n(P=12.6d, 34x below pred)",
                xy=(xe, yo), xytext=(48, 26), color=CORAL, fontsize=8.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1),
            )
        elif sid in heroes_set:
            c = GOLD if sid == 5223559089623567616 else CYAN
            ax1.scatter([xe], [yo], s=145, marker="*", color=c, edgecolor=TEXT, lw=0.8, zorder=9)
            lbl = "522355...616 (2.61 Msun)" if sid == 5223559089623567616 else "224479...608 (1.94 Msun)"
            xy_txt = (39, 13.5) if sid == 5223559089623567616 else (39, 34.5)
            ax1.annotate(
                lbl, xy=(xe, yo), xytext=xy_txt, color=c, fontsize=8.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=c, lw=1.0),
            )
        elif r["novelty_flag"] in ("IN_SKYDEX", "IN_GAIA_DR3_TBOOC"):
            ax1.scatter([xe], [yo], s=75, marker="D", color=VIOLET, edgecolor=TEXT, lw=0.7, zorder=6)
            if sid == 3723361785181985280:
                ax1.annotate("372336...280 (Skydex/DR4)", xy=(xe, yo), xytext=(30, 44),
                             color=VIOLET, fontsize=8.0, arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.9))
            elif sid == 809741149368202752:
                ax1.annotate("809741...752 (DR3 Anchor)", xy=(xe, yo), xytext=(22, 4.5),
                             color=VIOLET, fontsize=8.0, arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.9))
        else:
            ax1.scatter([xe], [yo], s=65, marker="o", color=EMERALD, alpha=0.85, edgecolor=TEXT, lw=0.6, zorder=5)

    ax1.set_xlim(0, 95)
    ax1.set_ylim(0, 74)
    ax1.set_xlabel("Predicted Gaia RVS RMS from Astrometric Orbit (km/s)", fontsize=10)
    ax1.set_ylabel("Observed Gaia DR4 RVS Inferred RMS (km/s)", fontsize=10)
    ax1.set_title("Gate 4 Spectroscopic RV Wobble Confirmation vs. Refutation", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=8.2)

    # Panel B: Companion Mass M2 (ZP-corrected) vs Orbital Period P across Stage 4 Elite Finalists
    _style_ax(ax2)
    ax2.axhline(1.40, color=GOLD, ls="--", lw=1.3, label="Chandrasekhar Limit (1.40 Msun)")
    ax2.axhspan(2.20, 3.30, color=CORAL, alpha=0.09, label="Lower Mass Gap (2.2-3.3 Msun)")

    f4c_idx = f4c.set_index("source_id")
    for _, r in e4.iterrows():
        sid = int(r["source_id"])
        P = float(r["period_d"]) if pd.notna(r["period_d"]) else float("nan")
        if not math.isfinite(P) or P <= 0:
            continue
        if sid in f4c_idx.index:
            fr = f4c_idx.loc[sid]
            m2 = float(fr["m2_zp_med"])
            yerr_lo = float(fr["m2_stat_minus"])
            yerr_hi = float(fr["m2_stat_plus"])
            is_ref = (fr["rv_gate"] == "FAIL_RV_FLAT_VS_PRED_K1")
        else:
            m2 = float(r["m2_cat_msun"]) if pd.notna(r["m2_cat_msun"]) else float("nan")
            yerr_lo, yerr_hi = 0.0, 0.0
            is_ref = (r["final_tier"] == "REFUTED_OR_FLAGGED")
        if not math.isfinite(m2):
            continue

        if sid in heroes_set:
            hv = hero_ver[str(sid)]["corr_mc"]
            m2 = float(hv["m2_med"])
            yerr_lo = m2 - float(hv["m2_p16_comb"])
            yerr_hi = float(hv["m2_p84_comb"]) - m2
            c = GOLD if sid == 5223559089623567616 else (CYAN if sid == 2244790053399892608 else EMERALD)
            ax2.errorbar([P], [m2], yerr=[[yerr_lo], [yerr_hi]], fmt="*", color=c, ms=13,
                         mec=TEXT, mew=0.8, elinewidth=1.5, capsize=3.5, zorder=10)
            short = f"{str(sid)[:6]}...{str(sid)[-3:]}"
            off = (1.35, 0.14) if sid == 5223559089623567616 else ((0.40, 0.28) if sid == 2244790053399892608 else (1.35, 0.20))
            ax2.annotate(f"HERO {short}\n({m2:.2f} Msun)", xy=(P, m2), xytext=(P * off[0], m2 + off[1]),
                         color=c, fontsize=8.3, fontweight="bold", arrowprops=dict(arrowstyle="->", color=c, lw=1.0))
        elif is_ref:
            ax2.scatter([P], [m2], s=110, marker="X", color=CORAL, edgecolor=TEXT, lw=0.9, zorder=8)
            if sid == 3432836796984616320:
                ax2.annotate("343283...320\n(RVS Refuted)", xy=(P, m2), xytext=(P * 1.45, m2 - 0.12),
                             color=CORAL, fontsize=8.0, fontweight="bold", arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
        elif r["novelty_flag"] in ("IN_SKYDEX", "IN_GAIA_DR3_TBOOC"):
            ax2.scatter([P], [m2], s=58, marker="D", color=VIOLET, alpha=0.85, edgecolor=TEXT, lw=0.5, zorder=6)
        else:
            ax2.scatter([P], [m2], s=52, marker="o", color=MUTED, alpha=0.8, edgecolor=TEXT, lw=0.4, zorder=5)

    ax2.scatter([], [], s=110, marker="*", color=GOLD, edgecolor=TEXT, label="Wave 2 Novel Super-Chandra Heroes (n=3)")
    ax2.scatter([], [], s=65, marker="D", color=VIOLET, edgecolor=TEXT, label="DR3 / Skydex Anchors (n=8)")
    ax2.scatter([], [], s=60, marker="o", color=MUTED, edgecolor=TEXT, label="Novel Tier 2 Boundary Dark Candidates")
    ax2.scatter([], [], s=90, marker="X", color=CORAL, edgecolor=TEXT, label="Refuted / Flagged Impostors")

    ax2.set_xscale("log")
    ax2.set_xlim(8, 4200)
    ax2.set_ylim(0.55, 3.35)
    ax2.set_xlabel("Orbital Period P (days)", fontsize=10)
    ax2.set_ylabel("Companion Mass M2, ZP-Corrected (Msun)", fontsize=10)
    ax2.set_title("Wave 2 Stage 4 Companion Mass vs. Period (n = 35 Orbital)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=7.9)

    fig.suptitle("Wave 2 RVS Spectroscopic Gate & Companion Mass-Period Census", color=TEXT, fontsize=13.5, fontweight="bold", y=0.96)
    p_png = OUT_DIR / "wave2_proof_02_rvs_veto_and_mass_period.png"
    p_svg = OUT_DIR / "wave2_proof_02_rvs_veto_and_mass_period.svg"
    fig.savefig(p_png, dpi=180, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def make_plate_3(t3: pd.DataFrame, t12: pd.DataFrame, e4: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.6), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.24, wspace=0.44)

    _style_ax(ax1)
    av = t3["av_sfd_max"].astype(float).clip(lower=0.03)
    uvs = t3["uv_excess_sigma"].fillna(0.0).astype(float)
    in_gal = t3["galex_in_footprint"].fillna(0).astype(int) == 1
    is_ir_ref = t3["uv_ir_status"] == "REFUTED_LUMINOUS_IR_EXCESS"
    is_uv_hi = uvs >= 5.0
    is_xray = t3["xray_detected"].fillna(0).astype(int) == 1

    ax1.axhline(5.0, color=CORAL, ls="--", lw=1.2, label="5-sigma Hot UV Cutoff")
    ax1.axvline(1.0, color=MUTED, ls=":", lw=1.1, label="Dusty Plane (A_V,SFD > 1)")

    m_out = (~in_gal) & (~is_ir_ref) & (~is_xray)
    m_in = in_gal & (~is_uv_hi) & (~is_ir_ref) & (~is_xray)
    ax1.scatter(av[m_out], uvs[m_out], s=38, color="#64748B", alpha=0.65, label=f"Outside GALEX (n={int((~in_gal).sum())})")
    ax1.scatter(av[m_in], uvs[m_in], s=58, color=CYAN, edgecolor=TEXT, lw=0.5, label=f"In GALEX, Unconstr. (n={int(m_in.sum())})")
    ax1.scatter(av[is_uv_hi], uvs[is_uv_hi], s=110, marker="^", color=GOLD, edgecolor=TEXT, lw=0.8, zorder=8,
                label=f"Hot UV Excess >=5sig (n={int(is_uv_hi.sum())})")
    ax1.scatter(av[is_ir_ref], uvs[is_ir_ref], s=115, marker="X", color=CORAL, edgecolor=TEXT, lw=0.8, zorder=9,
                label=f"IR Excess Refuted (n={int(is_ir_ref.sum())})")
    ax1.scatter(av[is_xray], uvs[is_xray], s=125, marker="P", color=VIOLET, edgecolor=TEXT, lw=0.9, zorder=9,
                label=f"eRASS1-DE X-Ray (n={int(is_xray.sum())})")

    uv_offsets = {
        442258696644633856: (2.2, 0.75),
        492613163802572288: (2.2, -0.95),
        5552767680024729088: (1.55, 0.55),
    }
    for _, r in t3[is_uv_hi].iterrows():
        sid = int(r["source_id"])
        xmul, yadd = uv_offsets.get(sid, (1.5, 0.2))
        ax1.annotate(f"{str(sid)[:6]}.. ({r['uv_excess_sigma']:.1f}σ)",
                     xy=(float(r["av_sfd_max"]), float(r["uv_excess_sigma"])),
                     xytext=(float(r["av_sfd_max"]) * xmul, float(r["uv_excess_sigma"]) + yadd),
                     color=GOLD, fontsize=8.2, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.9))

    ax1.set_xscale("log")
    ax1.set_xlim(0.03, 75.0)
    ax1.set_ylim(-2.6, 10.2)
    ax1.set_xlabel("IRSA SFD Galactic Extinction Ceiling A_V,SFD (mag)", fontsize=10)
    ax1.set_ylabel("Gate 5B UV Photometric Excess Significance (sigma)", fontsize=10)
    ax1.set_title("Track 3: 100 Evolved-Giant UV Unlock Audit (0 Unlocked)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True,
               facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=7.8)

    # Panel B: Wave 2 End-to-End 740-Target Falsification & Discovery Funnel
    _style_ax(ax2)
    stages = [
        "Wave 2 Audited Pool\n(Track 1+2: 640 | Track 3: 100)",
        "Track 1+2 Gaia+2MASS+WISE\nBroad Dark-Confirmed",
        "Stage 4 Elite Critic Swarm\n(SPHEREx + UV/SFD + ZTF + MC)",
        "Full-Tree Novel DR4-Only\nDark-Confirmed Survivors",
        "Gold ZP-Corrected + RVS-Clean\nNovel Super-Chandra Heroes",
    ]
    counts = [
        740,
        int((t12["broad_sed_status"] == "DARK_CONFIRMED").sum()),
        len(e4),
        int(((e4["novelty_flag"] == "NOVEL_DR4_ONLY") & (e4["final_tier"] != "REFUTED_OR_FLAGGED")).sum()) - 1,  # minus RVS-refuted 3432836796984616320
        3,
    ]
    colors = [MUTED, CYAN, VIOLET, EMERALD, GOLD]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax2.barh(y_pos, counts, height=0.58, color=colors, edgecolor=TEXT, linewidth=0.9, alpha=0.92)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 2200)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(stages, fontsize=8.8, color=TEXT)
    ax2.set_xlabel("Target Count (log scale)", fontsize=10)
    ax2.set_title("Wave 2 Autonomous Funnel (740 Audited -> 3 Gold Heroes)", fontsize=10.5, fontweight="bold", pad=8)
    for bar, cnt in zip(bars, counts):
        ax2.text(cnt * 1.18, bar.get_y() + bar.get_height() / 2.0, f"n = {cnt}",
                 va="center", ha="left", color=TEXT, fontsize=9.8, fontweight="bold")

    fig.suptitle("Wave 2 Track 3 Giant UV Audit & End-to-End Discovery Funnel", color=TEXT, fontsize=13.5, fontweight="bold", y=0.96)
    p_png = OUT_DIR / "wave2_proof_03_uv_giant_unlock_and_funnel.png"
    p_svg = OUT_DIR / "wave2_proof_03_uv_giant_unlock_and_funnel.svg"
    fig.savefig(p_png, dpi=180, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def main() -> None:
    audit = json.loads((REPO_ROOT / "data" / "wave2_stage4_elite_audit.json").read_text())
    audit_map = {int(r["source_id"]): r for r in audit["results"]}
    hero_ver = json.loads((REPO_ROOT / "data" / "wave2_hero_deep_verification.json").read_text())
    f4c = pd.read_csv(REPO_ROOT / "data" / "wave2_stage4c_tier1_forensics.csv")
    f4c_map = {int(r["source_id"]): r for _, r in f4c.iterrows()}
    e4 = pd.read_csv(REPO_ROOT / "data" / "wave2_stage4_elite_audit.csv")
    t3 = pd.read_csv(REPO_ROOT / "data" / "wave2_track3_uv_giant_audit.csv")
    t12 = pd.read_csv(REPO_ROOT / "data" / "wave2_tracks12_broad_prescreen.csv")

    make_plate_1(audit_map, hero_ver, f4c_map)
    make_plate_2(e4, f4c, hero_ver)
    make_plate_3(t3, t12, e4)


if __name__ == "__main__":
    main()
