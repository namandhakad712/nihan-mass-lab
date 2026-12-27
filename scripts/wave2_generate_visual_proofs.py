#!/usr/bin/env python3
"""Generate 4 high-DPI dark-observatory Wave 2B visual proof plates (100% real data, PNG + SVG):
1. docs/assets/proofs/wave2_proof_01_super_chandra_heroes.png (+ .svg)
   3-panel multi-wavelength UV-Optical-SPHEREx-WISE SED for the 3 novel Gaia DR4-only
   Super-Chandrasekhar candidates with honest Wave 2B epoch-pending, RVS, and GOF diagnostics.
2. docs/assets/proofs/wave2_proof_02_rvs_veto_and_mass_period.png (+ .svg)
   2-panel forensic verification: (Left) Wave 2B Gate 4 Gaia DR4 RVS audit separating bright
   RVS kill (3432836796984616320), bright joint astro+RV confirmation (3798169910636154368),
   low-SNR CCF outlier corruption (5223559089623567616), and faint G_RVS>14.1 photon noise;
   (Right) Companion Mass M2 vs. Orbital Period P with Chandrasekhar, mass-gap, and 63.1d precession bands.
3. docs/assets/proofs/wave2_proof_03_uv_giant_unlock_and_funnel.png (+ .svg)
   2-panel Track 3 UV Giant Audit (0 unlocked, 3 UV_EXCESS_FLAGGED >=7.2sig, 2 IR refuted, 2 eRASS1 X-ray)
   + honest Wave 2B 740-target falsification funnel.
4. docs/assets/proofs/wave2_proof_04_hero_cutouts_and_tess.png (+ .svg)
   2x3 panel real archival 36"x36" optical sky cutouts (15" Gaia blend cone) + MAST TESS
   light curves for all 3 Super-Chandrasekhar candidates."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_W2B = REPO_ROOT.parent / ".scratch" / "wave2b"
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
SLATE = "#94A3B8"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9.2)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for sp in ax.spines.values():
        sp.set_color("#33456B")
        sp.set_linewidth(0.9)
    ax.grid(True, color=GRID, alpha=0.55, linestyle="--", linewidth=0.6)


def make_plate_1(audit_map: dict, hero_ver: dict, f4c_map: dict, w2b_map: dict) -> None:
    heroes = [
        (5223559089623567616, "Gaia DR4 5223559089623567616", "HIGH-RISK UNVERIFIED (P=79.8d, GOF=7.92)", ORANGE),
        (2244790053399892608, "Gaia DR4 2244790053399892608", "UNVERIFIED EPOCH (Precession-Zone P=67.4d)", CYAN),
        (5400670862165771008, "Gaia DR4 5400670862165771008", "UNVERIFIED EPOCH (Cleanest P=422.8d)", EMERALD),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.2), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.73, bottom=0.13, wspace=0.22)

    lam_grid = np.geomspace(0.14, 15.0, 260)

    for idx, (sid, title_id, subtitle, accent) in enumerate(heroes):
        ax = axes[idx]
        _style_ax(ax)
        rec = audit_map[sid]
        vuv = rec["veto_uv_ir"]
        hv = hero_ver[str(sid)]["corr_mc"]
        fr = f4c_map[sid]
        wb = w2b_map[sid]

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
        ax.errorbar(sx, sy, yerr=se, fmt="o", color=CYAN, mfc=CYAN, ms=4.8, elinewidth=1.0, capsize=2.0,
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
        ymin = max(1e-4, min(all_y) * 0.10)
        ymax = max(max(all_y) * 5.2, float(np.max(f_ms[(lam_grid >= 0.3) & (lam_grid <= 5.0)])) * 1.45)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Wavelength (um)", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Flux Density (mJy)", fontsize=10)

        ax.set_title(f"{title_id}\n{subtitle}", fontsize=9.8, fontweight="bold", pad=10, color=accent if idx == 0 else TEXT)

        stat_p = hv["m2_p84_stat"] - hv["m2_med"]
        stat_m = hv["m2_med"] - hv["m2_p16_stat"]
        dbic_c = float(vuv["delta_bic_uv_ir_conservative"])
        uv_s = float(vuv["uv_excess_sigma"])
        gof_val = float(wb["astrometric_gof_al"])
        scan35 = float(wb["astro_scanangle_sig35"])
        if sid == 5223559089623567616:
            rv_line = "RVS: CCF outliers (14/34 clip)"
            extra = "UV=+3.96sig | Epoch: Pending"
        elif sid == 2244790053399892608:
            rv_line = "RVS: Faint noise (p=NaN)"
            extra = "UV=+0.15sig | TESS 2.8d spot"
        else:
            rv_line = "RVS: None (G_RVS=15.5)"
            extra = "5.05\"N +3.26m nbr | TESS flat"

        info = (
            f"M2 = {hv['m2_med']:.2f} +{stat_p:.2f}/-{stat_m:.2f} Msun\n"
            f"p05(comb) = {hv['m2_p05_comb']:.2f} | P>1.4 = {hv['p_gt_1p40']*100:.1f}%\n"
            f"GOF = {gof_val:+.2f} | scan35 = {scan35:.1f} | IPD=0\n"
            f"dBIC(UV+IR) = +{dbic_c:.0f} | {rv_line}\n"
            f"{extra}"
        )
        ax.text(
            0.97, 0.04, info, transform=ax.transAxes, fontsize=7.6, color=TEXT,
            va="bottom", ha="right", family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#080D1A", edgecolor=accent, alpha=0.94, lw=1.0),
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=4, frameon=True, facecolor=PANEL, edgecolor="#33456B", labelcolor=TEXT, fontsize=8.7,
    )
    fig.suptitle("Wave 2B Super-Chandrasekhar Candidates: SEDs & Epoch Status", color=TEXT, fontsize=13.2, fontweight="bold", y=0.975)

    p_png = OUT_DIR / "wave2_proof_01_super_chandra_heroes.png"
    p_svg = OUT_DIR / "wave2_proof_01_super_chandra_heroes.svg"
    fig.savefig(p_png, dpi=175, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def make_plate_2(e4: pd.DataFrame, f4c: pd.DataFrame, hero_ver: dict, w2b: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.7), facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.84, bottom=0.24, wspace=0.22)

    # Panel A: Wave 2B Gate 4 Gaia DR4 RVS Audit (Bright vs. Outlier-Corrupted vs. Faint Photon Noise)
    _style_ax(ax1)
    x_line = np.linspace(1.0, 100.0, 200)
    ax1.plot(x_line, x_line, color=MUTED, ls="--", lw=1.2, label="1:1 Expected = Observed")
    ax1.plot(x_line, 0.25 * x_line, color=CORAL, ls=":", lw=1.3, label="Gate 4 Flat-RV Kill Cutoff (0.25x)")

    w2b_map = {int(r["source_id"]): r for _, r in w2b.iterrows()}
    f4c_map = {int(r["source_id"]): r for _, r in f4c.iterrows()}

    # 1. Faint-star photon-noise unconstrained (G_RVS > 14.1, rv_chisq_pvalue = NaN)
    faint_x, faint_y = [], []
    for sid, r in f4c_map.items():
        wb = w2b_map.get(sid)
        if wb is None or pd.isna(r["rv_obs_rms"]):
            continue
        gate = str(wb["rv_gate_wave2b"])
        xe = float(r["rv_exp_rms"])
        yo = float(r["rv_obs_rms"])
        if gate == "RV_PHOTON_NOISE_UNCONSTRAINED":
            faint_x.append(xe)
            faint_y.append(yo)
            if sid == 2244790053399892608:
                ax1.annotate("Hero 2 224479..608\n(G_RVS=14.4, p=NaN)",
                             xy=(xe, yo), xytext=(39, 25), color=CYAN, fontsize=8.0, fontweight="bold",
                             arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0))
            elif sid == 3723361785181985280:
                ax1.annotate("372336..280\n(G_RVS=14.5, p=NaN)",
                             xy=(xe, yo), xytext=(28, 13), color=VIOLET, fontsize=7.8,
                             arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.9))
    ax1.scatter(faint_x, faint_y, s=68, marker="o", facecolors="none", edgecolors=SLATE, lw=1.6, zorder=5,
                label=f"Faint G_RVS>14.1 Photon Noise (p=NaN, n={len(faint_x)})")
    ax1.scatter([float(f4c_map[2244790053399892608]["rv_exp_rms"])],
                [float(f4c_map[2244790053399892608]["rv_obs_rms"])],
                s=95, marker="o", facecolors="none", edgecolors=CYAN, lw=2.0, zorder=6)
    ax1.scatter([float(f4c_map[3723361785181985280]["rv_exp_rms"])],
                [float(f4c_map[3723361785181985280]["rv_obs_rms"])],
                s=85, marker="D", facecolors="none", edgecolors=VIOLET, lw=1.8, zorder=6)

    # 2. Hero 1 low-S/N CCF outlier corrupted (5223559089623567616)
    r_h1 = f4c_map[5223559089623567616]
    wb_h1 = w2b_map[5223559089623567616]
    ax1.scatter([float(r_h1["rv_exp_rms"])], [float(wb_h1["rv_std_dev_robust"])],
                s=135, marker="^", color=ORANGE, edgecolor=TEXT, lw=1.0, zorder=9,
                label="Low-S/N CCF Outliers (Hero 1, 14/34 clip)")
    ax1.annotate("Hero 1 522355..616\n(G_RVS=13.8, CCF=0.066,\nstd_rob=68.1 km/s, 14/34 clip)",
                 xy=(float(r_h1["rv_exp_rms"]), float(wb_h1["rv_std_dev_robust"])),
                 xytext=(31, 66), color=ORANGE, fontsize=8.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0))

    # 3. Bright Joint Astro+RV Confirmed: 3798169910636154368
    wb_sb1 = w2b_map[3798169910636154368]
    sb1_exp = 0.7071 * float(wb_sb1["rvs_tbo_k1_kms"])
    sb1_obs = float(wb_sb1["rv_std_dev_robust"])
    ax1.scatter([sb1_exp], [sb1_obs], s=175, marker="*", color=EMERALD, edgecolor=TEXT, lw=0.9, zorder=10,
                label="Bright Joint Astro+RV Confirmed (n=1)")
    ax1.annotate("379816..368 (Skydex SB1)\n(G_RVS=12.5, p=0, UWE=6.2,\nK1=50.5 km/s; +5.1sig NUV)",
                 xy=(sb1_exp, sb1_obs), xytext=(48, 42), color=EMERALD, fontsize=8.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0))

    # 4. Bulletproof Bright RVS Kill: 3432836796984616320
    r_kill = f4c_map[3432836796984616320]
    wb_kill = w2b_map[3432836796984616320]
    ax1.scatter([float(r_kill["rv_exp_rms"])], [float(wb_kill["rv_std_dev"])],
                s=145, marker="X", color=CORAL, edgecolor=TEXT, lw=1.0, zorder=10,
                label="Bright RVS Kill (343283..320, p=0.722)")
    ax1.annotate("REFUTED 343283..320\n(G_RVS=11.7, S/N=27.4,\np=0.722, UWE=0.90, 3.5 km/s)",
                 xy=(float(r_kill["rv_exp_rms"]), float(wb_kill["rv_std_dev"])),
                 xytext=(46, 5.0), color=CORAL, fontsize=8.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1))

    ax1.set_xlim(0, 95)
    ax1.set_ylim(0, 82)
    ax1.set_xlabel("Predicted RV RMS from Orbit (km/s)", fontsize=10)
    ax1.set_ylabel("Gaia DR4 RVS Scatter (std_rob or photon RMS, km/s)", fontsize=9.7)
    ax1.set_title("Wave 2B Gate 4: Bright RVS vs. Faint Photon-Noise Regimes", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True,
               facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=7.5)

    # Panel B: Companion Mass M2 (ZP-corrected) vs Orbital Period P across Stage 4 Finalists
    _style_ax(ax2)
    ax2.axhline(1.40, color=GOLD, ls="--", lw=1.3, label="Chandrasekhar Limit (1.40 Msun)")
    ax2.axhspan(2.20, 3.30, color=CORAL, alpha=0.08, label="Lower Mass Gap (2.2-3.3 Msun)")
    ax2.axvspan(55.0, 85.0, color=ORANGE, alpha=0.10, label="Gaia 63.1d Precession Zone (55-85d)")

    f4c_idx = f4c.set_index("source_id")
    heroes_set = {5223559089623567616, 2244790053399892608, 5400670862165771008}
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
            c = ORANGE if sid == 5223559089623567616 else (CYAN if sid == 2244790053399892608 else EMERALD)
            ax2.errorbar([P], [m2], yerr=[[yerr_lo], [yerr_hi]], fmt="*", color=c, ms=13,
                         mec=TEXT, mew=0.8, elinewidth=1.5, capsize=3.5, zorder=10)
            if sid == 5223559089623567616:
                lbl = "522355..616 (2.61 Msun)\nHIGH-RISK (GOF=7.92)"
                xy_t = (P * 1.45, m2 + 0.16)
            elif sid == 2244790053399892608:
                lbl = "224479..608 (1.94 Msun)\nUnverified (67.4d zone)"
                xy_t = (P * 0.25, m2 + 0.28)
            else:
                lbl = "540067..008 (1.90 Msun)\nCleanest P=423d (Pending)"
                xy_t = (P * 1.30, m2 + 0.30)
            ax2.annotate(lbl, xy=(P, m2), xytext=xy_t,
                         color=c, fontsize=7.9, fontweight="bold", arrowprops=dict(arrowstyle="->", color=c, lw=1.0))
        elif is_ref:
            ax2.scatter([P], [m2], s=110, marker="X", color=CORAL, edgecolor=TEXT, lw=0.9, zorder=8)
            if sid == 3432836796984616320:
                ax2.annotate("343283..320\n(RVS Refuted)", xy=(P, m2), xytext=(P * 1.40, m2 - 0.15),
                             color=CORAL, fontsize=8.0, fontweight="bold", arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
        elif r["novelty_flag"] in ("IN_SKYDEX", "IN_GAIA_DR3_TBOOC"):
            ax2.scatter([P], [m2], s=58, marker="D", color=VIOLET, alpha=0.85, edgecolor=TEXT, lw=0.5, zorder=6)
        else:
            ax2.scatter([P], [m2], s=52, marker="o", color=MUTED, alpha=0.8, edgecolor=TEXT, lw=0.4, zorder=5)

    ax2.scatter([], [], s=110, marker="*", color=CYAN, edgecolor=TEXT, label="Unverified Epoch Candidates (n=3)")
    ax2.scatter([], [], s=65, marker="D", color=VIOLET, edgecolor=TEXT, label="DR3 / Skydex Anchors (n=8)")
    ax2.scatter([], [], s=60, marker="o", color=MUTED, edgecolor=TEXT, label="Tier 2 Boundary Dark Candidates")
    ax2.scatter([], [], s=90, marker="X", color=CORAL, edgecolor=TEXT, label="Refuted / Flagged Impostors")

    ax2.set_xscale("log")
    ax2.set_xlim(8, 4200)
    ax2.set_ylim(0.55, 3.38)
    ax2.set_xlabel("Orbital Period P (days)", fontsize=10)
    ax2.set_ylabel("Companion Mass M2, ZP-Corrected (Msun)", fontsize=10)
    ax2.set_title("Wave 2B Stage 4 Companion Mass vs. Period (n = 35 Orbital)", fontsize=10.2, fontweight="bold", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=7.4)

    fig.suptitle("Wave 2B Forensic RVS Gate & Companion Mass-Period Census", color=TEXT, fontsize=13.2, fontweight="bold", y=0.96)
    p_png = OUT_DIR / "wave2_proof_02_rvs_veto_and_mass_period.png"
    p_svg = OUT_DIR / "wave2_proof_02_rvs_veto_and_mass_period.svg"
    fig.savefig(p_png, dpi=175, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def make_plate_3(t3: pd.DataFrame, t12: pd.DataFrame, e4: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.6), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.24, wspace=0.45)

    _style_ax(ax1)
    av = t3["av_sfd_max"].astype(float).clip(lower=0.03)
    uvs = t3["uv_excess_sigma"].fillna(0.0).astype(float)
    in_gal = t3["galex_in_footprint"].fillna(0).astype(int) == 1
    is_ir_ref = t3["uv_ir_status"] == "REFUTED_LUMINOUS_IR_EXCESS"
    is_uv_flag = t3["uv_ir_status"] == "UV_EXCESS_FLAGGED"
    is_xray = t3["xray_detected"].fillna(0).astype(int) == 1

    ax1.axhline(5.0, color=CORAL, ls="--", lw=1.2, label="5-sigma UV_EXCESS_FLAGGED Cutoff")
    ax1.axvline(1.0, color=MUTED, ls=":", lw=1.1, label="Dusty Plane (A_V,SFD > 1)")

    m_out = (~in_gal) & (~is_ir_ref) & (~is_xray)
    m_in = in_gal & (~is_uv_flag) & (~is_ir_ref) & (~is_xray)
    ax1.scatter(av[m_out], uvs[m_out], s=38, color="#64748B", alpha=0.65, label=f"Outside GALEX (n={int((~in_gal).sum())})")
    ax1.scatter(av[m_in], uvs[m_in], s=58, color=CYAN, edgecolor=TEXT, lw=0.5, label=f"In GALEX, Unconstr. (n={int(m_in.sum())})")
    ax1.scatter(av[is_uv_flag], uvs[is_uv_flag], s=115, marker="^", color=GOLD, edgecolor=TEXT, lw=0.8, zorder=8,
                label=f"UV_EXCESS_FLAGGED >=5sig (n={int(is_uv_flag.sum())})")
    ax1.scatter(av[is_ir_ref], uvs[is_ir_ref], s=115, marker="X", color=CORAL, edgecolor=TEXT, lw=0.8, zorder=9,
                label=f"REFUTED_LUMINOUS_IR_EXCESS (n={int(is_ir_ref.sum())})")
    ax1.scatter(av[is_xray], uvs[is_xray], s=125, marker="P", color=VIOLET, edgecolor=TEXT, lw=0.9, zorder=9,
                label=f"eRASS1-DE X-Ray Match (n={int(is_xray.sum())})")

    uv_offsets = {
        442258696644633856: (2.2, 0.75),
        492613163802572288: (2.2, -0.95),
        5552767680024729088: (1.55, 0.55),
    }
    for _, r in t3[is_uv_flag].iterrows():
        sid = int(r["source_id"])
        xmul, yadd = uv_offsets.get(sid, (1.5, 0.2))
        ax1.annotate(f"{str(sid)[:6]}.. (+{r['uv_excess_sigma']:.1f}σ)",
                     xy=(float(r["av_sfd_max"]), float(r["uv_excess_sigma"])),
                     xytext=(float(r["av_sfd_max"]) * xmul, float(r["uv_excess_sigma"]) + yadd),
                     color=GOLD, fontsize=8.2, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.9))

    ax1.set_xscale("log")
    ax1.set_xlim(0.03, 75.0)
    ax1.set_ylim(-2.6, 10.2)
    ax1.set_xlabel("IRSA SFD Galactic Extinction Ceiling A_V,SFD (mag)", fontsize=10)
    ax1.set_ylabel("Gate 5B UV Photometric Excess Significance (sigma)", fontsize=10)
    ax1.set_title("Track 3: 100 Evolved-Giant UV Audit (0 Unlocked, 3 Flagged)", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True,
               facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=7.6)

    # Panel B: Wave 2B End-to-End 740-Target Falsification Funnel
    _style_ax(ax2)
    stages = [
        "Wave 2 Audited Pool\n(Track 1+2: 640 | Track 3: 100)",
        "Track 1+2 Gaia+2MASS+WISE\nBroad Dark-Confirmed",
        "Stage 4 Elite Critic Swarm\n(SPHEREx + UV/SFD + ZTF + MC)",
        "Full-Tree Novel DR4-Only\nDark Survivors (1 RVS Kill)",
        "Unverified Epoch Candidates\n(Pending DataLink; 1 High-Risk)",
    ]
    counts = [
        740,
        int((t12["broad_sed_status"] == "DARK_CONFIRMED").sum()),
        len(e4),
        int(((e4["novelty_flag"] == "NOVEL_DR4_ONLY") & (e4["final_tier"] != "REFUTED_OR_FLAGGED")).sum()) - 1,
        3,
    ]
    colors = [MUTED, CYAN, VIOLET, EMERALD, ORANGE]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax2.barh(y_pos, counts, height=0.58, color=colors, edgecolor=TEXT, linewidth=0.9, alpha=0.92)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 2200)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(stages, fontsize=8.6, color=TEXT)
    ax2.set_xlabel("Target Count (log scale)", fontsize=10)
    ax2.set_title("Wave 2B Honest Funnel (0 Epoch-Confirmed While DataLink Down)", fontsize=10.0, fontweight="bold", pad=8)
    for bar, cnt in zip(bars, counts):
        ax2.text(cnt * 1.18, bar.get_y() + bar.get_height() / 2.0, f"n = {cnt}",
                 va="center", ha="left", color=TEXT, fontsize=9.8, fontweight="bold")

    fig.suptitle("Wave 2B Track 3 Giant UV Audit & End-to-End Falsification Funnel", color=TEXT, fontsize=13.2, fontweight="bold", y=0.96)
    p_png = OUT_DIR / "wave2_proof_03_uv_giant_unlock_and_funnel.png"
    p_svg = OUT_DIR / "wave2_proof_03_uv_giant_unlock_and_funnel.svg"
    fig.savefig(p_png, dpi=175, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def _load_clean_tess(sid: int) -> tuple[np.ndarray, np.ndarray, dict]:
    tdir = SCRATCH_W2B / "tess"
    if sid == 5223559089623567616:
        with fits.open(tdir / "5223559089623567616_TASOC_s0002.fits") as hdul:
            d = hdul[1].data
            t = np.asarray(d["TIME"], dtype=float)
            f = np.asarray(d["FLUX_CORR"], dtype=float)
            q = np.asarray(d["QUALITY"], dtype=int)
        m = np.isfinite(t) & np.isfinite(f) & (q == 0)
        t, f = t[m], f[m]
        # TASOC FLUX_CORR is already relative flux in ppm (10,000 ppm = 1%)
        y = (f - float(np.median(f))) / 1e4
        sig = 1.4826 * float(np.median(np.abs(y)))
        keep = np.abs(y) < 6.0 * sig
        t, y = t[keep], y[keep]
        meta = {
            "tic": "TIC 301925005", "pipe": "TASOC S0002 (T=14.08)",
            "mad": float(np.median(np.abs(y))), "rms": float(np.std(y)),
            "note": "No eclipses/flares; Gaia NON_VAR", "color": ORANGE, "fit_p": None,
        }
        return t, y, meta

    if sid == 2244790053399892608:
        with fits.open(tdir / "2244790053399892608_TASOC_s0015.fits") as hdul:
            d = hdul[1].data
            t = np.asarray(d["TIME"], dtype=float)
            f = np.asarray(d["FLUX_CORR"], dtype=float)
            q = np.asarray(d["QUALITY"], dtype=int)
        m = np.isfinite(t) & np.isfinite(f) & (q == 0)
        t, f = t[m], f[m]
        # TASOC FLUX_CORR is already relative flux in ppm (10,000 ppm = 1%)
        y = (f - float(np.median(f))) / 1e4
        sig = 1.4826 * float(np.median(np.abs(y)))
        keep = np.abs(y) < 6.0 * sig
        t, y = t[keep], y[keep]
        meta = {
            "tic": "TIC 236886939", "pipe": "TASOC S0015 (T=14.68)",
            "mad": float(np.median(np.abs(y))), "rms": float(np.std(y)),
            "note": "LS P=2.80d (1.89%) = Gaia SOLARLIKE", "color": CYAN, "fit_p": 2.795,
        }
        return t, y, meta

    with fits.open(tdir / "5400670862165771008_GSFC-ELEANOR-LITE.fits") as hdul:
        d = hdul[1].data
        t = np.asarray(d["TIME"], dtype=float)
        f = np.asarray(d["CORR_FLUX"], dtype=float)
        q = np.asarray(d["QUALITY"], dtype=int)
    m = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[m], f[m]
    # Trim Sector 9 orbit-start (first 1.5 d) and mid-sector downlink thermal ramp (1555.41..1557.33)
    good = (t > t.min() + 1.5) & ~((t >= 1555.41) & (t <= 1557.33))
    t, f = t[good], f[good]
    med = float(np.median(f))
    y = (f / med - 1.0) * 100.0
    sig = 1.4826 * float(np.median(np.abs(y)))
    keep = np.abs(y) < 6.0 * sig
    t, y = t[keep], y[keep]
    meta = {
        "tic": "TIC 151639110", "pipe": "ELEANOR S0009 (T=15.78)",
        "mad": float(np.median(np.abs(y))), "rms": float(np.std(y)),
        "note": "Flat (MAD=0.26%); zero eclipses/spots", "color": EMERALD, "fit_p": None,
    }
    return t, y, meta


def make_plate_4() -> None:
    cdir = SCRATCH_W2B / "cutouts"
    specs = [
        (5223559089623567616, cdir / "5223559089623567616.png",
         "Hero 1: 522355..616 (SkyMapper 36\")", "Isolated (0 Gaia neighbors <15\")", ORANGE, False),
        (2244790053399892608, cdir / "2244790053399892608.png",
         "Hero 2: 224479..608 (Pan-STARRS 36\")", "Isolated (nearest neighbor 14.6\")", CYAN, False),
        (5400670862165771008, cdir / "5400670862165771008_desi10.png",
         "Hero 3: 540067..008 (DESI DR10 36\")", "+3.26m red nbr 5.05\"N (in SPHEREx)", EMERALD, True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.6), facecolor=BG, gridspec_kw={"height_ratios": [1.05, 0.95]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.08, hspace=0.30, wspace=0.22)

    for idx, (sid, img_path, top_title, sub_note, accent, mark_nbr) in enumerate(specs):
        # Top row: archival optical cutout
        ax_img = axes[0, idx]
        ax_img.set_facecolor(PANEL)
        im = Image.open(img_path).convert("RGB")
        arr = np.asarray(im)
        h, w = arr.shape[:2]
        ax_img.imshow(arr, extent=[-18.0, 18.0, -18.0, 18.0], origin="upper")
        # 15" Gaia blend cone circle
        circ = Circle((0.0, 0.0), radius=15.0, fill=False, edgecolor=accent, lw=1.4, ls="--", alpha=0.9)
        ax_img.add_patch(circ)
        # Central target crosshair (open gap in center)
        ax_img.plot([-3.5, -1.3], [0, 0], color=GOLD, lw=1.2)
        ax_img.plot([1.3, 3.5], [0, 0], color=GOLD, lw=1.2)
        ax_img.plot([0, 0], [-3.5, -1.3], color=GOLD, lw=1.2)
        ax_img.plot([0, 0], [1.3, 3.5], color=GOLD, lw=1.2)
        if mark_nbr:
            ax_img.annotate(
                "+3.26m red nbr\n(5.05\" N)",
                xy=(0.2, 5.1), xytext=(6.2, 10.5),
                color=GOLD, fontsize=8.0, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.2),
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#080D1A", edgecolor=GOLD, alpha=0.85, lw=0.8),
            )
        ax_img.text(
            0.03, 0.04, sub_note, transform=ax_img.transAxes, fontsize=8.0, color=TEXT,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#080D1A", edgecolor=accent, alpha=0.88, lw=0.9),
        )
        ax_img.text(0.96, 0.95, "15\" cone", transform=ax_img.transAxes, fontsize=7.8,
                    color=accent, va="top", ha="right", fontweight="bold")
        ax_img.set_xlim(-18.0, 18.0)
        ax_img.set_ylim(-18.0, 18.0)
        ax_img.set_xlabel("dRA (arcsec, E left)", fontsize=9.0, color=TEXT)
        if idx == 0:
            ax_img.set_ylabel("dDec (arcsec, N up)", fontsize=9.0, color=TEXT)
        ax_img.tick_params(colors=TEXT, labelsize=8.5)
        for sp in ax_img.spines.values():
            sp.set_color("#33456B")
            sp.set_linewidth(0.9)
        ax_img.set_title(top_title, fontsize=9.8, fontweight="bold", color=TEXT, pad=7)

        # Bottom row: MAST TESS light curve
        ax_lc = axes[1, idx]
        _style_ax(ax_lc)
        t, y, meta = _load_clean_tess(sid)
        t0 = float(t.min())
        dt = t - t0
        ax_lc.scatter(dt, y, s=6.5, color=meta["color"], alpha=0.68, edgecolors="none", rasterized=True)
        ax_lc.axhline(0.0, color=MUTED, ls="--", lw=0.9, alpha=0.7)

        if meta["fit_p"] is not None:
            ls = LombScargle(dt, y)
            t_grid = np.linspace(dt.min(), dt.max(), 400)
            y_fit = ls.model(t_grid, 1.0 / meta["fit_p"])
            ax_lc.plot(t_grid, y_fit, color=GOLD, lw=1.4, alpha=0.95, label=f"LS P={meta['fit_p']:.2f}d")
            ax_lc.legend(loc="upper right", frameon=True, facecolor="#080D1A", edgecolor="#33456B", labelcolor=TEXT, fontsize=7.6)

        ymax = max(2.2, float(np.percentile(np.abs(y), 99.5)) * 1.45)
        ax_lc.set_ylim(-ymax, ymax)
        ax_lc.set_xlim(-0.5, float(dt.max()) + 0.5)
        ax_lc.set_xlabel(f"Time - BTJD {t0:.1f} (days)", fontsize=9.2)
        if idx == 0:
            ax_lc.set_ylabel("Relative TESS Flux (%)", fontsize=9.5)
        ax_lc.set_title(f"{meta['tic']} — {meta['pipe']} (N={len(t)})", fontsize=9.6, fontweight="bold", pad=6)
        ax_lc.text(
            0.03, 0.05, f"MAD = {meta['mad']:.2f}% | RMS = {meta['rms']:.2f}%\n{meta['note']}",
            transform=ax_lc.transAxes, fontsize=7.8, color=TEXT, va="bottom", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#080D1A", edgecolor=meta["color"], alpha=0.92, lw=0.9),
        )

    fig.suptitle("Wave 2B Archival 36\" Optical Cutouts & MAST TESS Light Curves", color=TEXT, fontsize=13.2, fontweight="bold", y=0.965)
    p_png = OUT_DIR / "wave2_proof_04_hero_cutouts_and_tess.png"
    p_svg = OUT_DIR / "wave2_proof_04_hero_cutouts_and_tess.svg"
    fig.savefig(p_png, dpi=150, facecolor=BG)
    fig.savefig(p_svg, facecolor=BG)
    plt.close(fig)
    print(f"Saved {p_png.name} ({p_png.stat().st_size/1024:.1f} KiB)")


def main() -> None:
    audit = json.loads((REPO_ROOT / "data" / "wave2_stage4_elite_audit.json").read_text())
    audit_map = {int(r["source_id"]): r for r in audit["results"]}
    hero_ver = json.loads((REPO_ROOT / "data" / "wave2_hero_deep_verification.json").read_text())
    f4c = pd.read_csv(REPO_ROOT / "data" / "wave2_stage4c_tier1_forensics.csv")
    f4c_map = {int(r["source_id"]): r for _, r in f4c.iterrows()}
    w2b = pd.read_csv(REPO_ROOT / "data" / "wave2b_gaia_forensics.csv")
    w2b_map = {int(r["source_id"]): r for _, r in w2b.iterrows()}
    e4 = pd.read_csv(REPO_ROOT / "data" / "wave2_stage4_elite_audit.csv")
    t3 = pd.read_csv(REPO_ROOT / "data" / "wave2_track3_uv_giant_audit.csv")
    t12 = pd.read_csv(REPO_ROOT / "data" / "wave2_tracks12_broad_prescreen.csv")

    make_plate_1(audit_map, hero_ver, f4c_map, w2b_map)
    make_plate_2(e4, f4c, hero_ver, w2b)
    make_plate_3(t3, t12, e4)
    make_plate_4()


if __name__ == "__main__":
    main()
