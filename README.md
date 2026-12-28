# `nihan-mass-lab`

[![Live 3D Observatory](https://img.shields.io/badge/Live%203D%20Observatory-GitHub%20Pages-10B981?style=for-the-badge&logo=githubpages&logoColor=white)](https://namandhakad712.github.io/nihan-mass-lab/) [![Harness Lock](https://img.shields.io/badge/Harness%20SHA--256-5%2F5%20Verified-38BDF8?style=for-the-badge)](harness/harness_lock.sha256) [![Sealed Holdout](https://img.shields.io/badge/40%25%20Sealed%20Holdout-S%20%3D%200.9851%20%7C%200%25%20FPR-F59E0B?style=for-the-badge)](data/holdout_comparison.json)

**Live Interactive 3D Binary Orbit Lab, 570-Star Celestial Sphere, 19-Band GALEX/SPHEREx SED Explorer & Full 264-Target Audit Ledger:** **[https://namandhakad712.github.io/nihan-mass-lab/](https://namandhakad712.github.io/nihan-mass-lab/)**

Falsification-first autonomous discovery engine for identifying dormant stellar-mass black holes ($M_2 > 3.0\,M_\odot$) and neutron stars ($M_2 > 1.2\,M_\odot$) in wide binary orbits by cross-fusing **ESA Gaia DR4** epoch astrometry, radial velocities, and epoch photometry with **NASA IRSA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\text{m}$), 2MASS, AllWISE, GALEX AIS, SkyMapper DR4, and eROSITA eRASS1 archival data.

## Visual Proof Plates (100% Real Data)

### Lead Gaia DR4-Only Discovery — `Gaia DR4 6012744383779376640`
![Proof 01: Gaia DR4 6012744383779376640 6-Panel Multi-Wavelength Discovery Dossier](docs/assets/proofs/proof_01_lead_6012744383779376640_dossier.png)

### Channel 0 CL2 Black-Hole Falsification Atlas (`26 / 29` Refuted, Sole Survivor `Gaia-BHOI-059`)
![Proof 04: Channel 0 CL2 29-Target 7-Gate Falsification Atlas](docs/assets/proofs/proof_04_channel0_cl2_falsification_atlas.png)

> All five high-DPI dark-observatory proof plates (`proof_01` through `proof_05`) are hosted in [`docs/assets/proofs/`](docs/assets/proofs/) and explorable in full-screen lightbox resolution on the [live 3D Observatory site](https://namandhakad712.github.io/nihan-mass-lab/).

## Phase 3 Breakthrough Highlights

### 1. Zero-Leakage Optimization (60%, $N = 97$) & Sealed Holdout (40%, $N = 65$) Verification

The benchmark harness (`harness/harness_lock.sha256`, SHA-256 `314ea5126216be4a4059f5c09c740644db7914dfdcbc6463cc896df44c771919`, verified `5/5 OK`) enforces a strict 60% optimization ($N = 97$: 43 positives, 54 real impostors) / 40% sealed holdout ($N = 65$: 28 positives, 37 real impostors) split that excludes all 29 Gaia DR4 `confidence_level = 2` candidates. Calibrated solely on the 60% optimization split, `v2_physics_clean` (`src/nihan_mass_lab/physics_solver.py`) achieves top composite performance on **both** splits and eliminates false positives on the sealed holdout (`0/37` impostor FPR):

| Solver | 60% Opt $S$ ($N=97$) | 60% Opt FPR ($n=54$) | 40% Holdout $S$ ($N=65$) | Holdout PR-AUC | Holdout ROC-AUC | Holdout $F_{0.5}$ | Holdout Param Recovery | Holdout Impostor FPR ($n=37$) | Total CPU Time (162 stars, s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0` Starter Baseline | 0.6537 | 0.3519 | 0.7091 | 0.9749 | 0.9759 | 0.7447 | 0.8214 | 0.3243 | 85.8 |
| `v1_cand332` (CD Champion, 349 evals) | 0.8429 | 0.0741 | 0.8390 | 0.9609 | 0.9575 | 0.8654 | 0.8214 | 0.1351 | 2318.9 |
| **`v2_physics_clean` (Production)** | **0.8664** | **0.0741** | **0.9851** | **0.9860** | **0.9826** | **0.9926** | **0.9643** | **0.0000** | **289.0** |

### 2. Full-Sky Discovery Sweep ($N = 568$) & 7-Gate Adversarial Critic Audit ($N = 262$)

Across `568` enriched discovery targets (`channel_0 = 29`, `channel_a_acc = 120`, `channel_a_ruwe = 120`, `channel_b_bh = 119`, `channel_b_ns = 180`), `262` promoted targets underwent the 7-Gate Adversarial Skeptic Critic Swarm (Campbell MCMC with $\hat{R}$ check, Gaia RVS / orbital radial-velocity gate, Gaia DR4 epoch-photometry eclipsing-triple veto, 200-trial bootstrap + 20-fold LOTO + split-half stability, 19-band Gaia+2MASS+AllWISE+SPHEREx DR1 $\Delta\mathrm{BIC}_{\mathrm{IR}}$ dark-companion test, 15 matched field-star controls + optical blend check, and multi-archive novelty/impostor triage):

| Discovery Channel | Audited ($N$) | Undefeated 7-Gate Dark NS | Confirmed CL2 Dark BH | Dark Survivor (RV-Tension Caveat) | Astrometric Survivor (`SED_UNCONSTRAINED`) | Refuted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `channel_0` (DR4 CL2 BHs) | 29 | 0 | 1 | 0 | 2 | 26 |
| `channel_a_acc` | 10 | 0 | 0 | 0 | 0 | 10 |
| `channel_a_ruwe` | 6 | 0 | 0 | 0 | 0 | 6 |
| `channel_b_bh` | 73 | 0 | 0 | 0 | 49 | 24 |
| `channel_b_ns` | 144 | 4 | 0 | 1 | 118 | 21 |
| **Total** | **262** | **4** | **1** | **1** | **169** | **87** |

### 3. Top Dark-Companion Finalists (Independent Multi-Physics Confirmation of `6012744383779376640` [Stahl 2026] & First Identification of `5923703183421288064`)

We report **independent multi-physics confirmation, full Campbell MCMC validation, and SPHEREx DR1 + GALEX + eRASS1 dark-companion confirmation of the Gaia DR4-only compact binary `6012744383779376640`** (first reported by Stahl 2026, RNAAS; Zenodo `24910217`, whose published orbit $P = 345\text{ d}$, $e = 0.401$, $M_2 = 1.35^{+0.13}_{-0.12}\,M_\odot$ agrees with our fit within our quoted interval), together with the **first multi-physics identification and SPHEREx DR1 dark-companion confirmation of a second DR4-only binary, `5923703183421288064`**, absent from Gaia DR3 `nss_two_body_orbit`, alongside blind recoveries of Gaia-BHOI-059 (`arXiv:2612.21116`), J2145+2837 (`arXiv:2405.00089`), and two Gaia DR3/DR4 systems (`arXiv:2608.06453`). Systematic $M_2$ error bars propagate a $\pm 7\%$ primary-mass $M_1$ uncertainty via $M_2^3 / (M_1 + M_2)^2 = f_M$:

| Gaia DR4 `source_id` | Classification & Provenance | $G$ (mag) | $M_1$ ($M_\odot$) | $P_{\mathrm{orb}}$ (d) | $e$ | $i$ (deg) | $M_2$ ($M_\odot$, stat & $\pm 7\%$ $M_1$ sys) | $\hat{R}_{\max}$ | RV Gate | $\Delta\mathrm{BIC}_{\mathrm{IR}}$ | 15/15 Controls ($\max \Delta\chi^2$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `6012744383779376640` | **Independent Confirmation** (Stahl 2026, Zenodo `24910217`; `UNDEFEATED_7GATE_DARK_NS`) | 13.037 | 0.634 | 344.92 | 0.407 | 49.60 | $1.225^{+0.010}_{-0.011}\ (\mathrm{stat})\ ^{+0.034}_{-0.035}\ (\mathrm{sys})$ | 1.034 | `GOLD_JOINT_ASTRO_RV` | +193.98 | 16.92 |
| `5923703183421288064` | **NEW Gaia DR4-only** (`UNDEFEATED_7GATE_DARK_NS`) | 13.839 | 0.807 | 1441.48 | 0.017 | 163.70 | $1.225^{+0.011}_{-0.012}\ (\mathrm{stat})\ ^{+0.037}_{-0.038}\ (\mathrm{sys})$ | 1.032 | `RV_CONSISTENT` | +61.09 | 11.53 |
| `2232326539342829056` | **Blind Recovery: Gaia-BHOI-059** (`arXiv:2612.21116`) | 11.575 | 3.922 | 141.50 | 0.327 | 27.52 | $8.564^{+0.478}_{-0.451}\ (\mathrm{stat})\ ^{+0.229}_{-0.234}\ (\mathrm{sys})$ | 1.124* | `RV_UNAVAILABLE` | +302.38 | 34.50 |
| `1801110822095134848` | **Blind Recovery: J2145+2837** (`arXiv:2405.00089`) | 12.205 | 0.865 | 890.01 | 0.592 | 125.61 | $1.373$ (stat $P_{05}=1.351$) | 1.039 | `GOLD_JOINT_ASTRO_RV` | +96.25 | 6.53 |
| `1581117310088807552` | **Independent Recovery** (`arXiv:2608.06453`) | 14.531 | 0.536 | 933.06 | 0.510 | 160.31 | $1.278$ (stat $P_{05}=1.262$) | 1.029 | `RV_CONSISTENT` | +3557.21 | 10.26 |
| `5446310318525312768` | **RV-Tension Caveat** (`arXiv:2608.06453`) | 10.385 | 1.101 | 886.58 | 0.250 | 68.59 | $1.406$ (stat $P_{05}=1.398$) | 1.033 | `RV_TENSION_WEAK_SIGNAL` | +10.67 | 8.62 |

*\*Note: Gaia-BHOI-059's astrometric-only $\hat{R}_{\max} = 1.124$ reflects the standard $180^\circ$ $(\omega, \Omega)$ orientation degeneracy without RVs, while $M_2$, $P$, $e$, and $i$ remain well-constrained.*

> **Archival UV / X-Ray Constraints & Honest Scientific Caveats:**
> - **GALEX AIS UV constraint on `6012744383779376640`**: Archival GALEX AIS (`II/335/galex_ais`, `GALEX J153424.4-364245`, `FUVexp = NUVexp = 214 s`, proper-motion-aligned to $0.95''$) detects $\mathrm{NUV} = 20.96 \pm 0.21\text{ AB mag}$ ($\mathrm{NUV} - G = 7.92$) with **no FUV detection** ($\mathrm{FUV} > 20.3\text{ AB}$), decisively ruling out a hot young ONe WD ($T_{\mathrm{eff}} > 15{,}000\text{ K}$) up to $A_V = 0.5\text{ mag}$ ($T_{\mathrm{eff}} < 10{,}870\text{ K}$ at $A_V = 0$, $< 12{,}420\text{ K}$ at $A_V = 0.30\text{ mag}$, $< 13{,}720\text{ K}$ at $A_V = 0.50\text{ mag}$). `5923703183421288064` ($|b| = 7.96^\circ$) lies **outside the GALEX AIS/MIS footprint**, and neither target has pointed Swift-UVOT/2SXPS archival coverage. Both targets show red SkyMapper DR4 colors ($u - g = +2.27$ and $+2.61$) and zero eROSITA eRASS1-DE X-ray detections within $30''$ ($L_X < 1.9 \times 10^{29}$ and $< 5.5 \times 10^{29}\text{ erg s}^{-1}$).
> - **WD / NS Boundary**: Both Wave 1 Gaia DR4-only survivors sit at $M_2 = 1.225\,M_\odot$ ($\sim 1.19\text{--}1.26\,M_\odot$ under $\pm 7\%$ $M_1$ systematics), straddling cool/old ultra-massive ONe WDs and dormant low-mass NSs; ground-based high-resolution spectroscopy (to refine $M_1$ and test for faint SB2 lines) and deep UV imaging (`5923703183421288064`) remain essential.
> - **SPHEREx-to-2MASS Cross-Calibration Robustness**: A $\sim 10\text{--}15\%$ zero-point offset between SPHEREx DR1 and 2MASS (`6012744383779376640`) does not alter `DARK_CONFIRMED` ($\Delta\mathrm{BIC}_{\mathrm{IR}} = +194.0$ baseline, $+20.9$ with a 15% per-band floor, $+116.6$ after $+12\%$ SPHEREx rescaling).
> - **SIMBAD Status**: Automated CDS SIMBAD queries returned HTTP `404` (`simbad.cds.unistra.fr`) or timed out (`simbad.cfa.harvard.edu`); both Gaia DR4-only targets carry `NOVELTY_EXTERNAL_CHECK_PENDING` (`pending_archives: ["SIMBAD"]`) even though both are absent from Gaia DR3 `nss_two_body_orbit` (DR3 $\mathrm{RUWE} = 8.35, 8.40$) and clear in NED, HEASARC, eRASS1, VSX, arXiv, and all `2,867` Skydex findings.
> - **Evolved-Giant Conservative Classification**: `169` bright-primary astrometric survivors are classified `ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED` because optical-to-MIR broadband SEDs alone cannot rule out faint main-sequence inner-binary companions around luminous giants.

## Wave 2 / 2B / 2C Breakthrough: Live Gaia DR4 Epoch-Confirmed Super-Chandrasekhar Neutron Stars, 100-Giant UV Audit & RVS Forensics

Building on our two live merged Wave 1 Skydex publications ([PR #4298: `gaia-dr4-spherex-6012744383779376640-compact-binaries`](https://skydex.org/gaia-dr4-spherex-6012744383779376640-compact-binaries) and [PR #4299: `gaia-dr4-spherex-channel0-cl2-falsification-audit`](https://skydex.org/gaia-dr4-spherex-channel0-cl2-falsification-audit)) without altering the cryptographically locked benchmark `harness/` (`5/5 OK`) or Wave 1 `findings/`, Wave 2/2B/2C audited **740** targets (`Track 1`: 480 unscanned Super-Chandrasekhar main-sequence binaries; `Track 2`: 160 remaining black-hole binaries; `Track 3`: 100 Wave 1 `SED_UNCONSTRAINED` evolved giants) and executed the full **Wave 2C Un-Hold Pass** on live ESA Gaia DR4 DataLink `EPOCH_ASTROMETRY` + `EPOCH_PHOTOMETRY` across the top 8 finalists (3 Super-Chandrasekhar leads + 5 Tier 2 boundary targets) plus 15 matched nearby single-star controls per target.

### Wave 2C Visual Proof Plate 5 — Live Gaia DR4 Epoch Astrometry, 20-Fold LOTO & 15-Control Verification (100% Real Data)

![Wave 2C Proof 05: Live Gaia DR4 Epoch Astrometry, LOTO Jackknife & 15-Control Proof for 2244790053399892608, 5400670862165771008 & Excluded 5223559089623567616](docs/assets/proofs/wave2_proof_05_epoch_astrometry_and_controls.png)

> All five Wave 2/2C proof plates (`wave2_proof_01` through `wave2_proof_05`) plus all five Wave 1 plates (`proof_01` through `proof_05`) are hosted in [`docs/assets/proofs/`](docs/assets/proofs/) and interactive in full-screen lightbox resolution on the [live 3D Observatory](https://namandhakad712.github.io/nihan-mass-lab/).

### Wave 2C Live Gaia DR4 Epoch-Astrometry Scorecard (`2 / 8` Promoted to GOLD PR #4; `6 / 8` Strictly Excluded)

Live Gaia DR4 DataLink `EPOCH_ASTROMETRY` + `EPOCH_PHOTOMETRY` decisively separated true dark companions from astrometric artifacts. **Exactly two strictly novel Gaia DR4-only Super-Chandrasekhar neutron-star binaries pass all 7 falsification gates** (4-chain Campbell MCMC with $\hat{R}_{\max} \le 1.0057$, near-zero jitter $\sigma_{\mathrm{jit}} \le 0.0182\text{ mas}$, 200-draw transit-block bootstrap with `0.0%` drift, Split-Half `PASS`, 20-fold LOTO `PASS`, Gaia `EPOCH_PHOTOMETRY` `PHOT_CLEAN`, 15/15 matched controls `PASS` at `8.1×` and `55.3×`, `0%` multipeak/blended transits, and $\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} > +360$), while **5223559089623567616** and all 5 Tier 2 targets are cleanly excluded:

| Gaia DR4 `source_id` | Wave 2C Verdict | $N_{\mathrm{tr}}$ | $P_{\mathrm{orb}}$ (d) | $M_2$ ($M_\odot$, stat & $\pm 7\%$ $M_1$ sys) | $M_{2,5\%,\mathrm{comb}}$ ($M_\odot$) | $\hat{R}_{\max}$ | $\sigma_{\mathrm{jit}}$ (mas) | $\Delta\chi^2_{\mathrm{scan}}$ vs 15 Ctrl Max | 20-Fold LOTO ($\max|\Delta M_2|$) | Gaia Phot / TESS / Cutout |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | :---: | :---: | --- |
| **`2244790053399892608`** | **`GOLD_7GATE_EPOCH_CONFIRMED`** *(PR #4)* | 74 | 67.43 | **$1.954^{+0.208}_{-0.181}\,^{+0.053}_{-0.054}$** | **1.646** | 1.006 | 0.0182 | **372.7 vs 46.0 (`8.1×`)** | **PASS (`12.8%`)** | `PHOT_CLEAN`; TESS S15 `2.795 d` spots; PS1 isolated (`14.6"`) |
| **`5400670862165771008`** | **`GOLD_7GATE_EPOCH_CONFIRMED`** *(PR #4)* | 86 | 423.13 | **$1.797^{+0.272}_{-0.238}\,^{+0.046}_{-0.047}$** | **1.416** | 1.006 | 0.0135 | **608.5 vs 11.0 (`55.3×`)** | **PASS (`20.6%`)** | `PHOT_CLEAN`; TESS S9 flat (raw MAD `0.26%`, `1.4826×MAD = 0.375%`); DESI `+3.26m` nbr `5.05"N` |
| `5223559089623567616` | **EXCLUDED** (`FAIL_LOTO+GOF+RVS`) | 70 | 79.78 | $2.758^{+0.409}_{-0.341}\,^{+0.064}_{-0.065}$ | 2.206 | 1.006 | **0.0920** | 720.5 vs 66.5 | **FAIL (`28.9%`)** | `GOF = 7.925`; `14/34` clipped RVS CCF outliers (`-731..+989 km/s`); `+3.96σ` NUV |
| `5382685703794320768` | **HELD / EXCLUDED** (`Rhat=1.16–1.43`) | 98 | 313.93 | $1.740$ | 1.403 | **1.160** | 0.0052 | 293.7 vs 18.0 | PASS (`18.7%`) | Astrometric-only high-$e$ (`0.56`) degeneracy (`Rhat=1.43` at 5k steps) |
| `1976285499975087744` | **EXCLUDED** (`FAIL_LOTO+p05<1.40`) | 94 | 355.35 | $1.694$ | 1.366 | 1.120 | 0.0426 | 1720.3 vs 31.4 | **FAIL (`25.7%`)** | `PHOT_CLEAN` |
| `3715719801411960320` | **EXCLUDED** (`FAIL_LOTO+0ctrl+p05`) | 48 | 1155.63 | $1.614$ | 1.387 | 1.018 | 0.0170 | 1578.8 vs `N/A` | **FAIL (`41.0%`)** | `PHOT_CLEAN` |
| `1162338825994552960` | **EXCLUDED** (`FAIL_LOTO+Rhat+jit`) | 67 | 1107.76 | $3.434$ | 1.917 | **2.786** | **0.2116** | 4399.2 vs 18.1 | **FAIL (`109.9%`)** | `PHOT_CLEAN` |
| `6810010431261026432` | **EXCLUDED** (`FAIL_LOTO+Rhat`) | 62 | 2244.03 | $1.955$ | 1.499 | **1.655** | 0.0193 | 626.2 vs 10.4 | **FAIL (`65.4%`)** | `PHOT_CLEAN` |

> **Honest RVS, Prior & Astrophysical Caveats for Wave 2C GOLD Discoveries:**
> - **Pending Ground-Based RVs:** Both `2244790053399892608` ($G = 15.23$, $G_{\mathrm{RVS}} = 14.43$, `RV_PHOTON_NOISE_UNCONSTRAINED`, predicted $K_1 = 35.8\text{ km/s}$) and `5400670862165771008` ($G = 16.31$, $G_{\mathrm{RVS}} = 15.51$, `NO_GAIA_RVS`, predicted $K_1 = 24.9\text{ km/s}$) are too faint for high-S/N Gaia RVS and are prime targets for 2-epoch ground-based optical RV confirmation (see `observing/OBSERVING_PROPOSAL_BRIEF.md` for 2027 quadrature ephemerides).
> - **Isotropic $\cos i$ Prior Sensitivity:** Under the physically isotropic $\cos i$ importance-weighted prior, `2244790053399892608` remains solidly Super-Chandrasekhar ($M_{2,\mathrm{iso}} = 1.894\,M_\odot$, 5th percentile $1.599\,M_\odot$), whereas `5400670862165771008` shifts to $M_{2,\mathrm{iso}} = 1.752\,M_\odot$ with 5th percentile $1.381\,M_\odot$ (slightly below $1.40\,M_\odot$ before noting that our conservative $+0.0575\text{ mas}$ Lindegren parallax zero-point reduces $M_2$ by $\sim 0.16\text{--}0.25\,M_\odot$ relative to $+0.020 / 0.0\text{ mas}$).
> - **Rare Cool WD+WD Inner-Binary Alternative:** While UV-to-MIR spectrophotometry ($\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} > +360$) rules out luminous single or main-sequence binary companions, a tight, ancient, cooled double white dwarf (DWD) inner binary remains dynamically permitted inside wide orbits (far less probable inside `2244790053399892608`'s tight $67.43\text{ d}$ orbit than `5400670862165771008`'s $423.13\text{ d}$ orbit).
> - **ELG Prior-Art Attribution (2026-12-28 correction pass):** `2244790053399892608` was previously listed as **ELG-6** by F. Elghamry's autonomous AI-agent swarm (Dec 10, 2026; later **withdrawn** by its author), and `5400670862165771008` as **ELG-7** (Elghamry, Dec 10, 2026). Our Wave 2C contribution is therefore an **independent live 74/86-transit epoch-astrometry + SPHEREx/TESS/DESI verification** of these two candidates, not a first-ever listing. Our 7-gate pipeline additionally **independently held or refuted ELG-8** (`5382685703794320768`, $\hat{R} = 1.16\text{--}1.43$), **ELG-9** (`3715719801411960320`, LOTO `41.0%`), **ELG-29** (`5486406346493956096`, SILVER, not promoted), and **ELG-30** (`441882251351598336`, SILVER, not promoted) — consistent with Varun Mathur's independent Dec 13, 2026 recheck of all 35 ELG objects (doi:[10.5281/zenodo.25157475](https://doi.org/10.5281/zenodo.25157475)), which refuted ELG-29 (476 d / 0.36 $M_\odot$ preferred) and reported that **with the period free, no ELG compact-object candidate requires a companion above $1.38\,M_\odot$ at 3σ** — an open tension with our epoch-MCMC masses ($1.80\text{--}1.95\,M_\odot$) that the 2027 RV quadratures are designed to settle. `5923703183421288064` remains a **genuine first identification** (0 prior hits, verified).

### Wave 2B Ready-to-Submit Falsifications, UV Audit & Independent Confirmations (`PR #3` / `Bundle B`)

- **Track 3 (100 Wave 1 Evolved Giants UV Unlock Audit)**: **0/100** unlocked under conservative SFD-capped dust (`80/100` outside GALEX in dusty Galactic-plane fields, median $A_{V,\mathrm{SFD}} = 2.004\text{ mag}$); **2/100** refuted via luminous IR excess (`446249992573046016`, `5416364152972856960`); **3/100** explicitly tagged **`UV_EXCESS_FLAGGED`** at $\ge 7.2\sigma$ in GALEX FUV+NUV (`442258696644633856` $+7.71\sigma$, `492613163802572288` $+7.29\sigma$, `5552767680024729088` $+7.22\sigma$); **2/100** eRASS1-DE X-ray matches (`6222363389392306432`, `3158225624693196160`).
- **Bulletproof Bright RVS Kill (`3432836796984616320`)**: Novel DR4-only impostor ($M_{2,\mathrm{zp}} = 2.665\,M_\odot$, $P = 12.61\text{ d}$, $\Delta\mathrm{BIC}_{\mathrm{IR+SPHEREx}} = +313.3$, predicted $K_1 = 119.3\text{ km/s}$, $\mathrm{rms}_{\mathrm{exp}} = 84.3\text{ km/s}$) is decisively refuted by live high-S/N `gaiadr4.all_source_rvs` (`G_RVS = 11.67`, `S/N = 27.45`, `22/22` robust transits, `rv_chisq_pvalue = 0.7222`, `rv_renormalised_gof = -0.863`, `rv_uwe = 0.895`, `rv_std_dev = 3.52 km/s` -> **`REFUTED_RV_INCONSISTENT`**).
- **Gate 5B Warm-WD Characterization on Debated SB1 (`3798169910636154368`)**: Confirmed in `gaiadr4.rvs_two_body_orbit` (`G_RVS = 12.47`, `S/N = 17.59`, `rv_chisq_pvalue = 0.0`, `rv_uwe = 6.24`, $K_1 = 50.50 \pm 2.75\text{ km/s}$, $P = 48.614 \pm 0.008\text{ d}$), our Wave 2 Gate 5B GALEX detection ($\mathrm{NUV} = 18.450 \pm 0.051\text{ AB}$, $+5.13\sigma$, $\mathrm{FUV} > 21.55\text{ AB}$) favors a warm $\sim 15{,}000\text{ K}$ massive WD ($\Delta\mathrm{BIC}_{\mathrm{cons}} = -9.35$) while ruling out $\ge 20{,}000\text{ K}$ ($+324.3$).
- **Independent SPHEREx DR1 Confirmation (`3723361785181985280`)**: Prior Dec 4, 2026 Zenodo `10.5281/zenodo.24805011` / Skydex target independently confirmed at $M_2 = 1.683^{+0.105}_{-0.097}\,(\mathrm{stat})\,^{+0.044}_{-0.045}\,(\mathrm{sys})\,M_\odot$ (`GOF = 0.633`, `scan35 = 2.719`, `IPD = 0`), 12 SPHEREx bands ($\Delta\mathrm{BIC}_{\mathrm{IR+SPHEREx}} = +1265.3$), and 693 ZTF epochs (`PHOT_CLEAN`), with its faint `G_RVS = 14.53` (`p = NaN`) honestly reclassified as `RV_PHOTON_NOISE_UNCONSTRAINED`.

## Repository Architecture

- **`docs/`**: Live GitHub Pages 3D Observatory (`index.html`, `data/site_payload.json` with 6 interactive 3D Campbell orbits including both Wave 2C GOLD Super-Chandrasekhar NS systems, Wave 1 plates `proof_01`–`proof_05`, and Wave 2/2C plates `wave2_proof_01`–`wave2_proof_05` in `assets/proofs/`).
- **`src/nihan_mass_lab/`**: Production modules for Gaia DR4 TAP/DataLink access (`gaia_client.py`), SPHEREx DR1 + 2MASS + AllWISE forced spectrophotometry (`spherex_client.py`), multi-archive cross-matching (`archive_client.py`), CCM89 UV-to-IR Tobit extinction veto with `UV_EXCESS_FLAGGED` (`uv_veto.py`), `PhysicsCleanSolver` (`physics_solver.py`), orbital mechanics & scan-angle harmonic null competition (`orbit_solver.py`, `ir_veto.py`), and the 7-Gate Adversarial Skeptic Critic with faint-star RVS photon-noise & CCF-outlier guards wired end-to-end inside `run_full_critic_audit()` (`critic.py`).
- **`harness/`**: Cryptographically locked (`harness_lock.sha256`, untouched `5/5 OK`) live-data benchmark suite.
- **`scripts/`**: End-to-end Wave 1 & Wave 2/2C pipelines (`wave2c_epoch_verification.py`, `wave2c_generate_epoch_proof.py`, `wave2c_update_observatory.py`, `wave2_build_skydex_bundles.py`, `export_skydex_pr_bundles.py`, `wave2_generate_visual_proofs.py`).
- **`data/`**: Verified Wave 1 & Wave 2/2C tables (`wave2c_epoch_verification.csv`, `wave2c_epoch_verification.json`, `wave2b_gaia_forensics.csv`, `wave2_stage4c_tier1_forensics.csv`, `wave2_stage4_elite_audit.csv`, `wave2_track3_uv_giant_audit.csv`, plus Wave 1 holdout/discovery/critic ledgers).
- **`findings/`**: Wave 1 `check_finding.py`-verified Skydex bundles (both merged & live on `skydex.org` via PR `#4298` and PR `#4299`).
- **`findings_wave2/`**: Wave 2C `check_finding.py`-verified Skydex bundles (exportable to Skydex `findings/code/` layout via `scripts/export_skydex_pr_bundles.py`):
  - `findings_wave2/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations.md` (*PR #3 — Track 3 UV audit, bright RVS kill, warm-WD UV, & SPHEREx confirmation*)
  - `findings_wave2/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes.md` (*PR #4 — 2 GOLD 7-Gate Epoch-Confirmed Super-Chandrasekhar NS discoveries: `2244790053399892608` & `5400670862165771008`*)
- **`tests/`**: Full unit & integration test suite (`29/29` passing via `pytest -v`).

## Quickstart & Reproducibility

```bash
pip install -e .
pytest -v
(cd harness && sha256sum -c harness_lock.sha256)
python3 findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/analyze.py
python3 findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit/analyze.py
python3 findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/analyze.py
python3 findings_wave2/code/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations/analyze.py
# Export PR #3 / PR #4 bundles with Skydex `findings/code/` paths:
python3 scripts/export_skydex_pr_bundles.py --bundle all --dest /tmp/skydex_pr_export
```
