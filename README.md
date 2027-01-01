# `nihan-mass-lab` (`v3.1-final`)

**Complete-Sky ESA Gaia DR4 + NASA SPHEREx DR1 Falsification Audit of Dormant Compact-Object Binaries, 7-Gate Epoch MCMC Validation, and 2027 Spectroscopic Ephemerides**

- **Author:** Naman Dhakad · Independent Researcher, India · ORCID [`0009-0006-8490-6169`](https://orcid.org/0009-0006-8490-6169)
- **Interactive Observatory:** [namandhakad712.github.io/nihan-mass-lab](https://namandhakad712.github.io/nihan-mass-lab/)
- **Zenodo Archive:** [doi:10.5281/zenodo.25803370](https://doi.org/10.5281/zenodo.25803370)
- **RNAAS Submission Package:** [`paper/rnaas_submission/`](paper/rnaas_submission/) ([`ms.pdf`](paper/rnaas_submission/ms.pdf), [`paper/rnaas_mass_lab_upload.tar.gz`](paper/rnaas_mass_lab_upload.tar.gz))
- **Harness Integrity:** `harness/harness_lock.sha256` (`5/5 OK`, immutable zero-leakage 60/40 split)

---

## 1. Scientific Overview

`nihan-mass-lab` is a falsification-first astrometric and multi-wavelength verification pipeline for identifying dormant stellar-mass black holes and neutron stars in wide binary orbits. The workflow cross-fuses live **ESA Gaia DR4** DataLink `EPOCH_ASTROMETRY`, `EPOCH_PHOTOMETRY`, and RVS products with **NASA IRSA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\mathrm{m}$), **GALEX AIS**, **SkyMapper DR4**, **2MASS**, **AllWISE**, **MAST TESS**, and **eROSITA eRASS1** archival measurements.

Joining live Gaia DR4 `nss_masses` to `nss_two_body_orbit` selects 24,876 orbits with $M_2 \ge 1.40\,M_\odot$, narrowing to 5,839 ($M_1 \le 1.25\,M_\odot$), 2,917 ($M_G > 3.2$), 530 ($\mathrm{fluxratio} < 0.05$ or `NULL`), and **487 clean main-sequence binaries** ($\mathrm{gof} < 5.0$). All 487/487 systems—plus 29 `gaiadr4.bh_two_body_orbit` `confidence_level = 2` (CL2) black-hole candidates, 100 evolved giants, 32 bright early-F systems ($1.25 < M_1 \le 1.45\,M_\odot$), and 276 intermediate-flux-ratio systems ($0.05 \le \mathrm{fluxratio} < 0.30$)—were audited under a pre-registered seven-gate protocol.

---

## 2. Locked 60/40 Benchmark Validation

Before sweeping Gaia DR4, a 162-binary labeled benchmark combining confirmed Gaia DR4 black holes (`cl1`), synthetic eccentric orbits injected onto real Gaia single stars, and real luminous/spurious impostors was frozen under `harness/harness_lock.sha256` and split into a 60% optimization set ($n = 97$) and a sealed 40% holdout set ($n = 65$; 28 positives, 37 impostors) evaluated strictly once after tuning froze. The composite benchmark metric is $S = 0.50\,\mathrm{PR\text{-}AUC} + 0.35\,F_{0.5} + 0.15\,\mathrm{Rec} - 0.50\,\mathrm{FPR}$ (with $\mathrm{Rec}$ requiring $|\Delta P|/P < 0.15$ and $|\Delta M_2|/M_2 < 0.25$).

| Detector Stage | 60% Opt $S$ | Sealed 40% Holdout $S$ | Holdout PR-AUC | Holdout $F_{0.5}$ | Holdout Recall | Holdout Impostor FPR | CPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0` Starter Baseline | `0.6537` | `0.7091` | `0.8588` | `0.7204` | `0.7857` | `0.3243` (`12/37`) | `48.2 s` |
| `v1_cand332` (349-Eval Search) | `0.8430` | `0.9412` | `0.9801` | `0.9496` | `0.9286` | `0.0270` (`1/37`) | `8.4 s` |
| **`v2_physics_clean` (Final)** | **`0.8664`** | **`0.9851`** | **`0.9860`** | **`0.9926`** | **`0.9643`** | **`0.0000` (`0/37`; 95% UL $\lesssim 8\%$)** | **`6.0 s`** |

---

## 3. Seven-Gate Verification Protocol & Pre-Registered Mass Tiers

1. **Gate 1 — Live Epoch-Astrometry MCMC:** 4-chain collapsed block-Gibbs Campbell MCMC ($\hat{R}_{\max} < 1.05$) fit directly to live Gaia DR4 DataLink `EPOCH_ASTROMETRY` under a flat Thiele–Innes prior searching locally around the Gaia DR4 orbital period, with a uniform $+0.0575\,\mathrm{mas}$ parallax zero-point stress test (benchmarked against Lindegren et al. 2021 and El-Badry et al. 2026) and $\pm 7\%$ primary-mass systematic propagation via $M_2^3/(M_1+M_2)^2 = f_M$. Pre-registered GOLD thresholds: **Sub-Chandrasekhar (`W1`)** $M_{2,p05,\mathrm{comb}} \ge 1.15\,M_\odot$; **Super-Chandrasekhar (`W2C/W3`)** $M_{2,p05,\mathrm{comb}} \ge 1.40\,M_\odot$.
2. **Gate 2 — Stability Audits:** 20-fold jackknife removing 5% transit blocks (LOTO), 200-draw bootstrap, and split-half checks requiring $\max \Delta M_2 \le 25\%$.
3. **Gate 3 — Matched Field Controls:** 15 local $G$/color-matched Gaia DR4 single-star controls requiring $\Delta\chi^2_{\mathrm{scan}} > 2\times\max\text{ control}$, where $\Delta\chi^2_{\mathrm{scan}}$ measures orbital improvement over a 5-parameter plus scan-angle harmonic null.
4. **Gate 4 — UV-to-MIR Dark-Companion SED:** Cardelli et al. (1989) Tobit SED modeling fusing GALEX, SkyMapper, Gaia, NASA SPHEREx DR1 (10–15% cross-calibration floor), 2MASS, and AllWISE under Schlegel et al. (1998) $E(B-V)$ ceilings ($\Delta\mathrm{BIC}_{\mathrm{UV+IR}} > +50$), testing single-star $\mathcal{H}_0$ against single main-sequence ($M_2$) and equal-mass twin inner-binary ($M_2/2 + M_2/2$) $\mathcal{H}_1$ templates.
5. **Gate 5 — Epoch Photometry:** Live Gaia DR4 `EPOCH_PHOTOMETRY` and MAST TESS vetting requiring zero eclipses.
6. **Gate 6 — Cutout & Neighbor Audit:** $36''$ optical imaging (Pan-STARRS / DESI / SkyMapper / DSS2) and $15''$ Gaia neighbor queries verifying zero astrometry-biasing blends.
7. **Gate 7 — Prior-Art Attribution & Deduplication:** Coordinate-cone and ID cross-matching against Gaia DR3 NSS, `gaiadr4.bh_two_body_orbit`, Skydex, and 2026 catalogs.

---

## 4. Epoch-Validated GOLD Sample & 2027 Spectroscopic Ephemerides

All four GOLD binaries returned **0 archival spectra across 20 public spectroscopic archives** within $5''$ (`data/wave3_archival_rv_hunt.csv`). Orbital RV ephemerides for calendar year 2027 were propagated across 2,800 posterior draws (`observing/ephemeris_2027.csv`, `observing/OBSERVING_PROPOSAL_BRIEF.md`).

| Gaia DR4 `source_id` | Tier & Prior-Art Credit | $G$ / $M_1$ (mag / $M_\odot$) | $M_2$ (stat / sys, $M_\odot$) | $M_{2,p05}$ (comb / iso, $M_\odot$) | $P$ (d) | $K_1$ (km s$^{-1}$) | 2027 Swing (km s$^{-1}$) | 15-Control Ratio | Prime 2027 Quadratures (UTC) & Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`2244790053399892608`** | W2C (ELG-6; Elghamry 2026, withdrawn) | 15.23 / 0.922 | $1.954^{+0.208/+0.053}_{-0.181/-0.054}$ | `1.646 / 1.599` | `67.43` | `35.5 ± 5.3` | `65.2` | `8.1×` (`372.71 / 45.99`) | Q+ May 24 ± 3.7 d, Q− Jun 27 ± 5.1 d, Q+ Jul 31 ± 3.7 d; pair ~1.4 d apart for 2.795 d TESS check |
| **`5400670862165771008`** | W2C (ELG-7; Elghamry 2026) | 16.31 / 0.759 | $1.797^{+0.272/+0.046}_{-0.238/-0.047}$ | `1.416 / 1.381` | `423.10` | `24.2 ± 2.5` | `45.7` | `55.2×` (`608.51 / 11.02`) | Q− Jun 17 ± 18 d (VLT/Magellan); orient slit $\mathrm{PA} = 90^\circ$ E–W to exclude $\Delta G = +3.26$ mag star $5.05''$ N |
| **`5923703183421288064`** | W1 (First-identified; 0 prior hits) | 13.84 / 0.807 | $1.225^{+0.011/+0.037}_{-0.012/-0.038}$ | `1.159 / —` | `1435.72` | `4.0 ± 0.4` | `4.5` | `27,174×` (`313373.5 / 11.53`) | Smooth ~3.0 km s$^{-1}$ monotonic ramp Feb–Sep 2027 (VLT ESPRESSO/UVES) |
| **`6012744383779376640`** | W1 (Stahl 2026, Zenodo 24910217) | 13.04 / 0.634 | $1.225^{+0.010/+0.034}_{-0.011/-0.035}$ | `1.165 / —` | `344.89` | `20.6 ± 0.2` | `41.2` | `6,437×` (`108913.8 / 16.92`) | Q− Apr 5 ± 2.1 d (VLT/Keck); GALEX AIS at 176 pc rules out hot ($>14{,}000$ K) ONe WD |

### Key Negative Findings, Prior-Art Audit & Caveats

- **Channel 0 CL2 Falsification (`26/29` Refuted):** Out of 29 Gaia DR4 `bh_two_body_orbit` `confidence_level = 2` candidates, 26 are refuted by SPHEREx/IR excess, eclipsing triples, LOTO/MCMC failure, or optical flux ratio; 2 luminous giants remain `SED_UNCONSTRAINED`; and 1 confirmed dark black hole (`Gaia-BHOI-059` / `2232326539342829056`) is blindly recovered at $8.56^{+0.48}_{-0.45}\,M_\odot$.
- **SPHEREx Photometric Veto Ceiling ($M_1 \le 1.15\,M_\odot$):** All 4 bright early-F systems ($M_1 = 1.35\text{--}1.44\,M_\odot$) entering SPHEREx SED vetting returned `SED_UNCONSTRAINED` ($\Delta\mathrm{BIC}_{\mathrm{IR}} \in [-0.99, +0.43]$), and 0/276 intermediate-flux-ratio systems passed dark-companion vetting. Against slightly evolved early-F primaries, optical twin-binary contrast is $\sim 5\text{--}8\%$ and $2\text{--}5\,\mu\mathrm{m}$ contrast falls below the 10–15% SPHEREx cross-calibration floor, requiring optical SB2 spectroscopy.
- **Prior-Art Refutations & Watchlist:** Applying the same 7-gate pipeline declined to promote ELG-8 (`5382685703794320768`, $\hat{R} = 1.16\text{--}1.43$), ELG-9 (`3715719801411960320`, LOTO 41.0%), ELG-29 (`5486406346493956096`, LOTO 27.72%, period-aliasing degeneracy / Mathur 2026 476 d alternative), and ELG-30 (`441882251351598336`, $P = 1024.48\,$d, LOTO 27.44%, retained on the Gaia DR5 watchlist). Mathur (2026, Zenodo `10.5281/zenodo.25157475`) noted that leaving period globally free removes $3\sigma$ Super-Chandrasekhar requirements across ELG objects; our local-prior epoch MCMC anchors the period tightly to live transits, making the 2027 quadratures a decisive spectroscopic test.
- **Isotropic $\cos i$ & Cool WD+WD Caveats:** Under post-hoc isotropic weighting $w_{\mathrm{iso}} = (a_0^3 \sin^2 i)^{-1}$, `2244790053399892608` remains Super-Chandrasekhar ($M_{2,p05,\mathrm{iso}} = 1.599\,M_\odot$), while `5400670862165771008` shifts to $M_{2,p05,\mathrm{iso}} = 1.381\,M_\odot$ under $+0.0575\,\mathrm{mas}$ (median $M_2 \approx 1.95\,M_\odot$, $M_{2,p05,\mathrm{iso}} \approx 1.50\,M_\odot$ at $+0.020\,\mathrm{mas}$). UV–MIR SEDs rule out luminous MS stars and hot ($>14{,}000\,$K) ONe WDs on nearby `6012744383779376640` (176 pc), whereas at $\sim 1\,$kpc GALEX AIS cannot exclude cool/ultramassive ONe WDs or a cool inner WD+WD pair.

---

## 5. Reproducibility

```bash
git clone https://github.com/namandhakad712/nihan-mass-lab.git
cd nihan-mass-lab
(cd harness && sha256sum -c harness_lock.sha256)   # Expected: 5/5 OK
pytest -v                                          # Expected: 29/29 PASSED
```

Standalone verification scripts reside in `findings/`, `findings_wave2/`, and `findings_wave3/`, and all high-DPI visual proof plates are served in `docs/assets/proofs/`.
