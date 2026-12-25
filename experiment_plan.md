# Experiment & Architecture Plan: `nihan-mass-lab` Dormant Compact-Object Discovery Engine

## 1. Goal

The objective of `nihan-mass-lab` is to build and autonomously optimize a falsification-first astrophysics discovery pipeline that identifies dormant stellar-mass black holes ($M_2 > 3.0\,M_\odot$) and neutron stars ($M_2 > 1.2\,M_\odot$) in wide binary orbits by cross-fusing **ESA Gaia DR4** astrometry and radial velocities with **NASA IRSA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\text{m}$) forced spectrophotometry. Rather than relying exclusively on precomputed Gaia Non-Single-Star (NSS) orbit catalogs—which suffer incompleteness at high eccentricities ($e > 0.55$) and long periods ($P > 1{,}000\text{ d}$)—or accepting dark-mass solutions at face value without infrared spectral vetting, we pair a two-channel astrometric orbit solver with a quantitative multi-wavelength infrared excess veto ($\Delta\text{BIC}_{\text{IR}}$) that rules out faint M-dwarf companions, unresolved inner main-sequence binaries in hierarchical triples, and scan-angle aliasing artifacts.

Because this work combines a standalone production repository (to be synchronized to GitHub) with an evolutionary algorithm-discovery loop, we structure the project as a **hybrid architecture**: a locked benchmark harness built exclusively from live Gaia DR4 and SPHEREx DR1 observations split **60% optimization / 40% sealed holdout**, coupled to a Computational Discovery evolutionary search (~24-hour long run) over the core astrometric periodogram, Bayesian orbit refitter, and composite spectral-veto scoring logic, with winning algorithms promoted back into the production codebase for full-sky discovery and independent critic falsification.

---

## 2. Data

All data sources and endpoint schemas were verified live prior to drafting this plan:

- **ESA Gaia DR4 (`https://gea.esac.esa.int/tap-server/tap/sync` and DataLink `/data-server/data`):**
  - `gaiadr4.bh_two_body_orbit` (126 rows, 75 columns): Gaia DR4's curated black-hole binary validation table containing **26 confirmed black holes** (`confidence_level = 1`, `Gaia-BH1` through `Gaia-BH26`), **29 unrefuted candidates** (`confidence_level = 2`), and **71 refuted impostors** (`confidence_level = 3`) tagged with explicit physical failure modes (`bad bootstrap`: 41, `inconsistent with RV`: 16, `eclipsing`: 5, `no astrometric signal`: 3, `too large scan angle signal`: 3, `luminous companion`: 1, `implausibly large eccentricity`: 1, `refuted in literature`: 1).
  - `gaiadr4.nss_masses` (4,323,300 rows) joined with `gaiadr4.nss_two_body_orbit` (5,901,111 rows): Yields **584** dark-companion candidates with $M_2 \ge 3.0\,M_\odot$ and `fluxratio IS NULL OR fluxratio < 0.05`, and **16,092** neutron-star-mass candidates ($1.2 \le M_2 < 3.0\,M_\odot$) under the same flux-ratio gate.
  - `gaiadr4.gaia_source` (2.00 billion rows) and `gaiadr4.spurious_signal` (1.98 billion rows): Supply `ruwe`, `astrometric_excess_noise`, `blended`, `ipd_frac_multi_peak`, `fraction_double_lined`, and scan-angle artifact metrics (`astro_scanangle_sig35`, `astro_scanangle_red_chi2`, `astro_scanangle_f2`).
  - **Gaia DR4 Epoch Astrometry (DataLink `RETRIEVAL_TYPE=EPOCH_ASTROMETRY&FORMAT=votable`):** Verified live on `Gaia-BH1` (`source_id = 4373465352415301632`), returning 67 transits over a $1{,}848.52\text{-day}$ ($60.7\text{-month}$) baseline (`obs_time_tcb` in nanoseconds) with 33 columns. Crucially, `obs_time_tcb`, `scan_pos_angle`, `centroid_pos_al`, `centroid_pos_error_al`, and `used_by_agis_al` are **10-element per-CCD arrays** per transit, whereas `obs_time_bary_corr` is the barycentric Roemer time correction (nanoseconds), `parallax_factor_al` is scalar per transit, and `multipeak`/`blended` are boolean transit flags.
- **NASA IRSA SPHEREx DR1 (`https://irsa.ipac.caltech.edu/SIA?COLLECTION=spherex_dr1` + IBE 30-arcsec cutouts):**
  - Querying `Gaia-BH1` returned **236 spectral frames** across all six linear-variable-filter detectors (`SPHEREx-D1` through `SPHEREx-D6`, spanning $0.7455\text{--}5.0096\,\mu\text{m}$).
  - Live `30 arcsec × 30 arcsec` FITS cutouts (`?center=ra,dec&size=30arcsec`, 4.0 MB MEF per frame) contain `IMAGE` ($5\times 5$ pixels, `MJy / sr`, TAN-SIP WCS), `FLAGS` (`int32` bitmask), `VARIANCE`, `ZODI` (already subtracted from `IMAGE`, $0.149\text{ MJy/sr}$ background level in test frame), `EPSF` (451 spatially/spectrally binned $33\times 33$ empirical PSFs), and `WCS-WAVE` (2D lookup table mapping active detector pixel coordinates via WCS `A` to central wavelength $\lambda$ and bandwidth $\Delta\lambda$ in $\mu\text{m}$).
- **Multi-Wavelength Cross-Check Archives:** IRSA 2MASS `fp_psc` (verified live at `Gaia-BH1`: $J=12.244\pm0.027$, $H=11.895\pm0.024$, $K_s=11.780\pm0.024$), AllWISE `allwise_p3as_psd`, and VizieR/MAST/SIMBAD (`tap/sync` endpoints with explicit retry/backoff).

---

## 3. What the Data Tells Us

![Figure 1: Gaia DR4 black-hole two-body orbit catalog landscape across orbital period, companion mass, solution significance, and scan-angle spurious signal](assets/eda_bh_benchmark_landscape.png)

**Figure 1 (`eda_bh_benchmark_landscape.png`)** compares all 126 systems in `gaiadr4.bh_two_body_orbit` (summarized in `data/gaia_dr4_bh_cohort_summary.csv`). Confirmed black holes (`confidence_level = 1`, $n=26$) have median $P = 1{,}305.1\text{ d}$, $e = 0.43$, $M_2 = 9.03\,M_\odot$, and high NSS solution significance (median $46.9$), whereas refuted impostors (`confidence_level = 3`, $n=71$) cluster at short periods (median $P = 90.1\text{ d}$), lower significance (median $8.5$), and elevated scan-angle spurious-signal amplitudes (`astro_scanangle_sig35` up to $17.5$). However, several refuted impostors overlap confirmed systems in $P$ and $M_2$, proving that summary orbital parameters alone are insufficient and driving our inclusion of raw epoch-level jackknife stability, scan-angle residuals, and IR SED checks.

![Figure 2: Gaia DR4 Channel B top-500 dark-mass pool composition by solution type and goodness-of-fit vs. scan-angle spurious signal](assets/eda_channel_b_impostor_contamination.png)

**Figure 2 (`eda_channel_b_impostor_contamination.png`)** reveals a critical hazard in naive Channel B screening of `gaiadr4.nss_masses` ($M_2 \ge 1.2\,M_\odot$ with `fluxratio IS NULL OR < 0.05`). Among the top 500 candidates by $M_2$, **242 lack a measured flux ratio** (`fluxratio IS NULL`), allowing **192 non-astrometric or contaminated solutions** (`SB1`: 81, `EclipsingSpectroSB1`: 51, `EclipsingBinary`: 36, `SB2`: 12, `OrbitalPoorlyConstrained`: 9, `EclipsingSpectroSB2`: 3) to enter the pool—many with catastrophic `gof` ($>10\text{--}57$) or high `astro_scanangle_sig35`. Crucially, however, Figure 1 also shows **3 of 26 confirmed `confidence_level = 1` black holes** sitting at `astro_scanangle_sig35 = 8.4–9.7` with high NSS significance ($\sim 30\text{--}110$), because genuine large-amplitude orbital motion induces scan-angle correlation in single-star residuals prior to orbit subtraction. This drives two calibrated rules:
1. Keep `astro_scanangle_sig35` and `gof` as **continuous features** rather than applying a blind `astro_scanangle_sig35 < 6.0` cut; apply only a conservative pre-veto when `astro_scanangle_sig35 > 12.0 AND significance < 25` alongside explicit $\cos 2\psi, \sin 2\psi, \cos 3\psi, \sin 3\psi$ scan-angle harmonic fitting inside the orbit solver.
2. Relax the Stage 1 Channel B hard pre-gate to `gof < 10.0` while enforcing hard `solution_type` exclusion of `EclipsingBinary`, `SB2`, `EclipsingSpectroSB2`, and `OrbitalPoorlyConstrained`.

![Figure 3: Live Gaia DR4 epoch astrometry for Gaia BH1 showing 67 transits over 1,848.52 days and scan-angle parallax geometry](assets/eda_bh1_epoch_astrometry_residuals.png)

**Figure 3 (`eda_bh1_epoch_astrometry_residuals.png`)** confirms live Gaia DR4 epoch-astrometry parsing on `Gaia-BH1` across 67 transits ($1{,}848.52\text{ days} = 60.7\text{ months}$ in `obs_time_tcb`). Because each transit packs 10 CCD along-scan centroid measurements (`centroid_pos_al`) and uncertainties (`centroid_pos_error_al`), fitting at the individual-CCD level (respecting `used_by_agis_al`, `multipeak`, and `blended`) preserves ~10× more degrees of freedom than transit-averaged positions while exposing CCD-level outliers and scan-angle systematics.

![Figure 4: Live NASA IRSA SPHEREx DR1 cutout spectrophotometry across detectors D1 through D6 for Gaia BH1](assets/eda_bh1_spherex_dr1_sed.png)

**Figure 4 (`eda_bh1_spherex_dr1_sed.png`)** shows 12 sample SPHEREx DR1 frames (2 per detector `SPHEREx-D1` to `D6`) extracted directly from `30 arcsec × 30 arcsec` cutouts centered on `Gaia-BH1`. Surface brightness transitions cleanly from $7.66 \pm 0.10\text{ MJy/sr}$ at $0.769\,\mu\text{m}$ through $10.20 \pm 0.11\text{ MJy/sr}$ at $1.245\,\mu\text{m}$ down along the Rayleigh–Jeans tail to $1.62 \pm 0.09\text{ MJy/sr}$ at $4.519\,\mu\text{m}$ ($\text{SNR} \approx 18\text{--}94$ per single exposure). Notice that pixel `FLAGS` carries bit $2^{21}$ (`2097152`, informational processing/zodi flag) on valid science pixels; therefore, our SPHEREx extractor will mask only fatal detector bits (dead/hot/saturated/cosmic-ray) after inspecting the full bitmask dictionary, and will use the embedded `EPSF` HDU for optimal PSF-weighted point-source flux extraction in $\text{mJy}$ rather than raw central-pixel surface brightness.

---

## 4. Prior Work and Known Approaches

Published Gaia compact-object searches demonstrate both the promise and the pitfalls of astrometric discovery:

- **Summary-catalog triage and AMRF:** Shahaf et al. (2019) introduced the Astrometric Mass-Ratio Function (AMRF) to separate main-sequence binaries, hierarchical triples, and dark compact companions in Gaia astrometric orbits [cite: 10(44)]. Andrews, Taggart, & Foley (2022) selected 24 Gaia DR3 NS/BH candidates after removing giants and applying strict quality cuts, highlighting eccentricities typically $>0.4$ and multi-year periods while warning that UV/optical/IR and X-ray follow-up is essential to exclude non-degenerate impostors [cite: 6(30,32,33,38)]. El-Badry et al. (2024) isolated 21 wide-orbit neutron star candidates around $0.7\text{--}1.3\,M_\odot$ solar-type stars in the period–photocenter-size plane [cite: 7(31,42)].
- **Forward modeling vs. orbital biases:** Müller-Horn et al. (2026) jointly forward-modeled Gaia DR3 summary diagnostics (`ruwe`, RV scatter) to recover `Gaia-BH2` ($P \approx 1{,}277\text{ d}$, $M_2 \approx 9\,M_\odot$) and `Gaia-BH3` [cite: 8(34,37,39)]. However, Holl et al. (2022, 2023) showed that Gaia astrometric orbit fitting requires 13 parameters (5 single-source astrometric terms, 7 Keplerian parameters using 4 linear Thiele–Innes constants solved via QR decomposition, plus 1 nonlinear jitter $\sigma_{\text{jit}}$), and that blindly fitting stochastic sources produces spurious orbits aliased to Gaia scanning-law periods [cite: 13(48), 14(50,57)]. Makarov (2025) and An et al. (2025) further established that transforming Thiele–Innes estimates to Campbell inclination introduces severe face-on bias unless sampled via direct MCMC/Monte Carlo propagation or joint RV–astrometry likelihoods [cite: 12(47,53,55), 11(61)].
- **Triple-star impostors:** Generozov & Perets (2023) and Nagarajan et al. (2023) showed how inner binaries and hierarchical triples dynamically mimic or complicate wide-orbit BH architectures [cite: 2(11), 3(13,24)].

**Sandbox feasibility:** Full 12-parameter linear Thiele–Innes QR periodogram scans (`numpy`/`numba`), vectorized Keplerian MCMC (`scipy`/`emcee`), and cached SPHEREx DR1 + 2MASS + AllWISE composite blackbody/stellar SED $\Delta\text{BIC}_{\text{IR}}$ fitting run comfortably on 8 CPU cores / 32 GB RAM once real Gaia DR4 + SPHEREx DR1 benchmark records are pre-fetched and staged.

---

## 5. How Candidates Will Be Scored

To make evolutionary algorithm discovery quantitative, leakage-free, and aligned with astronomical falsification, we lock a real-data benchmark suite (`harness/benchmark_catalog.parquet`) constructed from live ESA Gaia DR4 and NASA IRSA SPHEREx DR1 data:

1. **Benchmark Composition (~146–150 real-data systems; `confidence_level = 2` strictly excluded):**
   - **Real Confirmed Dark Companions ($\ge 26$ positives):** All 26 `confidence_level = 1` confirmed BH systems from `gaiadr4.bh_two_body_orbit` (plus published DR3/DR4 NS benchmarks cross-matched in `gaiadr4.nss_two_body_orbit`), with live `EPOCH_ASTROMETRY` and SPHEREx DR1 spectral cutouts cached locally. The **29 unrefuted `confidence_level = 2` candidates** are strictly excluded from the benchmark (zero leakage) and reserved for Priority Discovery Channel 0.
   - **Real Single-Star Synthetic Injections (60 positives):** 60 clean Gaia DR4 single stars (`ruwe < 1.1`, `astro_scanangle_sig35 < 3`, matching $G \in [11, 16]$) with real `EPOCH_ASTROMETRY` timestamps/scan angles and real SPHEREx DR1 SEDs, into whose real residuals we inject eccentric/long-period dark-companion astrometric orbits ($P \in [1000, 3500]\text{ d}$, $e \in [0.55, 0.95]$, $M_2 \in [1.4, 15.0]\,M_\odot$, verified by `harness/injection_suite.py`).
   - **Real Adversarial Impostors (60+ negatives):** Drawn directly from `gaiadr4.bh_two_body_orbit` `confidence_level = 3` refuted systems (bad bootstrap, inconsistent with RV, eclipsing, too large scan-angle signal, luminous companion), `nss_multiple_orbits` triples, and high-`astro_scanangle_sig35` / `EclipsingBinary` / `SB2` systems in `gaiadr4.nss_masses`—all carrying their real Gaia DR4 epoch astrometry and real SPHEREx DR1 SEDs.
2. **Strict 60 / 40 Stratified Split, Leakage Boundary & Subclass Reporting:**
   - **60% Optimization Split (stratified by source class: confirmed BH/NS, eccentric injection, scan-angle/bootstrap/luminous impostor):** Used inside Computational Discovery so evolving candidate code scores only on optimization-split inputs, while ground-truth labels are loaded exclusively in the post-prediction scoring stage.
   - **40% Sealed Holdout Split:** Never exposed to the evolutionary search loop; evaluated once on the final promoted solution (and baseline) to verify generalization and report performance **both overall and separately** across (a) Real Confirmed BH/NS systems, (b) Real-Star Eccentric Injections, and (c) Real Refuted Impostors.
3. **Primary Scalar Metric & Trivial Baseline:**
   - Candidates output a calibrated dark-companion confidence score $s_i \in [0, 1]$ plus inferred orbital period $\hat{P}_i$, eccentricity $\hat{e}_i$, companion mass $\hat{M}_{2,i}$, and infrared veto $\Delta\text{BIC}_{\text{IR}, i}$ for every benchmark source.
   - **Primary Metric (to maximize):**
     $$\mathcal{S} = 0.50\,\text{PR-AUC}(y, s) + 0.35\,F_{0.5}(y, \hat{y}_{0.5}) + 0.15\,\text{Recovery}_{| \hat{P}-P |/P < 0.15,\, |\hat{M}_2 - M_2|/M_2 < 0.25} - 0.50\,\text{FPR}_{\text{impostor}}$$
     where $F_{0.5}$ weights precision $4\times$ higher than recall (penalizing false discoveries), $\text{Recovery}$ rewards accurate physical mass and period reconstruction on true positives, and $\text{FPR}_{\text{impostor}}$ heavily penalizes any luminous, triple, or scan-angle impostor passing the selection threshold.
   - **Trivial Baseline Score:** Constant all-zero / majority-class predictions yield $\text{PR-AUC} \approx 0.59$ (positive base rate), $F_{0.5} = 0.0$, $\text{Recovery} = 0.0$, giving $\mathcal{S}_{\text{trivial}} \approx 0.295$. Output validators will reject non-finite values, constant scores ($\text{std} < 10^{-4}$), or missing physical estimates.

---

## 6. Starting Solution

The starting baseline will run cleanly in under 2 minutes on CPU:

1. **Stage A (Fast Linear Thiele–Innes Scan):** Pre-filter on Gaia DR4 flags (`gof < 5`, `astro_scanangle_sig35 < 6`, `blended == False`, `multipeak == False`), flatten the 10-CCD `EPOCH_ASTROMETRY` arrays to transit-weighted AL measurements, and run a 2D period–eccentricity grid solving the 5 astrometric + 4 linear Thiele–Innes parameters $(A, B, F, G)$ via QR decomposition (`numpy.linalg.qr`) with a fixed $\sigma_{\text{jit}}$.
2. **Stage B (Physical Parameter Inversion & Simple IR Veto):** Convert top-period Thiele–Innes solutions to Campbell elements $(a_0, i, \omega, \Omega)$, compute the astrometric mass function $f(M_2)$ and $M_2$ from primary mass $M_1$, and evaluate a simple 2-component blackbody SED fit ($\mathcal{H}_0$: single star $T_{\text{eff},1}$ vs. $\mathcal{H}_1$: $F_1 + F_2(T_{\text{eff},2}, R_2)$) on SPHEREx DR1 + 2MASS photometry to compute $\Delta\text{BIC}_{\text{IR}}$.
3. **Stage C (Baseline Score Calibration):** Combine $\Delta\chi^2_{\text{orbit}}$, leave-one-transit-out stability, and $\Delta\text{BIC}_{\text{IR}}$ into a calibrated probability $s_i$ using logistic regression fit strictly on the 60% optimization split.

---

## 7. Where We Expect Improvements

Based on the exploratory diagnostics and literature, we expect evolutionary search to substantially improve the baseline along five axes:

1. **CCD-Level vs. Transit-Averaged Likelihood & Jitter Estimation:** Using all 10 CCDs per transit with per-CCD `centroid_pos_error_al`, `ipd_error_al`, and a fitted $\sigma_{\text{jit}}$ term rather than transit medians, plus explicit downweighting of high-`multipeak` transits.
2. **Joint Scan-Angle Null Hypothesis & Alias Suppression:** Explicitly fitting a scanning-law harmonic model ($\cos 2\psi, \sin 2\psi, \cos 3\psi, \sin 3\psi$) against the Keplerian signal to reject `spurious_signal` impostors at Gaia precession/scan periods.
3. **Nonlinear Campbell Refinement & Multimodal Sampling:** Refining the top 3 periodogram peaks with `scipy.optimize.least_squares` / Laplace or ensemble MCMC over $(P, e, T_p, \cos i, \omega, \Omega, a_0, \sigma_{\text{jit}})$ to eliminate the Thiele–Innes face-on inclination bias.
4. **PSF-Weighted SPHEREx Extraction & Twin-Inner-Binary $\mathcal{H}_1$ Veto:** Replacing simple aperture fluxes with `EPSF`-weighted forced photometry and testing both a single luminous secondary ($M_2$) and an equal-mass twin inner binary ($M_2/2 + M_2/2$) across GALEX + Gaia + SPHEREx DR1 + 2MASS + AllWISE.
5. **Jackknife & Cross-Validation Stability Features:** Integrating leave-one-transit-out period/mass drift directly into the falsification penalty so single-outlier-driven orbits (`bad bootstrap`) are automatically suppressed.

---

## 8. Risks and Open Questions

- **ESA Gaia Archive Rate Limiting & Timeouts:** Live probes showed occasional `HTTP 503` responses on Gaia TAP and `49 s` latency on individual `EPOCH_ASTROMETRY` DataLink fetches. *Mitigation:* Build a resumable, cached DataLink/TAP fetcher with exponential backoff and parallel chunking (`parallel-compute` or bounded worker pools) so all benchmark data is cached locally in Parquet/NPZ before any CD run starts.
- **SPHEREx `FLAGS` Bitmask Semantics:** Valid pixels in `Gaia-BH1` carry bit `2097152` ($2^{21}$). *Mitigation:* Parse the exact SPHEREx DR1 bitmask specification from FITS headers/IRSA docs before filtering so we never drop good frames while still rejecting saturated, hot, or cosmic-ray pixels.
- **Small Confirmed Positive Count ($n=26$ in `bh_two_body_orbit`):** Real confirmed BHs are rare ($n=26$, or $15/11$ across a 60/40 split), which makes the 60 real-star synthetic eccentric injections essential for statistical power—while requiring separate reporting of real-only vs. injection recovery on the 40% holdout.
- **GitHub Token Security & Repo Target:** The previously shared token in chat must be revoked and rotated into Workbench **Settings → Credentials → GitHub**, and the exact GitHub repository URL/owner confirmed before remote push/automation begins.

---

## 9. Next Steps

1. **Await User Approval & Credential Setup:** Confirm this `experiment_plan.md` (including the 60/40 split, scalar metric $\mathcal{S}$, and hybrid standalone + ~24h CD architecture), confirm the target GitHub repository URL, and store a freshly rotated GitHub token in **Settings → Credentials → GitHub**.
2. **Build & Lock the Benchmark + Repo Scaffold (Step 0):** Create the standalone repository layout (`src/`, `harness/`, `scripts/`, `dashboard/`, `tests/`), implement `harness/injection_suite.py` and the live ESA Gaia DR4 + NASA IRSA SPHEREx DR1 fetcher, populate and lock `harness/benchmark_catalog.parquet` (60/40 split), and verify all baseline data tests pass.
3. **Run Data Science Analysis & Build Validated CD Starter Notebook:** Perform automated EDA on the full benchmark dataset, build and smoke-test the three-section CD starter notebook on the 60% optimization split, and share the baseline score for launch sign-off (~24h long run).
4. **Promote Evolved Code, Run Full-Sky Discovery Sweep & Critic Falsification:** Integrate winning evolved modules into `src/`, run the 2-channel full-sky Gaia DR4 + SPHEREx DR1 sweep using parallel compute, run the 15-neighbor & jackknife Critic pass, build interactive Dynamic Visualization dashboards (`dashboard/`), and push verified, reproducible commits to GitHub.

## References
<!-- citation_style: ieee; numbering: sequential -->

[1] S. Shahaf, T. Mazeh, S. Faigler, and B. Holl, [**Triage of Astrometric Binaries - how to find triple systems and dormant black-hole secondaries in the Gaia orbits**](https://doi.org/10.48550/arxiv.1905.08542), *Monthly Notices of the Royal Astronomical Society*, 2019. 10.48550/arxiv.1905.08542

[2] J. J. Andrews, K. Taggart, and R. J. Foley, [**A Sample of Neutron Star and Black Hole Binaries Detected through Gaia DR3 Astrometry**](https://doi.org/10.48550/arxiv.2207.00680), *arXiv*, 2022. 10.48550/arxiv.2207.00680

[3] K. El-Badry et al., [**A population of neutron star candidates in wide orbits from Gaia astrometry**](https://doi.org/10.33232/001c.121261), 2024. 10.33232/001c.121261

[4] J. Müller-Horn et al., [**Dormant black hole candidates from Gaia DR3 summary diagnostics**](https://doi.org/10.1051/0004-6361/202557587), 2026. 10.1051/0004-6361/202557587

[5] B. Holl et al., [**GaiaData Release 3**](https://doi.org/10.1051/0004-6361/202244161), 2023. 10.1051/0004-6361/202244161

[6] B. Holl et al., [**Gaia DR3 astrometric orbit determination with Markov Chain Monte Carlo and Genetic Algorithms. Systems with stellar, substellar, and planetary mass companions**](https://doi.org/10.48550/arxiv.2206.05439), 2022. 10.48550/arxiv.2206.05439

[7] В. В. Макаров, [**Orbital Inclination of Astrometric Binaries and the Dearth of Face-on Orbits in Gaia DR3 Solutions**](https://doi.org/10.3847/2041-8213/adb840), 2025. 10.3847/2041-8213/adb840

[8] Q. An, T. D. Brandt, G. M. Brandt, and A. Venner, [**Orbits and Masses for 156 Companions from Combined Astrometry and Radial Velocities, and A Validation of Gaia Non-Single Star Solutions**](https://doi.org/10.48550/arxiv.2508.08374), 2025. 10.48550/arxiv.2508.08374

[9] A. Generozov and H. B. Perets, [**A Triple Scenario for the Formation of Wide Black Hole Binaries Such As Gaia BH1**](https://doi.org/10.48550/arxiv.2312.03066), 2023. 10.48550/arxiv.2312.03066

[10] P. Nagarajan et al., [**ESPRESSO observations of Gaia BH1: high-precision orbital constraints and no evidence for an inner binary**](https://doi.org/10.48550/arxiv.2312.05313), 2023. 10.48550/arxiv.2312.05313
