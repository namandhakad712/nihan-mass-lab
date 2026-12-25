# PROGRAM.md — `nihan-mass-lab` Autonomous Discovery Directive

1. **Frozen Benchmark Integrity (`harness/`):**
   - `harness/benchmark_catalog.parquet`, `harness/benchmark_epochs.npz`, `harness/benchmark_seds.parquet`, `harness/injection_suite.py`, and `harness/evaluate.py` are locked by `harness/harness_lock.sha256`.
   - Zero leakage: `gaiadr4.bh_two_body_orbit` `confidence_level = 2` (29 unrefuted candidates) are strictly excluded from `harness/`.
   - Strict 60/40 stratified split: evolutionary optimization sees ONLY the 60% optimization split; the 40% sealed holdout is evaluated once after optimization concludes, reported both overall and separately across (a) Real Confirmed BHs, (b) Real-Star Eccentric Injections, and (c) Real Refuted/Contaminated Impostors.

2. **Mandatory Data-Driven Calibration Rules:**
   - Do NOT apply a hard `astro_scanangle_sig35 < 6.0` pre-gate (3 of 26 confirmed `confidence_level = 1` BHs lie at `8.4–9.7`). Keep `astro_scanangle_sig35` and `gof` as continuous features, applying a conservative pre-veto only at `astro_scanangle_sig35 > 12.0 AND significance < 25` alongside explicit $\cos 2\psi, \sin 2\psi, \cos 3\psi, \sin 3\psi$ scan-angle harmonic fitting in the orbit solver.
   - Channel B pre-gate: `gof < 10.0` while excluding `EclipsingBinary`, `SB2`, `EclipsingSpectroSB2`, and `OrbitalPoorlyConstrained`.
   - SPHEREx DR1 `FLAGS`: mask ONLY fatal detector/artifact bits (`TRANSIENT`, `OVERFLOW`, `SUR_ERROR`, `NONFUNC`, `MISSING_DATA`, `HOT`, `COLD`, `NONLINEAR`, `PERSIST`, `OUTLIER`, `CROSSTALK`, `GHOST`, `GHOST_FPA`, `GHOST_EXT`, `STREAK`, `BLOOM`, `HALO`); NEVER mask informational bit $2^{21}$ (`2097152 = SOURCE`).

3. **Three-Channel Discovery & Honest Negative-Result Clause:**
   - **Channel 0:** All 29 `gaiadr4.bh_two_body_orbit` `confidence_level = 2` unrefuted candidates.
   - **Channel A:** DPAC-missed high-RUWE / high-eccentricity ($e \in [0.55, 0.95]$) / long-period ($P \in [1000, 3500]\text{ d}$) stars absent from `gaiadr4.nss_two_body_orbit`.
   - **Channel B:** Filtered `gaiadr4.nss_masses` dark-mass candidates ($M_2 \ge 1.2\,M_\odot$).
   - **Honest Negative Result:** Never lower thresholds (`Delta BIC_IR > +10`, jackknife stability, 15 neighbor controls, cutout inspection, SIMBAD/VSX/arXiv/Skydex dedup) to force a false discovery.
