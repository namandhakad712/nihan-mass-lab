# Gaia DR4 + SPHEREx DR1 60% Optimization Benchmark & BH Cohort Audit

*(Archived from automated Data Science Analysis `1030690995970244609` on `data/benchmark_opt_summary.csv` and `data/gaia_dr4_bh_cohort_summary.csv`.)*

## Key Quantitative Takeaways

1. **Non-Monotonic `astro_scanangle_sig35` Confirmation (`cl1_bh` vs `real_impostor`):**
   - Confirmed `cl1_bh` systems ($n=16$) have **0/16 (0.0%)** at `astro_scanangle_sig35 == 0.0` (vs `8/54 = 14.8%` of `real_impostor`) and drop off in the upper tail (`>= 6.0`: `2/16 = 12.5%` vs `14/54 = 25.9%`, with `0/2` above `10.0`).
   - Across equal-count quintiles ($n=14$ per bin), `cl1_bh` purity follows a symmetric inverted-U: **14.3% -> 28.6% -> 28.6% -> 28.6% -> 14.3%**.
   - Pre-specified quadratic logistic regression yields negative curvature ($b_1 = +0.3762, b_2 = -0.4845$, peak at `5.382`, LRT $\chi^2 = 2.807, p = 0.0938$, permutation $p = 0.1380$).
   - The exploratory `[1.3, 6.0)` core captures `14/16 (87.5%)` of `cl1_bh` vs `32/54 (59.3%)` of `real_impostor` (unadjusted Fisher OR = `4.812`, $p = 0.0410$; permutation $p = 0.0733$).
   - Within `cl1_bh`, Spearman rank correlation with `m2_true` is $\rho = 0.762$ ($p = 6.05\times 10^{-4}$), yet the two heaviest BHs ($37.40\,M_\odot$ at `3.787` and $31.11\,M_\odot$ at `5.557`) sit in the mid-range rather than the `> 8` tail (`9.16` and `14.30 M_sun`).
   - Full DR4 cohort medians (`gaia_dr4_bh_cohort_summary.csv`) show the same non-monotonic pattern: CL1 = `4.66` -> CL2 = `3.16` -> CL3 = `4.49`, and within CL1, `AstroSpectroSB1` (med sig `144.6`) has lower `median_scanangle_sig35` (`3.70`) than `Orbital` (med sig `40.2`, `5.08`).

2. **Multi-Wavelength & Astrometric Separation (`cl1_bh` vs `real_impostor`):**
   - `max_edge_excess` strongly separates `cl1_bh` (med `1.410`) from `real_impostor` (med `0.200`): $\text{AUC} = 0.781$ [95% CI `0.643, 0.911`], Cliff's $\delta = +0.563$, $p = 7.36\times 10^{-4}$, BH-$q = 0.00809$ (vs `cl3` alone: $\text{AUC} = 0.742, \delta = +0.484, q = 0.0372$). However, it correlates with optical faintness `phot_g_mean_mag` ($\rho = +0.650$) and `med_err_mas` ($\rho = +0.526$); multivariable adjusted $\log(1+\text{edge})$ retains $\beta = +0.593 \pm 0.334$ ($p = 0.0754$), so it must be modeled jointly with magnitude rather than as a flat cut.
   - `blended_frac` is identically `0.0` in all 97 optimization rows; `multipeak_frac` is `0.0` in `95/97 (97.9%)` rows.
   - Pre-solver 22-feature `TierA_plus_engineered` Random Forest reaches 5x5 CV $\text{AUC} = 0.794 \pm 0.124$, LOO $\text{AUC} = 0.799$ (AP `0.634`); `Logit_L2` reaches `0.774 ± 0.161` on `cl1_bh` vs `cl3`.

3. **Synthetic Injection Domain Shift Warning:**
   - All 27 `synthetic_injection` rows sit in a `~5° x 4°` sky patch (`ra` $\in [277.71^\circ, 283.43^\circ]$, `dec` $\in [48.65^\circ, 52.72^\circ]$) and sit significantly lower than real `cl1_bh` on `astro_scanangle_sig35` ($\delta = +0.796, q = 0.00018$) and `ir_opt_flux_ratio` ($\delta = +0.532, q = 0.0126$).
   - A coordinate-free RF trained purely on `synthetic_injection` vs `real_impostor` collapses to $\text{AUC} = 0.515 \pm 0.029$ (`TierA_raw_obs`) / `0.560 ± 0.081` (`MW_only`) on real `cl1_bh` vs `real_impostor`. Therefore, `ra`/`dec` must stay excluded from solver decision rules, and `synthetic_injection` must not distort nonlinear scan-angle or IR-ratio rules.

4. **Impostor Failure Modes Requiring Guardrails in Full-Sky Discovery:**
   - Extreme `max_edge_excess` `cl3` outliers (`> 1.0`, up to `21.81`).
   - Nearby high-wobble low-mass stars (`al_std_mas > 30` mas, `parallax 1.3–6.7` mas, `bp_rp 2.37–2.60`, `m1_msun 0.24–0.30`).
   - Missing SPHEREx coverage (`n_spherex = 0`) bright massive stars (`m1_msun > 5`).
   - Bright short-period `eb_` binaries (`m1_msun 1.47–18.27`, missing BP/RP photometry).
