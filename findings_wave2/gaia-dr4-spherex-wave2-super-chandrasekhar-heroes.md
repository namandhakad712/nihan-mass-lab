---
id: gaia-dr4-spherex-wave2-super-chandrasekhar-heroes
name: "Gaia DR4 2244790053399892608 (Wave 2B Unverified Epoch Candidates)"
batch_count: 3
short_description: "HOLD: Three novel Gaia DR4+SPHEREx Super-Chandrasekhar candidates (1.90-2.61 Msun), pending epoch bootstrap"
claim: "UNVERIFIED_EPOCH_CANDIDATE (Pending Gaia DataLink Bootstrap & LOTO): Multi-physics screening of 640 Gaia DR4 astrometric binaries fused with SPHEREx DR1, GALEX/SkyMapper, MAST TESS, archival 36-arcsec cutouts, and live Gaia DR4 all_source_rvs forensics identifies three strictly novel Gaia DR4-only Super-Chandrasekhar dark-companion candidates (5400670862165771008 at 1.895 Msun, P=422.77 d; 2244790053399892608 at 1.938 Msun, P=67.45 d; and high-risk 5223559089623567616 at 2.607 Msun, P=79.81 d, GOF=7.925), all held from discovery claims until ESA Gaia DataLink epoch astrometry recovers."
claim_type: candidate
kind: compact-object-binary
uat:
  - "Neutron stars"
  - "Stellar mass black holes"
  - "Astrometric binary stars"
moving: false
discoverer: "Naman Dhakad (@namandhakad712)"
discovered_date: "2026-12-27"
viewer: data-plot
images:
  cutout: null
  fov_arcsec: 36
  survey: auto
  blink_surveys: ["dss2", "ps1", "legacy", "unwise"]
coords:
  ra_deg: 300.642667
  dec_deg: 62.668728
  epoch_mjd: 57388.0
identifiers:
  - "Gaia DR4 5400670862165771008"
  - "Gaia DR4 2244790053399892608"
  - "Gaia DR4 5223559089623567616"
summary_rows:
  - label: "Cleanest Orbit (540067...008)"
    value: "1.895 Msun (HOLD)"
    dim: "P=422.77 d, GOF=-1.13, scan35=0.0, TESS flat 0.38%, dBIC=+360.6, no RVS"
  - label: "Cleanest SED (224479...608)"
    value: "1.938 Msun (HOLD)"
    dim: "P=67.45 d (63d zone!), GOF=0.92, scan35=0.0, dBIC=+376.0, faint RVS p=NaN"
  - label: "High-Risk (522355...616)"
    value: "2.607 Msun (HIGH-RISK)"
    dim: "P=79.81 d, GOF=7.925, RVS 14/34 CCF outliers, +3.96sig NUV, e=0.001"
  - label: "Epoch Verification Gate"
    value: "PENDING DATALINK"
    dim: "ESA DataLink HTTP 500 & Gaia@AIP HTTP 503; 0/3 bootstrapped yet"
viewer_data:
  plot:
    mode: spectrum
    x_label: "Wavelength [um]"
    y_label: "Flux Density [mJy]"
    x_log: true
    series:
      - label: "Measured SED for Gaia DR4 2244790053399892608 (GALEX + Gaia + SPHEREx DR1 + 2MASS + AllWISE)"
        points: [[0.2271, 0.01065, 0.00165], [0.511, 1.92374, 0.03544], [0.6218, 2.6128, 0.04813], [0.73639, 3.28195, 0.07328], [0.7769, 3.67155, 0.06763], [1.11808, 4.36091, 0.08144], [1.17188, 4.15757, 0.08005], [1.19856, 4.34408, 0.07943], [1.235, 4.58446, 0.09289], [1.662, 3.91471, 0.09375], [1.76151, 3.4671, 0.07271], [1.82547, 3.43872, 0.07121], [2.159, 2.67135, 0.11072], [2.40879, 2.31091, 0.13576], [3.353, 1.33125, 0.02943], [3.91071, 0.89505, 0.09423], [3.94149, 0.83311, 0.08329], [4.52055, 0.76526, 0.10902], [4.57621, 0.83021, 0.11102], [4.603, 0.7295, 0.01747]]
reproduce:
  command: "python3 findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/analyze.py"
  files:
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/analyze.py
      label: Verification script for Wave 2B UNVERIFIED_EPOCH_CANDIDATE forensic bundle
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/catalog.csv
      label: Complete Wave 2B catalog with correlated ZP-corrected MC, all_source_rvs, astro_scanangle_sig35, TESS, cutout, and SPHEREx/UV columns
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/lead_sed.csv
      label: Measured UV-to-MIR spectrophotometry for Gaia DR4 2244790053399892608
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/summary.json
      label: Machine-readable Wave 2B forensic scorecard, novelty audit, and hold caveats
  data_inputs: "ESA Gaia DR4 nss_two_body_orbit + nss_masses + gaia_source + all_source_rvs + rvs_two_body_orbit + NASA IRSA SPHEREx DR1 + 2MASS + AllWISE + GALEX AIS + SkyMapper DR4 + IRSA SFD + IRSA ZTF + MAST TESS (TASOC/ELEANOR) + Pan-STARRS DR1 / DESI DR10 / SkyMapper cutouts + eRASS1-DE + 4XMM-DR13 + CSC2.1"
credit:
  observed_by: "ESA Gaia DR4, NASA IRSA SPHEREx DR1, TESS, Pan-STARRS DR1, DESI Legacy Survey DR10, 2MASS, AllWISE, GALEX AIS, SkyMapper DR4, ZTF, eROSITA eRASS1, XMM-Newton, Chandra"
  measured_by: "nihan-mass-lab Wave 2B forensic verification pipeline"
  found_by: "Naman Dhakad (@namandhakad712)"
data:
  survey: "ESA Gaia DR4 + NASA SPHEREx DR1 + TESS"
  release: "DR4 + DR1"
  usage_rules: "Public archival data; open community analysis"
known_check:
  date: "2026-12-27"
  sources: ["macrogrants/skydex full recursive git tree (49,736 paths, truncated=False; 0 hits)", "Gaia DR3 nss_two_body_orbit / VizieR I/357/tbooc (0 hits)", "VizieR El-Badry+2024 & Shahaf+2023 (0 hits)", "Gaia DR4 vari_compact_companion & nss_multiplicity (0 hits)", "AAVSO VSX (0 hits)", "eRASS1-DE / 4XMM-DR13 / CSC2.1 (0 X-ray hits)", "Google, arXiv, & Zenodo search (0 hits for all 3 candidates)", "CDS SIMBAD (TAP 404 / Sesame read timeout - pending manual verification)"]
  result: "All three candidates have 0 prior literature or Skydex hits, but remain HELD as UNVERIFIED_EPOCH_CANDIDATE pending ESA Gaia DataLink recovery (live HTTP 500; Gaia@AIP HTTP 503) for epoch-astrometry bootstrap and LOTO."
reported_to: "not yet (held pending Gaia DataLink epoch verification)"
---

## Plain-language summary
**Status: HOLD — `UNVERIFIED_EPOCH_CANDIDATE (Pending Gaia DataLink Bootstrap & LOTO)`.** From a Wave 2 scan of 640 previously unaudited Gaia DR4 astrometric binaries fused with NASA SPHEREx DR1 spectrophotometry, GALEX/SkyMapper UV-blue photometry, live `gaiadr4.all_source_rvs` forensics, MAST TESS light curves, and archival $36'' \times 36''$ optical cutouts, three strictly novel Gaia DR4-only Super-Chandrasekhar candidates ($M_2 = 1.90\text{--}2.61\,M_\odot$, all $>1.40\,M_\odot$ at $>99.2\%$ combined probability, 0/49,736 Skydex hits) pass SPHEREx+UV dark-companion screening and `astro_scanangle_sig35 = 0.0` / `ipd_frac_multi_peak = 0` catalog checks. However, because **ESA Gaia DataLink `EPOCH_ASTROMETRY` remains offline (`HTTP 500`; Gaia@AIP `HTTP 503`)**, none of the three have passed epoch-level transit-block bootstrap or LOTO jackknife, and our Wave 2B live RVS audit revealed that faint-star RVS scatter on **2244790053399892608** is photon-noise unconstrained (`rv_chisq_pvalue = NaN`) while **5223559089623567616** suffers elevated astrometric goodness-of-fit (`astrometric_gof_al = 7.925`) and `14/34` clipped low-S/N CCF outlier spikes. We therefore explicitly withhold confirmed-discovery claims until epoch astrometry and ground-based RVs are verified.

## Methods
We screened 480 Super-Chandrasekhar main-sequence (`Track 1`) and 160 remaining black-hole (`Track 2`) binaries, promoting 36 dark-confirmed targets to a multi-physics critic and running Wave 2B forensic checks across `gaiadr4.gaia_source`, `gaiadr4.all_source_rvs`, `gaiadr4.nss_two_body_orbit`, `gaiadr4.nss_masses`, and `gaiadr4.rvs_two_body_orbit`. Correlated 20,000-draw multivariate-normal posteriors use Gaia DR4's 12-parameter `correlations` matrix after parallax zero-point reconciliation ($+0.054\text{--}0.062\text{ mas}$, matching `nss_masses` to $\le 0.004\,M_\odot$) plus $\pm 7\%$ $M_1$ systematics. Wave 2B adds strict faint-star RVS photon-noise and CCF-outlier gates (`critic.py`: requiring `rv_chisq_pvalue < 0.01` or `rv_renormalised_gof > 3.0`, `<25%` clipped RVS transits, and rejecting low-S/N outlier inflation), real $36'' \times 36''$ optical cutouts (SkyMapper, Pan-STARRS DR1, DESI Legacy Survey DR10), and MAST TESS light-curve analysis (`TASOC` and `GSFC-ELEANOR-LITE`). Note that SPHEREx-to-2MASS carries a $\sim 10\text{--}15\%$ cross-calibration offset that does not alter $\Delta\mathrm{BIC} > +84$ verdicts.

## Results
1. **Gaia DR4 5400670862165771008 (`UNVERIFIED_EPOCH_CANDIDATE` — Cleanest Orbital Period)** ($G = 16.31$, $d = 1212.2\text{ pc}$, $M_1 = 0.759\,M_\odot$, $P = 422.77\text{ d}$, $e = 0.361$, $i = 58.7^\circ$, $\mathrm{sig} = 18.1$, $\mathrm{TUWE} = 1.01$): $M_2 = 1.895^{+0.254}_{-0.215}\,(\mathrm{stat})\,^{+0.048}_{-0.049}\,(\mathrm{sys})\,M_\odot$ ($M_{2,5\%,\mathrm{comb}} = 1.549\,M_\odot$, $P(>1.40) = 99.25\%$). Passes catalog astrometry cleanly (`astrometric_gof_al = -1.132`, `astro_scanangle_sig35 = 0.0`, `ipd_frac_multi_peak = 0`). Edge-trimmed MAST TESS `GSFC-ELEANOR-LITE` Sector 9 (`TIC 151639110`, $N = 864$ cadences) is flat to $\mathrm{MAD} = 0.375\%$ ($\mathrm{RMS} = 0.373\%$, matching Gaia `NON_VARIABLE` $0.0093\text{ mag}$ over 810 epochs). DESI DR10 resolves a faint red neighbor $5.05''$ North ($\Delta G = +3.26\text{ mag}$), explaining why SPHEREx's $6.2''$ pixels sit slightly above Gaia `RP` while still yielding $\Delta\mathrm{BIC}_{\mathrm{IR+SPHEREx}} = +366.9$ and $\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} = +360.6$ (`SMSS u,v = -0.33\sigma`). Too faint for Gaia RVS (`G_RVS = 15.51`, `S/N = 1.61`, `rv_invalid_reason = 8388608`).
2. **Gaia DR4 2244790053399892608 (`UNVERIFIED_EPOCH_CANDIDATE` — Cleanest SED, Precession-Zone Warning)** ($G = 15.23$, $d = 873.6\text{ pc}$, $M_1 = 0.922\,M_\odot$, $P = 67.45\text{ d}$, $e = 0.197$, $i = 43.2^\circ$, $\mathrm{sig} = 17.1$, $\mathrm{TUWE} = 1.06$): $M_2 = 1.938^{+0.216}_{-0.201}\,(\mathrm{stat})\,^{+0.052}_{-0.054}\,(\mathrm{sys})\,M_\odot$ ($M_{2,5\%,\mathrm{comb}} = 1.606\,M_\odot$, $P(>1.40) = 99.67\%$). Exhibits Wave 2's cleanest SED ($\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} = +376.0$, GALEX $\mathrm{NUV} = 21.331\text{ AB}$ at $+0.15\sigma$), isolated Pan-STARRS DR1 cutout (`min_sep = 14.6"`), `astrometric_gof_al = 0.919`, `astro_scanangle_sig35 = 0.0`, and `ipd_frac_multi_peak = 0`. **Wave 2B Caveats:** (a) $P = 67.45\text{ d}$ sits only $4.3\text{ d}$ from Gaia's $63.1\text{ d}$ precession period, making epoch bootstrap mandatory; (b) `G_RVS = 14.43` (`S/N = 5.05`) has `rv_chisq_pvalue = NaN` -> reclassified **`RV_PHOTON_NOISE_UNCONSTRAINED`** (not `CONFIRMED_RV_WOBBLE`); (c) MAST TESS `TASOC` Sector 15 (`TIC 236886939`, $\mathrm{MAD} = 3.02\%$) detects $P = 2.795\text{ d}$, $1.89\%$ starspot modulation matching Gaia DR4 `VARIABLE / SOLARLIKE` (`score = 0.9920`), while 1,345 ZTF epochs (`g_rms = 0.0132 mag`, max dip `0.0032 mag`) rule out inner eclipses.
3. **Gaia DR4 5223559089623567616 (`HIGH_RISK_UNVERIFIED_EPOCH_CANDIDATE`)** ($G = 14.57$, $d = 1023.7\text{ pc}$, $M_1 = 0.917\,M_\odot$, $P = 79.81\text{ d}$, $e = 0.001$, $i = 147.1^\circ$, $\mathrm{sig} = 13.9$, $M_2 = 2.607^{+0.388}_{-0.340}\,\mathrm{stat}\,^{+0.062}_{-0.063}\,\mathrm{sys}\,M_\odot$): Although SkyMapper/DSS2 cutouts are isolated (`0` neighbors $<15''$), `astro_scanangle_sig35 = 0.0`, `ipd_frac_multi_peak = 0`, and TESS `TASOC` Sector 2 (`TIC 301925005`, $\mathrm{MAD} = 1.37\%$) shows no eclipses, Wave 2B uncovered **four major red flags**: (1) elevated **`astrometric_gof_al = 7.925`**; (2) live `gaiadr4.all_source_rvs` (`G_RVS = 13.83`, `S/N = 5.94`, `rv_mean_ccf_max = 0.066`) shows **`14/34` (41%) transits clipped as `-731..+989 km/s` CCF noise spikes** (`rv_std_dev_robust = 68.1 km/s` >> `21.2 km/s` predicted, `scan_angle_signal_amplitude = 94.3 km/s`) -> reclassified **`RV_LOW_SNR_OUTLIER_CORRUPTED`**; (3) circular $e = 0.001$ at $P = 79.81\text{ d}$ with modest $\mathrm{sig} = 13.9$; and (4) $+3.96\sigma$ GALEX NUV excess ($\mathrm{NUV} = 19.502\text{ AB}$).

## Discussion
Honest forensic auditing demonstrates why catalog covariance checks and faint-star RVS error formulas cannot substitute for `gaiadr4.all_source_rvs` quality flags and epoch-astrometry bootstrap. **5400670862165771008** (cleanest period, flat TESS light curve) and **2244790053399892608** (cleanest SED, precession-zone risk) are top priority targets for immediate Gaia DataLink epoch bootstrap once ESA restores service and for ground-based multi-epoch optical RVs, whereas **5223559089623567616** should be treated with high skepticism until its `GOF = 7.925` orbit is proven real at the epoch level.
