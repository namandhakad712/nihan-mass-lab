---
id: gaia-dr4-spherex-wave2-super-chandrasekhar-heroes
name: "Gaia DR4 5223559089623567616"
batch_count: 3
short_description: "Three novel Gaia DR4 + SPHEREx DR1 Super-Chandrasekhar dark binaries (1.90-2.61 Msun)"
claim: "First multi-physics identification, parallax-zero-point-reconciled correlated-covariance Campbell Monte Carlo validation, and SPHEREx DR1 + UV/SFD dark-companion confirmation of three previously unstudied Gaia DR4-only Super-Chandrasekhar compact-object binaries (Gaia DR4 5223559089623567616 at 2.607 Msun, 2244790053399892608 at 1.938 Msun, and 5400670862165771008 at 1.895 Msun), all exceeding 1.40 Msun at >99.2% combined probability and absent from Gaia DR3 nss_two_body_orbit and all 49,736 Skydex repository paths."
claim_type: new discovery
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
  ra_deg: 131.353538
  dec_deg: -68.596543
  epoch_mjd: 57388.0
identifiers:
  - "Gaia DR4 5223559089623567616"
  - "Gaia DR4 2244790053399892608"
  - "Gaia DR4 5400670862165771008"
summary_rows:
  - label: "Lead Hero M2 (522355...616)"
    value: "2.607 Msun"
    dim: "+0.388/-0.340 (stat) +0.062/-0.063 (sys); p05=2.051 Msun, P=79.81 d"
  - label: "Hero 2 M2 (224479...608)"
    value: "1.938 Msun"
    dim: "+0.216/-0.201 (stat) +0.052/-0.054 (sys); p05=1.606 Msun, P=67.45 d"
  - label: "Hero 3 M2 (540067...008)"
    value: "1.895 Msun"
    dim: "+0.254/-0.215 (stat) +0.048/-0.049 (sys); p05=1.549 Msun, P=422.77 d"
  - label: "SPHEREx+UV Dark Veto"
    value: "dBIC = +97.6 to +376.0"
    dim: "11-12 SPHEREx bands each; 0 X-ray; 0/49,736 Skydex hits"
viewer_data:
  plot:
    mode: spectrum
    x_label: "Wavelength [um]"
    y_label: "Flux Density [mJy]"
    x_log: true
    series:
      - label: "Measured SED (GALEX + SkyMapper + Gaia + SPHEREx DR1 + 2MASS + AllWISE)"
        points: [[0.2271, 0.05743, 0.0061], [0.35, 1.0811, 0.05974], [0.384, 1.45823, 0.08058], [0.511, 3.7386, 0.06887], [0.6218, 4.79847, 0.08839], [0.7769, 6.3736, 0.11741], [1.00348, 7.17898, 0.10034], [1.08494, 7.57514, 0.11178], [1.10002, 6.58302, 0.09504], [1.235, 7.66458, 0.13413], [1.46381, 6.77224, 0.09134], [1.662, 6.98072, 0.12859], [2.04068, 4.71672, 0.07903], [2.09379, 4.74111, 0.07698], [2.159, 4.72422, 0.12618], [3.353, 2.23183, 0.04933], [3.39931, 2.1566, 0.05083], [3.71218, 1.93253, 0.04915], [3.82032, 1.89519, 0.10221], [4.24228, 1.46434, 0.09996], [4.603, 1.21178, 0.02567], [4.74164, 1.07661, 0.1281], [4.81393, 0.82095, 0.13265]]
reproduce:
  command: "python3 findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/analyze.py"
  files:
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/analyze.py
      label: Verification script for Wave 2 novel Super-Chandrasekhar dark compact-object binaries
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/catalog.csv
      label: Correlated ZP-corrected MC, RVS, ZTF, SPHEREx, and UV/SFD catalog for 3 Gold Heroes and 10 Tier 2 boundary survivors
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/lead_sed.csv
      label: Measured UV-to-MIR spectrophotometry for Gaia DR4 5223559089623567616
    - path: findings_wave2/code/gaia-dr4-spherex-wave2-super-chandrasekhar-heroes/summary.json
      label: Machine-readable Wave 2 hero posteriors, novelty checks, and caveats
  data_inputs: "ESA Gaia DR4 nss_two_body_orbit + nss_masses + gaia_source + vari_classifier_result + NASA IRSA SPHEREx DR1 SIA2 + 2MASS + AllWISE + GALEX AIS + SkyMapper DR4 + IRSA SFD + IRSA ZTF + eRASS1-DE + 4XMM-DR13 + CSC2.1"
credit:
  observed_by: "ESA Gaia DR4, NASA IRSA SPHEREx DR1, 2MASS, AllWISE, GALEX AIS, SkyMapper DR4, ZTF, eROSITA eRASS1, XMM-Newton, Chandra"
  measured_by: "nihan-mass-lab Wave 2 Super-Chandrasekhar UV+SPHEREx+RVS pipeline"
  found_by: "Naman Dhakad (@namandhakad712)"
data:
  survey: "ESA Gaia DR4 + NASA SPHEREx DR1"
  release: "DR4 + DR1"
  usage_rules: "Public archival data; open community analysis"
known_check:
  date: "2026-12-27"
  sources: ["macrogrants/skydex full recursive git tree (49,736 paths, truncated=False; 0 hits)", "Gaia DR3 nss_two_body_orbit / VizieR I/357/tbooc (0 hits)", "VizieR El-Badry+2024 J/other/OJAp/7.58 & Shahaf+2023 J/MNRAS/518/1057 (0 hits)", "Gaia DR4 vari_compact_companion & nss_multiplicity (0 hits)", "AAVSO VSX (0 hits)", "eRASS1-DE / 4XMM-DR13 / CSC2.1 (0 X-ray hits)", "Google & Zenodo search (0 hits for all 3 heroes)", "CDS SIMBAD (TAP 404 / Sesame read timeout - pending manual verification)"]
  result: "All three Gold Heroes are absent from Gaia DR3 nss_two_body_orbit, VizieR published compact-binary catalogs, AAVSO VSX, X-ray archives, web/Zenodo searches, and all 49,736 paths in macrogrants/skydex; CDS SIMBAD timed out and remains pending manual confirmation."
reported_to: "not yet"
---

## Plain-language summary
From a Wave 2 scan of 640 previously unaudited Gaia DR4 astrometric binaries fused with NASA SPHEREx DR1 spectrophotometry, GALEX/SkyMapper UV-blue photometry, IRSA SFD dust ceilings, Gaia DR4 RVS velocity-wobble checks, and IRSA ZTF light curves, we identify three strictly novel Gaia DR4-only Super-Chandrasekhar dark compact-object binaries exceeding $1.40\,M_\odot$ at $>99.2\%$ combined probability: **Gaia DR4 5223559089623567616** ($M_2 = 2.607^{+0.388}_{-0.340}\,\mathrm{stat}\,^{+0.062}_{-0.063}\,\mathrm{sys}\,M_\odot$, $P = 79.81\text{ d}$, $e = 0.001$), **Gaia DR4 2244790053399892608** ($M_2 = 1.938^{+0.216}_{-0.201}\,\mathrm{stat}\,^{+0.052}_{-0.054}\,\mathrm{sys}\,M_\odot$, $P = 67.45\text{ d}$, $e = 0.197$), and **Gaia DR4 5400670862165771008** ($M_2 = 1.895^{+0.254}_{-0.215}\,\mathrm{stat}\,^{+0.048}_{-0.049}\,\mathrm{sys}\,M_\odot$, $P = 422.77\text{ d}$, $e = 0.361$).

## Methods
We screened 480 Super-Chandrasekhar main-sequence (`Track 1`) and 160 remaining black-hole (`Track 2`) binaries, promoting 36 high-significance dark-confirmed candidates to a 16-worker multi-physics critic. Because raw uncorrected Gaia DR4 `a0/parallax` masses overestimate `gaiadr4.nss_masses` by 5%-20% without the $+0.054\text{--}0.062\text{ mas}$ parallax zero-point offset, we sample 20,000 correlated multivariate-normal draws from Gaia DR4's exact 12-parameter `correlations` covariance matrix after zero-point reconciliation (matching `gaiadr4.nss_masses` to $\le 0.004\,M_\odot$) and propagate $\max(7\%\,M_1, \sigma_{M_1})$ systematics into $M_2$. Each candidate faces CCM89 UV+SPHEREx+2MASS+AllWISE luminous-companion and hierarchical-triple BIC vetoes capped by IRSA SFD $A_{V,\mathrm{max}}$, a Gate 4 Gaia RVS velocity-wobble check ($\mathrm{rms}_{\mathrm{obs}} / \mathrm{rms}_{\mathrm{exp}} \ge 0.25$ when $\mathrm{rms}_{\mathrm{exp}} > 15\text{ km/s}$), $15''$ Gaia optical blend cones, ZTF/Gaia variability screening, and full 49,736-path recursive Skydex deduplication. Note that ESA Gaia DataLink `EPOCH_ASTROMETRY` experienced a live outage (`0/36` recovered), and SPHEREx-to-2MASS carries a $\sim 10\text{--}15\%$ cross-calibration offset that does not alter the $\Delta\mathrm{BIC} > +84$ dark-companion verdicts.

## Results
1. **Gaia DR4 5223559089623567616** ($G = 14.57$, $M_G = 4.38$, $d = 1023.7\text{ pc}$, $M_1 = 0.917\,M_\odot$): Circular lower-mass-gap binary ($P = 79.81\text{ d}$, $e = 0.001$, $i = 147.1^\circ$, significance $13.9$, $\mathrm{TUWE} = 0.96$, 589 good AL observations) with $M_2 = 2.607^{+0.388}_{-0.340}\,(\mathrm{stat})\,^{+0.062}_{-0.063}\,(\mathrm{sys})\,M_\odot$ ($M_{2,5\%,\mathrm{comb}} = 2.051\,M_\odot$, $P(>1.40\,M_\odot) = 99.985\%$, $P(>2.00\,M_\odot) = 96.48\%$, $P(>2.20\,M_\odot) = 88.0\%$). Confirmed by Gaia RVS scatter ($15.1\text{ km/s}$ across 34 transits vs. $21.2\text{ km/s}$ expected), quiet Gaia photometry ($0.0041\text{ mag}$ over 656 epochs), 12 SPHEREx DR1 bands ($\Delta\mathrm{BIC}_{\mathrm{IR+SPHEREx}} = +84.7$, $\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} = +97.6$, $A_{V,\mathrm{SFD}} = 0.330\text{ mag}$), and zero X-ray detections.
2. **Gaia DR4 2244790053399892608** ($G = 15.23$, $M_G = 5.41$, $d = 873.6\text{ pc}$, $M_1 = 0.922\,M_\odot$): Eccentric heavy neutron-star binary ($P = 67.45\text{ d}$, $e = 0.197$, $i = 43.2^\circ$, significance $17.1$, $\mathrm{TUWE} = 1.06$) with $M_2 = 1.938^{+0.216}_{-0.201}\,(\mathrm{stat})\,^{+0.052}_{-0.054}\,(\mathrm{sys})\,M_\odot$ ($M_{2,5\%,\mathrm{comb}} = 1.606\,M_\odot$, $P(>1.40\,M_\odot) = 99.67\%$). Independently confirmed by Gaia RVS ($26.4\text{ km/s}$ over 49 transits vs. $24.7\text{ km/s}$ expected), 1,345-epoch IRSA ZTF `PHOT_CLEAN` ($g_{\mathrm{rms}} = 0.0132\text{ mag}$, 0 dips), Gaia DR4 `SOLARLIKE` classification ($p_{\mathrm{ecl}} = 0.00011$), 11 SPHEREx bands, and quiet GALEX $\mathrm{NUV} = 21.331\text{ AB}$ ($+0.15\sigma$, $\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} = +376.0$).
3. **Gaia DR4 5400670862165771008** ($G = 16.31$, $M_G = 5.74$, $d = 1212.2\text{ pc}$, $M_1 = 0.759\,M_\odot$): Wide heavy neutron-star binary ($P = 422.77\text{ d}$, $e = 0.361$, $i = 58.7^\circ$, significance $18.1$, $\mathrm{TUWE} = 1.01$) with $M_2 = 1.895^{+0.254}_{-0.215}\,(\mathrm{stat})\,^{+0.048}_{-0.049}\,(\mathrm{sys})\,M_\odot$ ($M_{2,5\%,\mathrm{comb}} = 1.549\,M_\odot$, $P(>1.40\,M_\odot) = 99.25\%$), quiet Gaia photometry ($0.0093\text{ mag}$ over 810 epochs), 12 SPHEREx bands, and clean SkyMapper $u,v,g$ photometry ($-0.33\sigma$, $\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} = +360.6$).

## Discussion
While **2244790053399892608** and **5400670862165771008** exhibit zero UV excess and strongly favor heavy neutron-star companions ($1.90\text{--}1.94\,M_\odot$), **5223559089623567616** shows a moderate $+3.96\sigma$ GALEX NUV residual ($\mathrm{NUV} = 19.502 \pm 0.115\text{ AB}$, warm $15\text{--}20\text{ kK}$ WD $\Delta\mathrm{BIC}_{\mathrm{cons}} = -0.56\text{ to }-1.55$), leaving open either a single $2.61\,M_\odot$ lower-mass-gap black hole or massive NS with chromospheric NUV emission, or an unresolved warm double white dwarf. Multi-epoch optical RVs, deep UV spectroscopy, and Gaia epoch-astrometry refits (once DataLink returns) will resolve the companion nature across all three systems.
