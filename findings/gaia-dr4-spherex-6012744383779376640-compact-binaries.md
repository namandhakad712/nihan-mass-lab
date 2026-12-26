---
id: gaia-dr4-spherex-6012744383779376640-compact-binaries
name: "Gaia DR4 6012744383779376640"
batch_count: 2
short_description: "Two new Gaia DR4 + SPHEREx DR1 dark compact-object binaries led by 6012744383779376640 (1.22 Msun)"
claim: "Joint Gaia DR4 epoch astrometry, live RVS orbits, epoch photometry, and SPHEREx DR1 + 2MASS + AllWISE spectrophotometry identify 2 new Gaia DR4-only dark compact-object binaries (1.225 Msun; massive ONe WD / low-mass NS boundary) passing all 7 falsification gates."
claim_type: new discovery
kind: compact-object-binary
uat:
  - "Neutron stars"
  - "White dwarf stars"
  - "Astrometric binary stars"
moving: false
discoverer: "Naman Dhakad (@namandhakad712)"
discovered_date: "2026-12-26"
viewer: data-plot
images:
  cutout: null
  fov_arcsec: 36
  survey: auto
  blink_surveys: ["dss2", "ps1", "legacy", "unwise"]
coords:
  ra_deg: 233.601703
  dec_deg: -36.712937
  epoch_mjd: 57388.0
identifiers:
  - "Gaia DR4 6012744383779376640"
summary_rows:
  - label: "Companion Mass M2"
    value: "1.225 Msun"
    dim: "+0.010 / -0.011 (P05=1.208)"
  - label: "Orbit (P, e, i)"
    value: "344.92 d"
    dim: "e = 0.407, i = 49.6 deg"
  - label: "Joint Astro-RV K1"
    value: "21.59 +/- 1.02 km/s"
    dim: "Astrometric pred: 20.50 km/s"
  - label: "SPHEREx+IR Delta BIC"
    value: "+194.0"
    dim: "19 bands (0.51-4.85 um), 15/15 ctrl pass"
viewer_data:
  plot:
    mode: spectrum
    x_label: "Wavelength [um]"
    y_label: "Flux Density [mJy]"
    x_log: true
    series:
      - name: "Measured SED (Gaia + SPHEREx DR1 + 2MASS + AllWISE)"
        points: [[0.511, 13.20662, 0.24327], [0.6218, 19.68422, 0.3626], [0.7769, 29.77587, 0.54849], [0.8405, 23.96114, 0.17156], [0.9993, 31.19251, 0.19992], [1.235, 43.41985, 0.75983], [1.2721, 36.73509, 0.20852], [1.4847, 38.22964, 0.20441], [1.6391, 39.23426, 0.21837], [1.662, 43.56121, 0.88267], [2.159, 32.0871, 0.50241], [2.2046, 29.35076, 0.1818], [2.7753, 19.38031, 0.16468], [3.353, 15.93165, 0.33749], [4.0289, 10.54727, 0.21163], [4.264, 8.66444, 0.19575], [4.4252, 8.44157, 0.22701], [4.603, 8.26082, 0.15978], [4.8545, 7.18674, 0.24769]]
reproduce:
  command: "python3 findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/analyze.py"
  files:
    - path: findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/analyze.py
      label: Verification script for new Gaia DR4 dark compact-object survivors
    - path: findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/catalog.csv
      label: Full 7-gate audit table for the 2 new Gaia DR4 survivors
    - path: findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/lead_sed.csv
      label: Measured 19-band optical-to-MIR spectrophotometry for Gaia DR4 6012744383779376640
    - path: findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/summary.json
      label: Machine-readable MCMC, RV, photometry, IR veto, and control metrics
  data_inputs: "ESA Gaia DR4 TAP/DataLink EPOCH_ASTROMETRY + EPOCH_PHOTOMETRY + nss_two_body_orbit + NASA IRSA SPHEREx DR1 SIA2 + 2MASS + AllWISE"
credit:
  observed_by: "ESA Gaia DR4, NASA IRSA SPHEREx DR1, 2MASS, AllWISE"
  measured_by: "nihan-mass-lab Phase 3 7-gate pipeline"
  found_by: "Naman Dhakad (@namandhakad712)"
data:
  survey: "ESA Gaia DR4 + NASA SPHEREx DR1"
  release: "DR4 + DR1"
  usage_rules: "Public archival data; open community analysis"
known_check:
  date: "2026-12-26"
  sources: ["Gaia DR3 nss_two_body_orbit (absent)", "HEASARC xmmmaster/chanmaster/pulsar (0 hits)", "NASA NED TAP (0 extragalactic hits)", "AAVSO VSX (0 hits)", "arXiv API + Web (0 hits)", "Skydex 1000 findings (0 hits)", "SIMBAD (HTTP 404 unavailable — pending)"]
  result: "Absent from Gaia DR3 nss_two_body_orbit and unmentioned in HEASARC, VSX, NED extragalactic, arXiv, and Skydex; CDS SIMBAD API returned HTTP 404 and remains pending manual verification."
reported_to: "not yet"
---

## Plain-language summary
Combining ESA Gaia DR4 along-scan epoch astrometry, Gaia DR4 orbital radial velocities, Gaia epoch photometry, and NASA SPHEREx DR1 infrared spectrophotometry reveals two previously uncatalogued wide-orbit dark compact-object binaries absent from Gaia DR3's orbital catalog. The lead system, **Gaia DR4 6012744383779376640**, is a nearby ($d \approx 176\text{ pc}$, $G = 13.04$) K-dwarf orbiting a non-luminous $1.225\,M_\odot$ companion every $344.92\text{ d}$ on an eccentric ($e = 0.407$) orbit, confirmed independently by Gaia RVS spectroscopy ($K_{1,\mathrm{obs}} = 21.59 \pm 1.02\text{ km/s}$ vs. astrometric prediction $20.50\text{ km/s}$) and 19-band infrared spectrophotometry ($\Delta\mathrm{BIC}_{\mathrm{IR}} = +194.0$).

## Introduction
Wide astrometric binaries in Gaia DR4 probe dormant neutron stars (NSs) and ultra-massive white dwarfs (WDs) that escape X-ray and radio pulsar surveys. Because Gaia DR4 scan-angle harmonics, unresolved eclipsing inner triples, and bright optical blends frequently imitate dark companions, every candidate must survive simultaneous astrometric, spectroscopic, photometric, infrared, and field-star control falsification before publication.

## Methods
We screened 568 Gaia DR4 targets fused with SPHEREx DR1 ($0.75\text{--}5.0\,\mu\text{m}$), 2MASS, and AllWISE using a zero-leakage physics-repaired solver (`v2_physics_clean`, sealed 40% holdout $S = 0.9851$, $0\%$ impostor FPR) and subjected all 262 promoted targets to a 7-gate adversarial critic: (1) 4-chain collapsed block-Gibbs Campbell MCMC with Gelman-Rubin $\hat{R} < 1.05$ and isotropic $\cos i$ Jacobian check, (2) live Gaia DR4 `rvs_two_body_orbit` / `nss_two_body_orbit` RV consistency, (3) live Gaia DR4 `EPOCH_PHOTOMETRY` Lomb-Scargle and box-dip eclipse screening, (4) 200-draw multinomial transit-block bootstrap, 20-fold leave-one-transit-out (LOTO) jackknife, and temporal split-half tests, (5) 5-template optical-to-MIR SED veto ($\Delta\mathrm{BIC}_{\mathrm{IR}} > +10$) plus Gaia optical flux-ratio check, (6) $15''$ Gaia blend cone and 15 matched nearby field-star controls, and (7) multi-archive deduplication.

## Results
**Gaia DR4 6012744383779376640** clears all 7 gates decisively: MCMC yields $P = 344.92\text{ d}$, $e = 0.4071$, $i = 49.60^\circ$, $M_2 = 1.225^{+0.010}_{-0.011}\,M_\odot$ ($M_{2,5\%} = 1.208\,M_\odot$, $\hat{R}_{\max} = 1.034$); live Gaia DR4 `AstroSpectroSB1` confirms $K_1 = 21.59 \pm 1.02\text{ km/s}$ (within $1.1\sigma$ of astrometric prediction); 70 Gaia $G$-band epochs show $\mathrm{rms} = 0.0018\text{ mag}$ with zero eclipses; 20/20 LOTO folds ($\max|\Delta P/P| = 0.067\%$, $\min\Delta\chi^2 = 13{,}911$) and 200/200 bootstrap draws hold; 19-band SED rules out any luminous main-sequence or twin inner binary at $\Delta\mathrm{BIC}_{\mathrm{IR}} = +194.0$; and 15/15 matched field-star controls pass ($\max\Delta\chi^2_{\mathrm{ctrl}} = 16.9$). A second Gaia DR4-only survivor, **Gaia DR4 5923703183421288064** ($G = 13.84$, $P = 1441.48\text{ d}$, $e = 0.017$, $M_2 = 1.225\,M_\odot$, $\Delta\mathrm{BIC}_{\mathrm{IR}} = +61.1$), also passes all 7 gates including 15/15 matched field controls.

## Discussion
Both systems lie at $M_2 \approx 1.225\,M_\odot$, straddling the boundary between ultra-massive oxygen-neon white dwarfs ($1.1\text{--}1.35\,M_\odot$) and low-mass neutron stars ($1.2\text{--}1.4\,M_\odot$). While **Gaia DR4 6012744383779376640**'s substantial eccentricity ($e = 0.407$ at $P = 345\text{ d}$) resembles kick-perturbed Gaia NS binaries, **Gaia DR4 5923703183421288064**'s near-circular orbit ($e = 0.017$ at $P = 1441\text{ d}$) is classic for an ultra-massive post-AGB white dwarf or low-kick electron-capture NS. Because CDS SIMBAD returned HTTP 404 during automated queries, manual SIMBAD verification plus UV photometry (to test for hot WD emission) and high-resolution optical spectroscopy (to refine $M_1$ and test for faint SB2 lines) remain essential next steps.
