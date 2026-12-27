---
id: gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations
name: "Gaia DR4 Wave 2 UV Giant Audit & RVS Refutations"
batch_count: 136
short_description: "Wave 2 100-giant UV audit (0 unlocked, 2 IR/3 UV flags), RVS kill of 343283...320, & 372336...280 confirmation"
claim: "Falsification audit of 100 Wave 1 evolved-giant compact-object candidates under conservative SFD-capped GALEX/UV-IR modeling unlocks 0/100 giants (refuting 2 via IR excess and flagging 3 with >=7.2-sigma UV excess), while Gate 4 Gaia RVS screening refutes short-period mass-gap impostor Gaia DR4 3432836796984616320 (2.5 km/s observed vs. 84.3 km/s predicted), Gate 5B identifies a +5.13-sigma warm (~15 kK) WD UV excess on Skydex SB1 3798169910636154368, and SPHEREx DR1 independently confirms 3723361785181985280 (dBIC = +1265.3)."
claim_type: confirmation-and-refutation
kind: compact-object-binary
uat:
  - "Stellar mass black holes"
  - "Neutron stars"
  - "White dwarf stars"
  - "Astrometric binary stars"
moving: false
discoverer: "Naman Dhakad (@namandhakad712)"
discovered_date: "2026-12-27"
viewer: data-plot
images:
  cutout: null
coords:
  ra_deg: 97.159495
  dec_deg: 28.131747
  epoch_mjd: 57388.0
identifiers:
  - "Gaia DR4 3432836796984616320"
  - "Gaia DR4 3798169910636154368"
  - "Gaia DR4 3723361785181985280"
summary_rows:
  - label: "Track 3 Giant UV Audit"
    value: "0 / 100 unlocked"
    dim: "80 outside GALEX; 2 IR refuted; 3 >=7.2sig UV excess; 2 eRASS1 X-ray"
  - label: "Gate 4 RVS Kill (343283...320)"
    value: "2.5 vs 84.3 km/s"
    dim: "34x below predicted K1=119.3 km/s (22 RVS transits; M2=2.665 Msun)"
  - label: "Gate 5B Warm WD (379816...368)"
    value: "+5.13 sigma NUV"
    dim: "NUV=18.450 AB, FUV>21.55 AB; favors ~15 kK WD (dBIC=-9.35)"
  - label: "SPHEREx Conf. (372336...280)"
    value: "dBIC = +1265.3"
    dim: "M2=1.683 Msun, 12 SPHEREx bands, 693 ZTF epochs, RVS 26.1 km/s"
viewer_data:
  plot:
    mode: scatter
    x_label: "Predicted Astrometric RV RMS [km/s]"
    y_label: "Observed Gaia DR4 RVS Inferred RMS [km/s]"
    series:
      - label: "Wave 2 Tier 1 Targets with Gaia DR4 RVS (N=10)"
        points: [[24.7, 26.4], [15.5, 48.7], [16.5, 26.1], [13.7, 47.6], [16.0, 33.5], [15.7, 64.3], [12.3, 18.6], [84.3, 2.5], [21.2, 15.1], [12.2, 49.6]]
reproduce:
  command: "python3 findings_wave2/code/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations/analyze.py"
  files:
    - path: findings_wave2/code/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations/analyze.py
      label: Standalone verification script for Track 3 giant UV audit and Stage 4 refutations/confirmations
    - path: findings_wave2/code/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations/track3_giant_uv_audit.csv
      label: Complete 100-target Wave 1 evolved-giant GALEX/SFD/X-ray audit ledger
    - path: findings_wave2/code/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations/stage4_elite_audit.csv
      label: Complete 36-target Stage 4 elite multi-physics audit ledger with full-tree Skydex novelty flags
    - path: findings_wave2/code/gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations/summary.json
      label: Machine-readable Wave 2 falsification and independent confirmation summary
  data_inputs: "ESA Gaia DR4 nss_two_body_orbit + nss_masses + gaia_source + NASA IRSA SPHEREx DR1 + 2MASS + AllWISE + GALEX AIS/MIS + SkyMapper DR4 + SDSS DR16 + IRSA SFD + IRSA ZTF + eRASS1-DE + 4XMM-DR13 + CSC2.1"
credit:
  observed_by: "ESA Gaia DR4, NASA IRSA SPHEREx DR1, GALEX, 2MASS, AllWISE, SkyMapper DR4, SDSS DR16, ZTF, eROSITA eRASS1"
  measured_by: "nihan-mass-lab Wave 2 UV+RVS falsification pipeline"
  found_by: "Naman Dhakad (@namandhakad712)"
data:
  survey: "ESA Gaia DR4 + NASA SPHEREx DR1 + GALEX"
  release: "DR4 + DR1 + AIS/MIS"
  usage_rules: "Public archival data; open community analysis"
known_check:
  date: "2026-12-27"
  sources: ["macrogrants/skydex full recursive git tree (49,736 paths)", "Zenodo 10.5281/zenodo.24805011 (2026-12-04)", "Gaia DR3 nss_two_body_orbit", "eRASS1-DE / 4XMM-DR13 / CSC2.1", "AAVSO VSX"]
  result: "Audits 100 Wave 1 SED-unconstrained giants plus 36 Wave 2 Stage 4 elites; refutes novel DR4-only impostor 3432836796984616320 via RVS, characterizes a warm ~15 kK WD UV excess on prior Skydex SB1 3798169910636154368, and provides independent SPHEREx DR1 + ZTF + RVS confirmation for 3723361785181985280 (prior Zenodo 10.5281/zenodo.24805011 & Skydex scorecard)."
reported_to: "not yet"
---

## Plain-language summary
Testing whether archival UV photometry can unlock evolved-giant black-hole candidates and applying velocity-wobble and UV vetoes across 740 Wave 2 Gaia DR4 targets yields four high-value falsification and confirmation outcomes: (1) **0/100** Wave 1 evolved giants unlock under conservative SFD-capped GALEX UV-IR modeling, with 2 refuted via IR excess and 3 flagged for $\ge 7.2\sigma$ hot UV excess; (2) short-period lower-mass-gap impostor **Gaia DR4 3432836796984616320** ($M_2 = 2.665\,M_\odot$, $P = 12.61\text{ d}$) is decisively refuted by flat Gaia RVS velocities ($2.5\text{ km/s}$ vs. $84.3\text{ km/s}$ expected); (3) Skydex SB1 **Gaia DR4 3798169910636154368** displays a $+5.13\sigma$ GALEX NUV excess favoring a warm $\sim 15{,}000\text{ K}$ massive white dwarf; and (4) **Gaia DR4 3723361785181985280** receives independent SPHEREx DR1 ($\Delta\mathrm{BIC} = +1265.3$), ZTF, and RVS dark-companion confirmation.

## Methods
For Track 3 (100 Wave 1 `SED_UNCONSTRAINED` evolved giants), we queried GALEX AIS/MIS, SkyMapper DR4, SDSS DR16, IRSA SFD dust ceilings, and eRASS1-DE X-ray catalogs, fitting CCM89 UV-to-IR SEDs with a Tobit upper-limit likelihood under conservative extinction $A_{V,\mathrm{cons}} = \min(A_{V,\mathrm{SFD}}, \max(A_{V,\mathrm{nom}}, A_G/0.84) + 0.50\text{ mag})$. Across Stage 4's 36 high-significance Track 1/2 elites, we added Gate 4 Gaia DR4 RVS velocity-wobble screening ($\mathrm{rms}_{\mathrm{obs}} = \sigma_{\mathrm{RV}}\sqrt{N_{\mathrm{tr}}}/1.253$ vs. $\mathrm{rms}_{\mathrm{exp}} = 0.7071\,K_{1,\mathrm{pred}}$, flagging $< 0.25$ when $\mathrm{rms}_{\mathrm{exp}} > 15\text{ km/s}$) and full 49,736-path recursive Skydex deduplication.

## Results
- **Track 3 Evolved-Giant UV Audit (100/100 complete)**: **0/100** unlocked as `DARK_UV_IR_CONFIRMED` because 80/100 lie outside GALEX in dusty Galactic-plane fields (median $A_{V,\mathrm{SFD}} = 2.004\text{ mag}$, range $0.048\text{--}41.807\text{ mag}$). Two giants are refuted as luminous IR-excess systems (`446249992573046016`, $\Delta\mathrm{BIC}_{\mathrm{cons}} = -17.1$; `5416364152972856960`, $\Delta\mathrm{BIC}_{\mathrm{cons}} = -39.2$), three show $\ge 7.2\sigma$ GALEX FUV+NUV hot-companion excess (`442258696644633856` $+7.71\sigma$, `492613163802572288` $+7.29\sigma$, `5552767680024729088` $+7.22\sigma$), and two match eRASS1-DE X-ray sources (`6222363389392306432`, `3158225624693196160`).
- **Gate 4 RVS Refutation of `3432836796984616320`**: Despite passing 11-band SPHEREx IR screening ($\Delta\mathrm{BIC}_{\mathrm{IR+SPHEREx}} = +313.3$) with $M_{2,\mathrm{zp}} = 2.665\,M_\odot$ at $P = 12.61\text{ d}$ ($e = 0.507$, $i = 92.0^\circ$), the predicted $K_1 = 119.3\text{ km/s}$ ($\mathrm{rms}_{\mathrm{exp}} = 84.3\text{ km/s}$) is ruled out by 22 Gaia DR4 RVS transits measuring only $2.5\text{ km/s}$ ($34\times$ below prediction -> `FAIL_RV_FLAT_VS_PRED_K1`).
- **Gate 5B Warm-WD Characterization of `3798169910636154368`**: Prior Skydex SB1 target shows $\mathrm{NUV} = 18.450 \pm 0.051\text{ AB}$ ($+5.13\sigma$) and $\mathrm{FUV} > 21.55\text{ AB}$, favoring a warm $\sim 15{,}000\text{ K}$ massive WD ($\Delta\mathrm{BIC}_{\mathrm{hotWD},15\mathrm{k}} = -9.35$) while ruling out $\ge 20{,}000\text{ K}$ ($+324.3$).
- **Independent SPHEREx Confirmation of `3723361785181985280`**: Previously reported on Dec 4, 2026 (Zenodo `10.5281/zenodo.24805011` and Skydex `dr4-dark-companion-scorecard-3723361785181985280.md`), we independently confirm a $1.683^{+0.105}_{-0.097}\,(\mathrm{stat})\,^{+0.044}_{-0.045}\,(\mathrm{sys})\,M_\odot$ dark companion ($M_{2,5\%,\mathrm{comb}} = 1.509\,M_\odot$) using 12 SPHEREx DR1 bands ($\Delta\mathrm{BIC}_{\mathrm{IR+SPHEREx}} = +1265.3$, $\Delta\mathrm{BIC}_{\mathrm{UV+IR,cons}} = +1263.0$), 693 ZTF epochs (`PHOT_CLEAN`), and 50-transit RVS wobble ($26.1\text{ km/s}$ vs. $16.5\text{ km/s}$ expected).

## Discussion
Honest negative results—showing why archival GALEX fails to unlock dusty Galactic-plane evolved giants and how Gaia RVS catches a $2.67\,M_\odot$ short-period astrometric impostor that fools infrared SEDs—provide essential guardrails for Gaia DR4 compact-object follow-up.
