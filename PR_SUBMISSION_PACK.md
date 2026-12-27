# `macrogrants/skydex` Draft PR Submission Pack

> **Why this pack was generated:** The configured fine-grained GitHub PAT is scoped strictly to `namandhakad712/nihan-mass-lab` (`POST /repos/macrogrants/skydex/forks` returned HTTP `403 — Resource not accessible by personal access token`). Both finding bundles in this repository have already passed `macrogrants/skydex`'s official `scripts/check_finding.py` with **exit code 0**, standalone `analyze.py` reproducibility checks, and `20/20` unit tests.

Use the copy-paste commands below (requires GitHub CLI `gh` authenticated with a standard account login, or fork via GitHub web UI) to open both Draft PRs on `macrogrants/skydex` in ~30 seconds. Opening as **Draft** immediately triggers Skydex's GitHub Actions `check-finding.yml` runner (including live SIMBAD cross-checks from GitHub's network).

---

## 1. One-Shot Copy-Paste Submission Script (Both Draft PRs)

```bash
# 0. Clone nihan-mass-lab and fork macrogrants/skydex
git clone https://github.com/namandhakad712/nihan-mass-lab.git
gh repo fork macrogrants/skydex --clone --remote
cd skydex
git checkout main && git pull upstream main

# ------------------------------------------------------------------
# PR #1: Two New Gaia DR4-Only Compact-Object Binaries
# ------------------------------------------------------------------
git checkout -b finding/gaia-dr4-spherex-6012744383779376640-compact-binaries
cp ../nihan-mass-lab/findings/gaia-dr4-spherex-6012744383779376640-compact-binaries.md findings/
mkdir -p findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries
cp -r ../nihan-mass-lab/findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/* \
      findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/

python3 scripts/check_finding.py findings/gaia-dr4-spherex-6012744383779376640-compact-binaries.md

git add findings/gaia-dr4-spherex-6012744383779376640-compact-binaries.md \
        findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/
git commit -m "finding: Gaia DR4 + SPHEREx DR1 confirmation of two DR4-only dark compact binaries"
git push -u origin finding/gaia-dr4-spherex-6012744383779376640-compact-binaries

gh pr create --repo macrogrants/skydex --draft \
  --title "Finding: Multi-physics identification and SPHEREx DR1 dark-companion confirmation of two Gaia DR4-only compact-object binaries (6012744383779376640 & 5923703183421288064)" \
  --body-file ../nihan-mass-lab/PR_SUBMISSION_PACK.md

# ------------------------------------------------------------------
# PR #2: Channel 0 CL2 Black-Hole Falsification Audit (26/29 Refuted)
# ------------------------------------------------------------------
git checkout main
git checkout -b finding/gaia-dr4-spherex-channel0-cl2-falsification-audit
cp ../nihan-mass-lab/findings/gaia-dr4-spherex-channel0-cl2-falsification-audit.md findings/
mkdir -p findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit
cp -r ../nihan-mass-lab/findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit/* \
      findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit/

python3 scripts/check_finding.py findings/gaia-dr4-spherex-channel0-cl2-falsification-audit.md

git add findings/gaia-dr4-spherex-channel0-cl2-falsification-audit.md \
        findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit/
git commit -m "finding: 7-gate falsification audit of all 29 Gaia DR4 CL2 BH candidates (26/29 refuted)"
git push -u origin finding/gaia-dr4-spherex-channel0-cl2-falsification-audit

gh pr create --repo macrogrants/skydex --draft \
  --title "Finding: 7-gate multi-wavelength falsification audit of all 29 Gaia DR4 CL2 black-hole candidates (26/29 refuted; blind recovery of Gaia-BHOI-059)" \
  --body "See Section 3 of PR_SUBMISSION_PACK.md below."
```

---

## 2. Pre-Written PR #1 Title & Description

**Branch:** `finding/gaia-dr4-spherex-6012744383779376640-compact-binaries`  
**Title:** `Finding: Multi-physics identification and SPHEREx DR1 dark-companion confirmation of two Gaia DR4-only compact-object binaries (6012744383779376640 & 5923703183421288064)`

**Body:**
```markdown
### Summary
First multi-physics identification, full Campbell MCMC validation, and NASA SPHEREx DR1 infrared dark-companion confirmation of two previously unstudied Gaia DR4-only compact-object binaries absent from Gaia DR3 `nss_two_body_orbit`:

- **`Gaia DR4 6012744383779376640`** ($G = 13.04$, $d = 175.9\text{ pc}$): $P = 344.92\text{ d}$, $e = 0.407$, $i = 49.6^\circ$, $M_2 = 1.225^{+0.010}_{-0.011}\ (\mathrm{stat})\ ^{+0.034}_{-0.035}\ (\mathrm{sys})\,M_\odot$ ($\pm 7\%$ $M_1$ systematic), live Gaia DR4 `AstroSpectroSB1` $1.1\sigma$ RV match ($K_{1,\mathrm{obs}} = 21.59 \pm 1.02\text{ km/s}$ vs. $20.50\text{ km/s}$ pred), 19-band SED $\Delta\mathrm{BIC}_{\mathrm{IR}} = +194.0$, 15/15 field controls cleared ($\max \Delta\chi^2 = 16.9$ vs. target $108{,}914$), archival GALEX AIS (`II/335/galex_ais`) $\mathrm{NUV} = 20.96 \pm 0.21\text{ AB}$ and $\mathrm{FUV} > 20.3\text{ AB}$ ruling out a hot young ONe WD ($T_{\mathrm{eff}} > 15{,}000\text{ K}$), and eRASS1-DE $L_X < 1.85 \times 10^{29}\text{ erg/s}$.
- **`Gaia DR4 5923703183421288064`** ($G = 13.84$, $d = 302.8\text{ pc}$): $P = 1441.48\text{ d}$, $e = 0.017$, $i = 163.7^\circ$, $M_2 = 1.225^{+0.011}_{-0.012}\ (\mathrm{stat})\ ^{+0.037}_{-0.038}\ (\mathrm{sys})\,M_\odot$, 19-band SED $\Delta\mathrm{BIC}_{\mathrm{IR}} = +61.1$, 15/15 field controls cleared ($\max \Delta\chi^2 = 11.5$ vs. target $313{,}373$), SkyMapper DR4 red $u-g = +2.61$, outside GALEX AIS/MIS footprint ($|b| = 7.96^\circ$), eRASS1-DE $L_X < 5.49 \times 10^{29}\text{ erg/s}$.

### Interactive 3D Observatory & Visual Proof Plates
- **Live 3D Observatory & Proof Atlas:** https://namandhakad712.github.io/nihan-mass-lab/
- **Full Source Repository & SHA-256 Locked Harness:** https://github.com/namandhakad712/nihan-mass-lab

### Validation Checklist
- [x] `python3 scripts/check_finding.py findings/gaia-dr4-spherex-6012744383779376640-compact-binaries.md` — **exit code 0**
- [x] Standalone `analyze.py` deterministic reproduction — **exit code 0**
- [x] SPHEREx-to-2MASS 10–15% cross-calibration stress test included (`DARK_CONFIRMED` invariant)
- [x] Honest WD/NS boundary caveat and SIMBAD pending-check disclosure noted (GitHub Actions runner can confirm SIMBAD live)
```

---

## 3. Pre-Written PR #2 Title & Description

**Branch:** `finding/gaia-dr4-spherex-channel0-cl2-falsification-audit`  
**Title:** `Finding: 7-gate multi-wavelength falsification audit of all 29 Gaia DR4 CL2 black-hole candidates (26/29 refuted; blind recovery of Gaia-BHOI-059)`

**Body:**
```markdown
### Summary
Systematic 7-gate adversarial falsification audit of all **29** Gaia DR4 `confidence_level = 2` (`channel_0`) black-hole candidates using Campbell MCMC, Gaia epoch photometry, 20-fold LOTO + 200-trial bootstrap, 19-band SPHEREx DR1 + 2MASS + AllWISE SED modeling, 15" optical blend cone checks, and 15 matched field-star controls:

- **26 / 29 (89.7%) Refuted as Astrophysical or Systematic Impostors:** 16 with SPHEREx+IR luminous companion excess (including 3 confirmed eclipsing triples in Gaia DR4 epoch photometry), 9 failing LOTO / blend / MCMC stability gates, and 1 optical `fluxratio = 0.31` luminous triple.
- **2 / 29 (6.9%) Conservative `SED_UNCONSTRAINED` Giants:** Bright evolved primaries requiring multi-epoch radial-velocity spectroscopy.
- **1 / 29 (3.4%) Sole Dark-Confirmed Black Hole:** Blind astrometric recovery of **`Gaia DR4 2232326539342829056` (`Gaia-BHOI-059`)** at $M_2 = 8.56^{+0.48}_{-0.45}\ (\mathrm{stat})\ ^{+0.23}_{-0.23}\ (\mathrm{sys})\,M_\odot$, $P = 141.50\text{ d}$, $i = 27.52^\circ$, $\Delta\mathrm{BIC}_{\mathrm{IR}} = +302.4$, and 0.9267 d g-mode pulsation matching published HERMES RV confirmation (`arXiv:2612.21116`, $M_2 = 8.4^{+0.6}_{-0.5}\,M_\odot$, $i \approx 27.4^\circ$).

### Interactive 3D Observatory & Visual Proof Plates
- **Live 3D Observatory & Channel 0 Falsification Atlas:** https://namandhakad712.github.io/nihan-mass-lab/
- **Full Source Repository:** https://github.com/namandhakad712/nihan-mass-lab

### Validation Checklist
- [x] `python3 scripts/check_finding.py findings/gaia-dr4-spherex-channel0-cl2-falsification-audit.md` — **exit code 0**
- [x] Standalone `analyze.py` deterministic reproduction — **exit code 0**
- [x] Transparency note included for Gaia-BHOI-059's astrometric-only $\hat{R}_{\max} = 1.124$ ($\omega/\Omega$ $180^\circ$ degeneracy without RVs)
```
