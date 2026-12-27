# `nihan-mass-lab`

[![Live 3D Observatory](https://img.shields.io/badge/Live%203D%20Observatory-GitHub%20Pages-10B981?style=for-the-badge&logo=githubpages&logoColor=white)](https://namandhakad712.github.io/nihan-mass-lab/) [![Harness Lock](https://img.shields.io/badge/Harness%20SHA--256-5%2F5%20Verified-38BDF8?style=for-the-badge)](harness/harness_lock.sha256) [![Sealed Holdout](https://img.shields.io/badge/40%25%20Sealed%20Holdout-S%20%3D%200.9851%20%7C%200%25%20FPR-F59E0B?style=for-the-badge)](data/holdout_comparison.json)

**Live Interactive 3D Binary Orbit Lab, 568-Star Celestial Sphere, 19-Band GALEX/SPHEREx SED Explorer & Full 262-Target Audit Ledger:** **[https://namandhakad712.github.io/nihan-mass-lab/](https://namandhakad712.github.io/nihan-mass-lab/)**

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

### 3. Top Dark-Companion Finalists (Independent Confirmation of 6012744383779376640 per Stahl 2026 & First Identification of 5923703183421288064)

We report **independent multi-physics confirmation, full Campbell MCMC validation, and SPHEREx DR1 infrared dark-companion confirmation of the Gaia DR4-only binary `6012744383779376640`, whose dark companion was first reported by Stahl (2026, RNAAS; Zenodo `24910217`; our $M_2 = 1.225\,M_\odot$ lies inside his $1.23\text{--}1.48\,M_\odot$ interval), plus the first identification of `5923703183421288064`**, both absent from Gaia DR3 `nss_two_body_orbit`, alongside blind recoveries of Gaia-BHOI-059 (`arXiv:2612.21116`), J2145+2837 (`arXiv:2405.00089`), and two Gaia DR3/DR4 systems (`arXiv:2608.06453`). Systematic $M_2$ error bars propagate a $\pm 7\%$ primary-mass $M_1$ uncertainty via $M_2^3 / (M_1 + M_2)^2 = f_M$:

| Gaia DR4 `source_id` | Classification & Provenance | $G$ (mag) | $M_1$ ($M_\odot$) | $P_{\mathrm{orb}}$ (d) | $e$ | $i$ (deg) | $M_2$ ($M_\odot$, stat & $\pm 7\%$ $M_1$ sys) | $\hat{R}_{\max}$ | RV Gate | $\Delta\mathrm{BIC}_{\mathrm{IR}}$ | 15/15 Controls ($\max \Delta\chi^2$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `6012744383779376640` | **Confirmed — Stahl (2026) priority** (`UNDEFEATED_7GATE_DARK_NS`) | 13.037 | 0.634 | 344.92 | 0.407 | 49.60 | $1.225^{+0.010}_{-0.011}\ (\mathrm{stat})\ ^{+0.034}_{-0.035}\ (\mathrm{sys})$ | 1.034 | `GOLD_JOINT_ASTRO_RV` | +193.98 | 16.92 |
| `5923703183421288064` | **NEW Gaia DR4-only** (`UNDEFEATED_7GATE_DARK_NS`) | 13.839 | 0.807 | 1441.48 | 0.017 | 163.70 | $1.225^{+0.011}_{-0.012}\ (\mathrm{stat})\ ^{+0.037}_{-0.038}\ (\mathrm{sys})$ | 1.032 | `RV_CONSISTENT` | +61.09 | 11.53 |
| `2232326539342829056` | **Blind Recovery: Gaia-BHOI-059** (`arXiv:2612.21116`) | 11.575 | 3.922 | 141.50 | 0.327 | 27.52 | $8.564^{+0.478}_{-0.451}\ (\mathrm{stat})\ ^{+0.229}_{-0.234}\ (\mathrm{sys})$ | 1.124* | `RV_UNAVAILABLE` | +302.38 | 34.50 |
| `1801110822095134848` | **Blind Recovery: J2145+2837** (`arXiv:2405.00089`) | 12.205 | 0.865 | 890.01 | 0.592 | 125.61 | $1.373$ (stat $P_{05}=1.351$) | 1.039 | `GOLD_JOINT_ASTRO_RV` | +96.25 | 6.53 |
| `1581117310088807552` | **Independent Recovery** (`arXiv:2608.06453`) | 14.531 | 0.536 | 933.06 | 0.510 | 160.31 | $1.278$ (stat $P_{05}=1.262$) | 1.029 | `RV_CONSISTENT` | +3557.21 | 10.26 |
| `5446310318525312768` | **RV-Tension Caveat** (`arXiv:2608.06453`) | 10.385 | 1.101 | 886.58 | 0.250 | 68.59 | $1.406$ (stat $P_{05}=1.398$) | 1.033 | `RV_TENSION_WEAK_SIGNAL` | +10.67 | 8.62 |

*\*Note: Gaia-BHOI-059's astrometric-only $\hat{R}_{\max} = 1.124$ reflects the standard $180^\circ$ $(\omega, \Omega)$ orientation degeneracy without RVs, while $M_2$, $P$, $e$, and $i$ remain well-constrained.*

> **Archival UV / X-Ray Constraints & Honest Scientific Caveats:**
> - **GALEX AIS UV constraint on `6012744383779376640`**: Archival GALEX AIS (`II/335/galex_ais`, `GALEX J153424.4-364245`, `FUVexp = NUVexp = 214 s`, proper-motion-aligned to $0.95''$) detects $\mathrm{NUV} = 20.96 \pm 0.21\text{ AB mag}$ ($\mathrm{NUV} - G = 7.92$) with **no FUV detection** ($\mathrm{FUV} > 20.3\text{ AB}$), decisively ruling out a hot young ONe WD ($T_{\mathrm{eff}} > 15{,}000\text{ K}$) up to $A_V = 0.5\text{ mag}$ ($T_{\mathrm{eff}} < 10{,}870\text{ K}$ at $A_V = 0$, $< 12{,}420\text{ K}$ at $A_V = 0.30\text{ mag}$, $< 13{,}720\text{ K}$ at $A_V = 0.50\text{ mag}$). `5923703183421288064` ($|b| = 7.96^\circ$) lies **outside the GALEX AIS/MIS footprint**, and neither target has pointed Swift-UVOT/2SXPS archival coverage. Both targets show red SkyMapper DR4 colors ($u - g = +2.27$ and $+2.61$) and zero eROSITA eRASS1-DE X-ray detections within $30''$ ($L_X < 1.9 \times 10^{29}$ and $< 5.5 \times 10^{29}\text{ erg s}^{-1}$).
> - **WD / NS Boundary**: Both Gaia DR4-only survivors sit at $M_2 = 1.225\,M_\odot$ ($\sim 1.19\text{--}1.26\,M_\odot$ under $\pm 7\%$ $M_1$ systematics), straddling cool/old ultra-massive ONe WDs and dormant low-mass NSs; ground-based high-resolution spectroscopy (to refine $M_1$ and test for faint SB2 lines) and deep UV imaging (`5923703183421288064`) remain essential.
> - **SPHEREx-to-2MASS Cross-Calibration Robustness**: A $\sim 10\text{--}15\%$ zero-point offset between SPHEREx DR1 and 2MASS (`6012744383779376640`) does not alter `DARK_CONFIRMED` ($\Delta\mathrm{BIC}_{\mathrm{IR}} = +194.0$ baseline, $+20.9$ with a 15% per-band floor, $+116.6$ after $+12\%$ SPHEREx rescaling).
> - **SIMBAD Status**: Automated CDS SIMBAD queries returned HTTP `404` (`simbad.cds.unistra.fr`) or timed out (`simbad.cfa.harvard.edu`); both Gaia DR4-only targets carry `NOVELTY_EXTERNAL_CHECK_PENDING` (`pending_archives: ["SIMBAD"]`) even though both are absent from Gaia DR3 `nss_two_body_orbit` (DR3 $\mathrm{RUWE} = 8.35, 8.40$) and clear in NED, HEASARC, eRASS1, VSX, arXiv, and all `2,867` Skydex findings.
> - **Evolved-Giant Conservative Classification**: `169` bright-primary astrometric survivors are classified `ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED` because optical-to-MIR broadband SEDs alone cannot rule out faint main-sequence inner-binary companions around luminous giants.

## Repository Architecture

- **`docs/`**: Live GitHub Pages 3D Observatory (`index.html`, `data/site_payload.json`, and 5 high-DPI visual proof plates in `assets/proofs/`).
- **`src/nihan_mass_lab/`**: Production modules for Gaia DR4 TAP/DataLink access (`gaia_client.py`), SPHEREx DR1 + 2MASS + AllWISE forced spectrophotometry (`spherex_client.py`), multi-archive cross-matching (`archive_client.py`), `PhysicsCleanSolver` (`physics_solver.py`), orbital mechanics & scan-angle harmonic null competition (`orbit_solver.py`, `ir_veto.py`), and the 7-Gate Adversarial Skeptic Critic (`critic.py`).
- **`harness/`**: Cryptographically locked (`harness_lock.sha256`) live-data benchmark suite (`benchmark_catalog.parquet`, `benchmark_epochs.npz`, `benchmark_seds.parquet`, `injection_suite.py`, `evaluate.py`).
- **`scripts/`**: End-to-end Phase 3 execution scripts (`evaluate_holdout.py`, `run_discovery_sweep.py`, `run_critic_stage_b2_finalize.py`, `generate_dashboards.py`, `generate_skydex_bundle.py`).
- **`data/`**: Verified outputs (`holdout_comparison.json`, `holdout_champion_predictions.parquet`, `discovery_scored.parquet`, `discovery_scored_summary.csv`, `critic_audit_summary.csv`).
- **`dashboard/`**: Standalone interactive HTML dashboards (`benchmark_holdout_dashboard.html`, `discovery_sky_dashboard.html`, `critic_audit_dashboard.html`, `evolution_search_report.html`).
- **`findings/`**: Officially `macrogrants/skydex/scripts/check_finding.py`-verified PR bundles:
  - `findings/gaia-dr4-spherex-6012744383779376640-compact-binaries.md` (+ `findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/`)
  - `findings/gaia-dr4-spherex-channel0-cl2-falsification-audit.md` (+ `findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit/`)
- **`tests/`**: Full unit & integration test suite (`20/20` passing via `pytest -v`).

## Quickstart & Reproducibility

```bash
pip install -e .
pytest -v
(cd harness && sha256sum -c harness_lock.sha256)
python3 findings/code/gaia-dr4-spherex-6012744383779376640-compact-binaries/analyze.py
python3 findings/code/gaia-dr4-spherex-channel0-cl2-falsification-audit/analyze.py
```
