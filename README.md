# `nihan-mass-lab`

Falsification-first autonomous discovery engine for identifying dormant stellar-mass black holes ($M_2 > 3.0\,M_\odot$) and neutron stars ($M_2 > 1.2\,M_\odot$) in wide binary orbits by cross-fusing **ESA Gaia DR4** epoch astrometry, radial velocities, and epoch photometry with **NASA IRSA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\text{m}$), 2MASS, and AllWISE forced spectrophotometry.

## Phase 3 Breakthrough Highlights

### 1. Zero-Leakage Sealed 40% Holdout Verification ($N = 65$)

The benchmark harness (`harness/harness_lock.sha256`, SHA-256 `314ea5126216be4a4059f5c09c740644db7914dfdcbc6463cc896df44c771919`, verified `5/5 OK`) enforces a strict 60% optimization ($N = 97$) / 40% sealed holdout ($N = 65$) split that excludes all 29 Gaia DR4 `confidence_level = 2` candidates. Calibrated solely on the 60% optimization split, `v2_physics_clean` (`src/nihan_mass_lab/physics_solver.py`) eliminates false positives on the sealed holdout (`0/37` impostor FPR):

| Solver | Composite $S$ (Holdout) | PR-AUC | ROC-AUC | $F_{0.5}$ | Param Recovery | Impostor FPR ($n=37$) | Total CPU Time (162 stars, s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0` Starter Baseline | 0.7091 | 0.9749 | 0.9759 | 0.7447 | 0.8214 | 0.3243 | 85.8 |
| `v1_cand332` (CD Champion, 349 evals) | 0.8390 | 0.9609 | 0.9575 | 0.8654 | 0.8214 | 0.1351 | 2318.9 |
| **`v2_physics_clean` (Production)** | **0.9851** | **0.9860** | **0.9826** | **0.9926** | **0.9643** | **0.0000** | **289.0** |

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

### 3. Top Dark-Companion Finalists (5 Overall 7-Gate Survivors + 1 RV-Tension Caveat)

| Gaia DR4 `source_id` | Classification & Provenance | $G$ (mag) | $M_1$ ($M_\odot$) | $P_{\mathrm{orb}}$ (d) | $e$ | $i$ (deg) | $M_2$ med / 5% ($M_\odot$) | $\hat{R}_{\max}$ | RV Gate | $\Delta\mathrm{BIC}_{\mathrm{IR}}$ | 15/15 Controls ($\max \Delta\chi^2$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `6012744383779376640` | **NEW Gaia DR4-only** (`UNDEFEATED_7GATE_DARK_NS`) | 13.037 | 0.634 | 344.92 | 0.407 | 49.60 | 1.225 / 1.208 | 1.034 | `GOLD_JOINT_ASTRO_RV` | +193.98 | 16.92 |
| `5923703183421288064` | **NEW Gaia DR4-only** (`UNDEFEATED_7GATE_DARK_NS`) | 13.839 | 0.807 | 1441.48 | 0.017 | 163.70 | 1.225 / 1.206 | 1.032 | `RV_CONSISTENT` | +61.09 | 11.53 |
| `2232326539342829056` | **Blind Recovery: Gaia-BHOI-059** (`arXiv:2612.21116`) | 11.575 | 3.922 | 141.50 | 0.327 | 27.52 | 8.564 / 7.867 | 1.124 | `RV_UNAVAILABLE` | +302.38 | 34.50 |
| `1801110822095134848` | **Blind Recovery: J2145+2837** (`arXiv:2405.00089`) | 12.205 | 0.865 | 890.01 | 0.592 | 125.61 | 1.373 / 1.351 | 1.039 | `GOLD_JOINT_ASTRO_RV` | +96.25 | 6.53 |
| `1581117310088807552` | **Independent Recovery** (`arXiv:2608.06453`) | 14.531 | 0.536 | 933.06 | 0.510 | 160.31 | 1.278 / 1.262 | 1.029 | `RV_CONSISTENT` | +3557.21 | 10.26 |
| `5446310318525312768` | **RV-Tension Caveat** (`arXiv:2608.06453`) | 10.385 | 1.101 | 886.58 | 0.250 | 68.59 | 1.406 / 1.398 | 1.033 | `RV_TENSION_WEAK_SIGNAL` | +10.67 | 8.62 |

> **Honest Physical & Archival Caveats:**
> - Both brand-new Gaia DR4-only survivors (`6012744383779376640` and `5923703183421288064`) sit at $M_2 \approx 1.225\,M_\odot$ on the **ultra-massive ONe white dwarf / low-mass neutron star boundary** and require ground-based high-resolution spectroscopy and UV/X-ray follow-up to separate a low-mass NS from an ultra-massive WD.
> - Automated CDS SIMBAD queries returned HTTP `404` during the audit; both novel Gaia DR4-only targets carry `NOVELTY_EXTERNAL_CHECK_PENDING` (`pending_archives: ["SIMBAD"]`) even though both are absent from Gaia DR3 `nss_two_body_orbit` and clear in NED, HEASARC, VSX, Skydex, and arXiv.
> - `169` evolved-giant / bright-primary astrometric survivors are conservatively classified `ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED` because SPHEREx/2MASS/WISE broadband SEDs alone cannot rule out faint main-sequence inner-binary companions around luminous giants.

## Repository Architecture

- **`src/nihan_mass_lab/`**: Production modules for Gaia DR4 TAP/DataLink access (`gaia_client.py`), SPHEREx DR1 + 2MASS + AllWISE forced spectrophotometry (`spherex_client.py`), multi-archive cross-matching (`archive_client.py`), `PhysicsCleanSolver` (`physics_solver.py`), orbital mechanics & scan-angle harmonic null competition (`orbit_solver.py`, `ir_veto.py`), and the 7-Gate Adversarial Skeptic Critic (`critic.py`).
- **`harness/`**: Cryptographically locked (`harness_lock.sha256`) live-data benchmark suite (`benchmark_catalog.parquet`, `benchmark_epochs.npz`, `benchmark_seds.parquet`, `injection_suite.py`, `evaluate.py`).
- **`scripts/`**: End-to-end Phase 3 execution scripts (`evaluate_holdout.py`, `run_discovery_sweep.py`, `run_critic_stage_b2_finalize.py`, `generate_dashboards.py`, `generate_skydex_bundle.py`).
- **`data/`**: Verified outputs (`holdout_comparison.json`, `holdout_champion_predictions.parquet`, `discovery_scored.parquet`, `discovery_scored_summary.csv`, `critic_audit_summary.csv`).
- **`dashboard/`**: Standalone interactive HTML dashboards (`benchmark_holdout_dashboard.html`, `discovery_sky_dashboard.html`, `critic_audit_dashboard.html`, `evolution_search_report.html`).
- **`findings/`**: Strictly validated `macrogrants/skydex`-compatible PR bundles:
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
