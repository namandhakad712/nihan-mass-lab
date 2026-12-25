# `nihan-mass-lab`

Falsification-first autonomous discovery engine for identifying dormant stellar-mass black holes ($M_2 > 3.0\,M_\odot$) and neutron stars ($M_2 > 1.2\,M_\odot$) in wide orbits by cross-fusing **ESA Gaia DR4** epoch astrometry and radial velocities with **NASA IRSA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\text{m}$) forced spectrophotometry.

## Architecture

- **`src/nihan_mass_lab/`**: Core production modules for Gaia DR4 TAP/DataLink access, SPHEREx DR1 EPSF-weighted forced photometry, multi-archive cross-matching (2MASS, AllWISE, GALEX, SIMBAD, VSX), Keplerian Thiele–Innes + Campbell MCMC orbit solving with explicit scan-angle harmonic null-hypothesis competition, and composite single-star vs. twin-inner-binary $\Delta\text{BIC}_{\text{IR}}$ dark-companion vetoes.
- **`harness/`**: Cryptographically locked (`harness_lock.sha256`) live-data benchmark suite (`benchmark_catalog.parquet`, `benchmark_epochs.npz`, `benchmark_seds.parquet`, `injection_suite.py`, `evaluate.py`) strictly split **60% optimization / 40% sealed holdout** and strictly excluding Gaia DR4's 29 `confidence_level = 2` unrefuted candidates.
- **`scripts/`**: Parallelized benchmark extraction, Computational Discovery starter notebook generator, 3-channel full-sky discovery sweep (`Channel 0`: DR4 `confidence_level = 2` candidates; `Channel A`: DPAC-missed high-RUWE/high-eccentricity/long-period stars; `Channel B`: filtered `gaiadr4.nss_masses`), Adversarial Skeptic Critic audit, and `macrogrants/skydex`-compatible PR exporter.
- **`dashboard/`**: Interactive HTML dashboards following the Co-Scientist Workbench Design System.
- **`findings/`**: Validated discovery bundles formatted for `macrogrants/skydex` (only populated if undefeated survivors clear every falsification gate).

## Quickstart

```bash
pip install -e .
pytest -q
python3 harness/evaluate.py --split holdout
```
