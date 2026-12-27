# Wave 3 Complete-Sky Gaia DR4 + SPHEREx DR1 Falsification & Completeness Audit

**Branch:** `wave3/archival-rv-and-deep-ns-sweep`  
**Headline Verdict:** **0 new Wave 3 GOLD survivors** passed all 7 strict epoch-astrometry + SPHEREx DR1 falsification gates across **100% of the remaining unscanned Gaia DR4 strict main-sequence compact-binary sky** (`427` targets harvested; `14` strictly novel finalists evaluated with live SPHEREx DR1; `6` `DARK_CONFIRMED` finalists tested with full live Gaia DR4 DataLink `EPOCH_ASTROMETRY` + `EPOCH_PHOTOMETRY`). Two faint K-dwarf systems (`5486406346493956096` and `441882251351598336`) achieved $\Delta\mathrm{BIC}_{\mathrm{IR}} > +1{,}280$ and $M_{2,p05} > 1.49\,M_\odot$ with converged 4-chain MCMC ($\hat{R} \le 1.015$), but missed the pre-registered `25%` 20-fold LOTO mass-stability gate at **`27.72%`** and **`27.44%`** and are cleanly classified as **Wave 3 SILVER Watchlist** rather than promoted to GOLD.

This complete-sky null result establishes that the **Wave 1 (`5923703183421288064`, `6012744383779376640`)** and **Wave 2C GOLD (`2244790053399892608`, `5400670862165771008`)** discoveries are genuinely rare, near-complete outliers in the Gaia DR4 main-sequence dark-companion population.

---

## 1. Exact Gaia DR4 Full-Sky Census (`gaiadr4.nss_masses` ⋈ `nss_two_body_orbit`)

Live ESA Gaia DR4 TAP census across the entire sky for `solution_type IN ('Orbital', 'AstroSpectroSB1')`:

| Sky Census Stage | Filter Condition | Systems Remaining |
| :--- | :--- | ---: |
| 1. All massive NSS companions | `m2 >= 1.40 Msun` | `24,876` |
| 2. Low-mass / solar-type primary | `+ m1 <= 1.25 Msun` | `5,839` |
| 3. Main-sequence luminosity cut | `+ M_G > 3.2` | `2,917` |
| 4. Strict dark flux-ratio ceiling | `+ fluxratio IS NULL OR fluxratio < 0.05` | `530` |
| 5. Clean orbital goodness-of-fit | `+ nss_two_body_orbit.gof < 5.0` | **`487`** |

Excluding all `1,208` previously scanned Wave 1, Wave 2, and benchmark systems plus Gaia DR3 `nss_two_body_orbit`, Wave 3 harvested **`100%` of the remaining strict unscanned population (`119` targets: `33` Tier 1 `m2 >= 2.0`, `86` Tier 2 `1.40 <= m2 < 2.0`)**, augmented by `32` bright early-F systems (`1.25 < m1 <= 1.45`, `fluxratio < 0.05`, `G <= 14.5`, Tier 3) and `276` intermediate `0.05 <= fluxratio < 0.25` systems (Tiers 4–5), totaling **`427` unscanned Gaia DR4-only targets** (`data/wave3_1000_catalog.parquet`).

---

## 2. Stage 2 Broad Multi-Archive Screening & Official BH/Skydex Deduplication

All `427` targets were cross-matched against VizieR Gaia DR3 `I/357/tbooc` (`2.5"` cone: `0` hits), 2MASS, AllWISE, GALEX AIS, IRSA SFD dust, live Skydex (`51,535` repository paths: `7` excluded), published Dec 2026 Gaia BH1–BH37 arXiv preprints (`10` excluded), and ESA's official `gaiadr4.bh_two_body_orbit` table (`126` rows: matched and excluded all `5` remaining `m2 > 3.5 Msun` systems — `6851959003182381312`, `3799849517726932864`, `2247415034332353024`, `5265852285425304064`, and `1651408469977709824` — confirmed as official refuted `confidence_level = 3` `Gaia-BHOI-122/069/060/089/034`).

This yielded **`14` strictly novel finalists** (`data/wave3_novel14_sed_audit.csv`), for which live NASA IRSA SPHEREx DR1 spectra (`8–12` bands each) and SFD $E(B-V)$ ceilings were fetched.

### Key Astrophysical Finding on Bright Early-F Primaries (`Tier 3`, $G = 11.8\text{--}13.7$)
All four recovered bright early-F candidates (`3955957835041869952`, `2054513381467711232`, `5222132267128185472`, `2063534599488783104`) returned `SED_UNCONSTRAINED` ($\Delta\mathrm{BIC}_{\mathrm{IR}} \in [-0.99, +0.43]$). For a luminous $1.35\text{--}1.44\,M_\odot$ primary ($M_G \approx 2.5\text{--}3.1$), an equal-mass inner twin MS binary ($0.75 + 0.75\,M_\odot$) contributes only $\sim 5\text{--}8\%$ of optical-IR flux — below the `10%` SPHEREx cross-calibration floor. Photometric dark-companion confirmation is therefore physically decisive primarily for K/G-dwarf primaries ($M_1 \le 1.15\,M_\odot$), whereas bright F-star candidates require optical SB2 spectroscopy rather than IR photometry.

---

## 3. Stage 3 Live 7-Gate Epoch Verification Results (`6 DARK_CONFIRMED` Finalists)

Full metrics from `data/wave3_epoch_verification.csv` and `data/wave3_epoch_verification.json`:

| Gaia DR4 `source_id` | $G$ (mag) | $M_1$ ($M_\odot$) | $M_{2,\mathrm{med}}$ ($M_\odot$) | $M_{2,p05,\mathrm{comb}}$ ($M_\odot$) | $M_{2,p05,\mathrm{iso}}$ ($M_\odot$) | $P$ (d) | $\hat{R}_{\max}$ | $\sigma_{\mathrm{jit}}$ (mas) | $\Delta\mathrm{BIC}_{\mathrm{IR}}$ | LOTO $\Delta M_2$ (%) | Wave 3 Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `5486406346493956096` | `16.573` | `0.708` | `2.015` | `1.552` | `1.443` | `79.86` | `1.0015` | `0.0672` | `+2285.51` | `27.72%` | **SILVER Watchlist** (`FAIL_LOTO > 25%`) |
| `441882251351598336` | `17.772` | `0.805` | `1.860` | `1.498` | `1.492` | `1024.48` | `1.0144` | `0.0184` | `+1284.31` | `27.44%` | **SILVER Watchlist** (`FAIL_LOTO > 25%`) |
| `398878015123536000` | `16.563` | `0.618` | `1.869` | `1.435` | `1.416` | `470.58` | `1.3768` | `0.0141` | `+3335.39` | `207.95%` | **REJECTED** ($\hat{R} > 1.05$ + LOTO blowup) |
| `5311042724422531200` | `17.601` | `0.696` | `1.632` | `1.270` | `1.249` | `1089.39` | `1.0076` | `0.0182` | `+99.69` | `24.83%` | **REJECTED** ($M_{2,p05} < 1.40\,M_\odot$, WD-compatible) |
| `5700697039585140608` | `16.668` | `0.687` | `1.425` | `1.238` | `1.237` | `1403.11` | `1.0136` | `0.0153` | `+51.06` | `18.98%` | **REJECTED** ($M_{2,p05} < 1.40\,M_\odot$, WD-compatible) |
| `4770028818248089984` | `16.539` | `0.616` | `1.504` | `1.189` | `1.106` | `84.35` | `1.0147` | `0.0235` | `+1022.79` | `15.99%` | **REJECTED** ($M_{2,p05} < 1.40\,M_\odot$, WD-compatible) |

All 6 targets passed `boot_pass = 1`, `splithalf_pass = 1`, `gaia_phot_verdict = PHOT_CLEAN`, and `bright_blend_6arcsec = 0`, confirming that the **20-fold LOTO jackknife (`<= 25%`)** and **combined Stat+Sys $M_{2,p05} \ge 1.40\,M_\odot$** gates provide sharp, physical discrimination against single-transit leverage and massive ONe white-dwarf impostors.

* **Visual Summary:** `docs/assets/proofs/wave3_sky_completeness_funnel.png` (`.svg`)
* **Archival RV Hunt Audit:** `data/wave3_archival_rv_hunt.csv` (`20/20` spectroscopic archives OK, `0` archival spectra within `5"` for all 5 Wave 1/2C targets).
