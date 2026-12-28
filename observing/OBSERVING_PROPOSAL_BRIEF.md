# 2027 Ground-Based Spectroscopic Follow-Up Observing Package (`nihan-mass-lab` Wave 3)

**Program Title:** *Rapid Two-Epoch Radial-Velocity Confirmation and SB2 Veto of Gaia DR4 + SPHEREx DR1 Super-Chandrasekhar Dark-Companion Binaries*  
**Archival Spectroscopy Pre-Check:** `20 / 20` public spectroscopic archives queried within `5"` (`LAMOST DR9/DR10`, `DESI DR1`, `SDSS-V / APOGEE / BOSS`, `GALAH DR4`, `RAVE DR6`, `ESO Phase 3 TAP`, `Keck KOA`, plus `VizieR` spectroscopic catalogs) returned **0 archival spectra** for all five Wave 1 & Wave 2C targets (`data/wave3_archival_rv_hunt.csv`). Ground-based radial velocities are therefore the single decisive physical measurement needed to move these astrometric+IR discoveries from **7-Gate GOLD Candidates** to **Spectroscopically Confirmed Compact Objects**.

**Prior-art cross-designations (correction pass, 2026-12-28):** `2244790053399892608` = **ELG-6** and `5400670862165771008` = **ELG-7** in F. Elghamry's AI-agent swarm catalog (`github.com/pharaouk/elg-discoveries`, Dec 10, 2026; ELG-6 subsequently withdrawn). Our contribution is independent live epoch-astrometry verification (74/86 transits) plus the exact 2027 quadrature ephemerides below. Varun Mathur's independent Dec 13, 2026 recheck (doi:[10.5281/zenodo.25157475](https://doi.org/10.5281/zenodo.25157475)) reports a period-free 3σ mass floor ≤ $1.38\,M_\odot$ for the ELG compact-object set — the 2027 RV swing measurements requested here are the decisive test of that tension. `5923703183421288064` has **0 prior hits** and remains a genuine first identification.

---

## 1. Scientific Rationale & Decisive Observable Tests

Our 7-gate Gaia DR4 `EPOCH_ASTROMETRY` + `EPOCH_PHOTOMETRY` + NASA SPHEREx DR1 infrared SED verification (`Wave 1` and `Wave 2C`) identified dormant dark companions whose minimum dynamical masses exceed the Chandrasekhar limit (`1.40 Msun`) without luminous main-sequence companions ($\Delta\mathrm{BIC}_{\mathrm{IR}} \ge +194$). Only **2 to 4 medium-resolution optical spectra** ($R \ge 4{,}000\text{--}8{,}000$, $\sigma_{\mathrm{RV}} \le 1\text{--}2\text{ km s}^{-1}$) per target are required to settle four open astrophysical questions simultaneously:

1. **Direct Keplerian $K_1$ & $180^\circ$ Astrometric Sign Break:** Pure astrometry leaves an exact $(\omega, \Omega) \leftrightarrow (\omega + \pi, \Omega + \pi)$ reflection degeneracy. **Two spectra taken near opposite 2027 quadratures ($Q^+$ and $Q^-$)** directly measure the invariant peak-to-peak radial-velocity swing $2K_1$ (up to `65.2 km/s` for `2244790053399892608` and `45.7 km/s` for `5400670862165771008`), break the $180^\circ$ sign ambiguity, and collapse the inclination/mass uncertainty.
2. **SB2 / Hierarchical Luminous Inner-Binary Veto:** Cross-correlation functions (CCFs) at quadrature directly test for secondary absorption lines from any faint twin main-sequence inner binary missed by optical-IR photometry.
3. **Resolving the `2.795 d` TESS Photometric Period on `2244790053399892608`:** Testing Li I $\lambda 6708$, H$\alpha$ emission, $v\sin i$, and a short 1-day baseline RV check separates (a) TESS `21"/px` field-star blend, (b) genuine stellar youth ($< 200\text{ Myr}$, which would strongly disfavor an ancient cooled double white dwarf and favor a young neutron star), and (c) a synchronized `2.795 d` inner M-dwarf triple on the luminous G-dwarf primary.
4. **Cool Inner Double White Dwarf (WD+WD) Caveat:** While no optical-IR SED can exclude a dynamically stable cool WD+WD inner binary (`~0.95 + 0.95 Msun`), confirming $v\sin i$, primary metallicity $[\mathrm{Fe/H}]$, $\log g$, and $T_{\mathrm{eff}}$ fixes $M_1$ to $\pm 3\%$ (eliminating the $\pm 7\%$ photometric systematic) and establishes whether `2244790053399892608` ($P = 67.43\text{ d}$, $a_{\mathrm{out}} = 0.46\text{ AU}$) and `5400670862165771008` ($P = 423.10\text{ d}$) sit cleanly above `1.40 Msun` under an isotropic $\cos i$ prior.

---

## 2. Target Coordinates, Ephemeris Verification & 2027 Observatory Summary

All orbital ephemerides were propagated forward into **calendar year 2027 (`MJD 61406.0–61771.0`)** from `2,800` posterior draws of our 4-chain collapsed block-Gibbs Campbell MCMC fit to live Gaia DR4 `EPOCH_ASTROMETRY` (`scripts/wave3_task_b_observing_2027.py`), loading exact canonical primary masses ($M_1$) and parallax zero-points directly from `data/wave2c_epoch_verification.json` and Wave 1 `summary.json`. Periastron phase cross-checks against ESA's official `gaiadr4.nss_two_body_orbit.t_periastron` agree to **`-0.00 ± 0.68 d`** (`6012744383779376640`), **`-0.37 ± 5.36 d`** (`2244790053399892608`), and **`+3.44 ± 14.96 d`** (`5400670862165771008`). *(Note: `5923703183421288064` is nearly circular with $e = 0.019$, so its periastron angle $\omega$ is weakly constrained with $\hat{R}_{\max} = 1.074$, while its 2027 orbital velocity drift remains tightly predicted at `4.52 km/s`.)*

| Gaia DR4 `source_id` | Discovery Tier | RA / Dec (ICRS J2017.5) | $G$ / $BP-RP$ (mag) | Canonical $M_1$ / $M_2$ ($M_\odot$) | $P$ (d) | $e$ | $K_1$ (km s$^{-1}$) | 2027 RV Swing (km s$^{-1}$) | Systemic RV $\gamma_{\mathrm{Gaia}}$ (km s$^{-1}$) | Prime 2027 Facilities (Airmass < 2.0) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`2244790053399892608`** | **Wave 2C GOLD #1** | `20h13m28.1s +64d39m59.5s` (`303.367060, +64.666533`) | `15.230` / `1.059` | `0.922` / **`1.954`** | `67.427 ± 0.061` | `0.201` | `35.53 ± 5.32` | **`65.17`** | `-20.82 ± 4.73` | **ARIES 3.6m DOT**, **IIA 2m HCT**, **Palomar 5m**, **Keck 10m** |
| **`5400670862165771008`** | **Wave 2C GOLD #2** | `11h07m18.0s -36d06m52.4s` (`166.824955, -36.114552`) | `16.314` / `1.017` | `0.759` / **`1.797`** | `423.100 ± 1.662` | `0.321` | `24.24 ± 2.54` | **`45.71`** | Not measured by Gaia RVS | **ESO VLT 8.2m**, **Keck 10m** (Jan–May, Dec) |
| **`5923703183421288064`** | **Wave 1 GOLD** | `17h05m41.5s -54d14m29.2s` (`256.423029, -54.241435`) | `13.839` / `1.356` | `0.807` / **`1.225`** | `1435.72 ± 4.56` | `0.019` | `4.03 ± 0.40` | **`4.52`** | `+39.32 ± 1.22` | **ESO VLT 8.2m** (ESPRESSO / UVES) |
| `6012744383779376640` | Wave 1 (*Stahl 2026 indep.*) | `15h34m24.4s -36d42m46.6s` (`233.601703, -36.712937`) | `13.037` / `1.240` | `0.634` / **`1.225`** | `344.893 ± 0.119` | `0.408` | `20.63 ± 0.21` | **`41.22`** | `+16.55` (DR4 NSS) | **ESO VLT 8.2m**, **Keck 10m** (Feb–Jul) |

---

## 3. Exact 2027 Dark-Time Observatory Visibility Windows (Airmass < 2.0, Sun Alt < -18°)

| Target | ARIES 3.6m DOT (Devasthal, `29.36°N`) | IIA 2m HCT (Hanle, `32.78°N`) | Palomar 5m Hale (`33.36°N`) | Keck 10m (Maunakea, `19.83°N`) | ESO VLT 8.2m (Paranal, `24.63°S`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`2244790053399892608`** | **2027-03-09 to 2027-12-14** (`8.0 h/nt`, min am `1.23`) | **2027-03-04 to 2027-12-24** (`8.0 h/nt`, min am `1.18`) | **2027-02-22 to 2027-12-29** (`8.0 h/nt`, min am `1.17`) | **2027-04-08 to 2027-11-29** (`8.0 h/nt`, min am `1.41`) | Unobservable (`max alt 0.6°`) |
| **`5400670862165771008`** | Unobservable (`min am 2.42`, `max alt 24.4°`) | Unobservable (`min am 2.80`, `max alt 21.0°`) | Unobservable (`min am 2.87`, `max alt 20.4°`) | **2027-01-03 to 2027-05-13; 2027-12-19 to 2027-12-29** (`3.0 h/nt`, min am `1.80`) | **2027-01-03 to 2027-07-12; 2027-11-24 to 2027-12-29** (`9.0 h/nt`, min am `1.02`) |
| **`5923703183421288064`** | Unobservable (`min am 9.02`, `max alt 6.4°`) | Unobservable (`max alt 2.9°`) | Unobservable (`max alt 2.4°`) | Unobservable (`min am 3.65`, `max alt 15.9°`) | **2027-02-07 to 2027-10-05** (`10.0 h/nt`, min am `1.15`) |
| `6012744383779376640` | Unobservable (`min am 2.47`, `max alt 23.8°`) | Unobservable (`min am 2.87`, `max alt 20.4°`) | Unobservable (`min am 2.95`, `max alt 19.8°`) | **2027-02-22 to 2027-07-17** (`3.0 h/nt`, min am `1.82`) | **2027-01-23 to 2027-09-20** (`9.5 h/nt`, min am `1.02`) |

---

## 4. Exact 2027 Quadrature Ephemeris & Recommended Observing Strategy

Full machine-readable schedule: `observing/ephemeris_2027.csv`. Below are the **highest-value dark-time observable quadrature windows in 2027** (Branch A uses $\omega$; Branch B uses $\omega + \pi$; the quadrature date and total peak-to-peak swing $2K_1$ are invariant under this reflection):

### Priority 1 — `Gaia DR4 2244790053399892608` (ARIES 3.6m DOT / IIA 2m HCT / Palomar / Keck)
* **Why Priority 1:** Short `67.43 d` period (`M1 = 0.922 Msun`, canonical `M2 = 1.954 Msun`, `M2,p05,comb = 1.646 Msun`, `M2,p05,iso = 1.599 Msun`) yields **9 observable dark-time quadratures** between March and December 2027 (`11` total in 2027) with a massive **`65.17 km/s`** peak-to-peak swing (`Branch A: +41.8 / -29.0 km/s`; `Branch B: -41.8 / +29.0 km/s`) at `G = 15.23`.
* **Recommended 3-Epoch Strategy (Total on-sky integration ~1.5–2.0 hr on a 3.6m–5m class telescope):**
  * **Epoch 1 (Quadrature $Q^+$):** **2027-05-24 ± 3.7 d** (`MJD 61549.84`) or **2027-07-31 ± 3.7 d** (`MJD 61617.26`) — peak dark-time altitude (`am ~ 1.18–1.23` at DOT/HCT/Palomar).
  * **Epoch 1b (24–36 hr after Epoch 1):** Take a second spectrum ~1.4 days later (half the `2.795 d` TESS period) to **immediately rule out or detect any inner `2.795 d` RS CVn / BY Dra triple** on the primary!
  * **Epoch 2 (Opposite Quadrature $Q^-$):** **2027-06-27 ± 5.1 d** (`MJD 61583.73`) or **2027-09-03 ± 5.2 d** (`MJD 61651.15`) — captures the full `~65 km/s` orbital swing (`> 30 sigma` detection even at `2 km/s` RV precision!).
* **All Observable 2027 Quadratures (`2244790053399892608`):**
  * `Q+`: `2027-03-18` (±3.6 d, DOT/HCT/Palomar), `2027-05-24` (±3.7 d, all 4), `2027-07-31` (±3.7 d, all 4), `2027-10-06` (±3.8 d, all 4), `2027-12-13` (±3.8 d, DOT/HCT/Palomar).
  * `Q-`: `2027-04-21` (±5.1 d, all 4), `2027-06-27` (±5.1 d, all 4), `2027-09-03` (±5.2 d, all 4), `2027-11-09` (±5.2 d, all 4).

### Priority 2 — `Gaia DR4 5400670862165771008` (ESO VLT 8.2m UVES / X-Shooter or Magellan MagE / MIKE)
* **Why Priority 2:** Clean 7-gate Super-Chandrasekhar candidate (`M1 = 0.759 Msun`, canonical `M2 = 1.797 Msun`, `M2,p05,comb = 1.416 Msun`, `M2,p05,iso = 1.381 Msun` at conservative `+0.0575 mas` ZP; $P = 423.10\text{ d}$, `45.71 km/s` swing) at `G = 16.31`, passing straight overhead at Paranal (`am = 1.02`, `9.0 h/night`).
* **Acquisition & Slit-Angle Instruction (CRITICAL):** **Orient spectrograph slit East–West ($\mathrm{PA} = 90^\circ$) on `5400670862165771008`** to keep the `+3.26 mag` red field neighbor located `5.05"` due North (visibly elongating the northern PSF edge inside the `10"` circle on `observing/finder_charts_2027.png`) completely off the slit.
* **Recommended 2-Epoch Strategy (Total on-sky ~1.0 hr on VLT X-Shooter / UVES or Magellan MagE):**
  * **Epoch 1 (Near $Q^-$):** **2027-06-17 ± 18.1 d** (`MJD 61573.53`, `v_orb = -19.3 / +19.3 km/s`) — directly observable from VLT (window closes `2027-07-12`).
  * **Epoch 2 (Rising toward/past $Q^+$):** **2027-11-25 to 2027-12-15** (right after VLT re-acquisition on `2027-11-24`, immediately following the `2027-11-10 ± 18.5 d` daytime-conjunction $Q^+$ peak, still within `~23–27 km/s` of peak velocity -> yields `> 40 km/s` baseline RV swing relative to June!).

### Priority 3 — `Gaia DR4 5923703183421288064` (ESO VLT 8.2m ESPRESSO / UVES or Magellan MIKE)
* **Why Priority 3:** Bright `G = 13.84` K-dwarf (`M1 = 0.807 Msun`, canonical `M2 = 1.225 Msun`, `M2,p05,comb = 1.159 Msun`) in a wide circular `1435.7 d` orbit (`K1 = 4.03 ± 0.40 km/s`), requiring high-resolution echelle spectroscopy ($R \ge 30{,}000$, $\sigma_{\mathrm{RV}} \le 0.1\text{ km s}^{-1}$) to track its smooth `4.52 km/s` velocity ramp across 2027.
* **Recommended 2-Epoch Strategy (VLT window `2027-02-07` to `2027-10-05`, min am `1.15`):**
  * **Epoch 1:** Late February 2027 (`2027-02-15` to `2027-03-01`) near window opening.
  * **Epoch 2:** Late September 2027 (`2027-09-15` to `2027-10-01`) near window closing — spans ~7 months and captures **`~3.0 km/s`** monotonic acceleration (`> 30 sigma` on ESPRESSO/UVES/MIKE).

### Reference Target — `Gaia DR4 6012744383779376640` (*Independently identified by Stahl 2026, Zenodo 24910217*)
* **Canonical Parameters:** `M1 = 0.634 Msun`, `M2 = 1.225 Msun` (`M2,p05,comb = 1.165 Msun`), `P = 344.893 ± 0.119 d`, `K1 = 20.63 ± 0.21 km/s`.
* **Observable `Q-` Quadrature:** **2027-04-05 ± 2.1 d** (`MJD 61501.00`, `v_orb = -13.9 / +13.9 km/s`) — observable from both **ESO VLT** (`am 1.02`) and **Keck 10m** (`am 1.82`). `Q+` (`2027-11-21 ± 1.5 d`) falls in daytime conjunction; pairing `2027-04-05` with late August / early September 2027 (`VLT`) captures `> 25 km/s` velocity change.

---

## 5. Acquisition & Offset Guide-Star Table (`observing/finder_charts_2027.png`)

Verified bright Gaia DR4 stars within `10"–52"` for blind slit-offset acquisition (labeled `S1`, `S2` on `observing/finder_charts_2027.png`):

| Science Target | Offset Star | Offset Star Gaia DR4 `source_id` | Offset Star RA / Dec (deg) | $G$ (mag) | Separation (arcsec) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`2244790053399892608`** | `S1` | `2244791530868642688` | `303.384489, +64.670974` | `16.42` | `31.2"` |
| **`5400670862165771008`** | `S1` | `5400670896525507968` | `166.815936, -36.123052` | `14.20` | `40.3"` |
| **`5400670862165771008`** | `S2` | `5400671033964463104` | `166.826603, -36.100609` | `15.05` | `50.4"` |
| **`5923703183421288064`** | `S1` | `5923703149061547776` | `256.417910, -54.251779` | `14.07` | `38.8"` |
| **`5923703183421288064`** | `S2` | `5923703179086494976` | `256.417915, -54.234070` | `15.23` | `28.6"` |

---

## 6. Visual Plates

* **2027 RV Ephemerides & Observatory Windows:** `docs/assets/proofs/wave3_2027_rv_ephemeris.png` (`.svg`)
* **2' × 2' DSS2-Red Optical Finder Charts:** `observing/finder_charts_2027.png` (`.svg`)
* **Machine-Readable Ephemeris Table:** `observing/ephemeris_2027.csv` and `observing/ephemeris_2027_summary.json`
