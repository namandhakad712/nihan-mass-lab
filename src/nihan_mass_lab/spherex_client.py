"""NASA IRSA SPHEREx DR1 SIA2 & EPSF-weighted cutout spectrophotometry client."""
from __future__ import annotations

import io
import time
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from astropy import log as astro_log
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_area
from scipy.interpolate import RegularGridInterpolator

warnings.filterwarnings("ignore", category=FITSFixedWarning)
astro_log.setLevel("ERROR")

SPHEREX_SIA_URL = "https://irsa.ipac.caltech.edu/SIA"

# Fatal SPHEREx DR1 FLAGS bits from FITS FLAGS HDU header.
# Bit 21 (2097152 = SOURCE, 'Pixel mapped to a known source') and
# informational bits (128=DICHROIC, 4096=FULLSAMPLE, 16384=PHANMISS) are NOT fatal.
FATAL_FLAG_BITS = (
    (1 << 0)   # TRANSIENT
    | (1 << 1)   # OVERFLOW
    | (1 << 2)   # SUR_ERROR
    | (1 << 6)   # NONFUNC
    | (1 << 9)   # MISSING_DATA
    | (1 << 10)  # HOT
    | (1 << 11)  # COLD
    | (1 << 15)  # NONLINEAR
    | (1 << 17)  # PERSIST
    | (1 << 19)  # OUTLIER
    | (1 << 20)  # CROSSTALK
    | (1 << 22)  # GHOST
    | (1 << 23)  # GHOST_FPA
    | (1 << 24)  # GHOST_EXT
    | (1 << 25)  # STREAK
    | (1 << 26)  # BLOOM
    | (1 << 28)  # HALO
)


def query_spherex_sia(
    ra_deg: float, dec_deg: float, radius_deg: float = 0.02, timeout: int = 25, max_retries: int = 4
) -> pd.DataFrame:
    """Query IRSA SIA2 COLLECTION=spherex_dr1 and parse VOTable XML strictly."""
    params = urllib.parse.urlencode(
        {
            "COLLECTION": "spherex_dr1",
            "POS": f"circle {ra_deg:.6f} {dec_deg:.6f} {radius_deg:.5f}",
            "RESPONSEFORMAT": "votable",
        }
    )
    url = f"{SPHEREX_SIA_URL}?{params}"
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
            table = root.find(f".//{ns}TABLE")
            if table is None:
                return pd.DataFrame()
            cols = [f.attrib.get("name", f"col_{i}") for i, f in enumerate(table.findall(f"{ns}FIELD"))]
            rows = [[td.text or "" for td in tr.findall(f"{ns}TD")] for tr in table.findall(f".//{ns}TR")]
            if not rows:
                return pd.DataFrame(columns=cols)
            df = pd.DataFrame(rows, columns=cols)
            for num_col in ("em_min", "em_max", "s_ra", "s_dec"):
                if num_col in df.columns:
                    df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"SPHEREx SIA2 failed at ({ra_deg}, {dec_deg}): {last_err}")


def select_representative_frames(
    sia_df: pd.DataFrame, max_per_detector: int = 3
) -> pd.DataFrame:
    """Pick representative frames across detectors D1..D6 spanning wavelength coverage."""
    if sia_df.empty or "access_url" not in sia_df.columns:
        return pd.DataFrame()
    df = sia_df[sia_df["access_url"].str.startswith("http", na=False)].copy()
    if "dataproduct_subtype" in df.columns:
        sci = df[df["dataproduct_subtype"].str.contains("science|image|spectral", case=False, na=True)]
        if not sci.empty:
            df = sci
    band_col = "energy_bandpassname" if "energy_bandpassname" in df.columns else "instrument_name"
    if band_col not in df.columns:
        return df.head(max_per_detector * 6)
    selected = []
    for det in sorted(df[band_col].dropna().unique()):
        sub = df[df[band_col] == det].copy()
        if "em_min" in sub.columns:
            sub = sub.sort_values("em_min")
        if len(sub) <= max_per_detector:
            selected.append(sub)
        else:
            idxs = np.linspace(0, len(sub) - 1, max_per_detector, dtype=int)
            selected.append(sub.iloc[idxs])
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()


def _bin_epsf_to_native_grid(
    epsf_oversamp: np.ndarray, shape: Tuple[int, int], px: float, py: float, ov: int = 5
) -> np.ndarray:
    """Integrate 5x-oversampled 33x33 EPSF onto native cutout pixel grid centered at (px, py)."""
    ny, nx = shape
    cx = (epsf_oversamp.shape[1] - 1) * 0.5
    cy = (epsf_oversamp.shape[0] - 1) * 0.5
    psf = np.zeros((ny, nx), dtype=np.float64)
    # Sub-pixel integration inside each native pixel [-0.5, +0.5]
    sub_offsets = (np.arange(ov) + 0.5) / ov - 0.5
    for iy in range(ny):
        for ix in range(nx):
            val = 0.0
            for sy in sub_offsets:
                for sx in sub_offsets:
                    ox = int(round(cx + (ix + sx - px) * ov))
                    oy = int(round(cy + (iy + sy - py) * ov))
                    if 0 <= oy < epsf_oversamp.shape[0] and 0 <= ox < epsf_oversamp.shape[1]:
                        val += float(epsf_oversamp[oy, ox])
            psf[iy, ix] = val
    s = float(psf.sum())
    if s > 0:
        psf /= s
    return psf


def extract_forced_photometry_from_fits(
    fits_bytes: bytes, ra_deg: float, dec_deg: float
) -> Dict[str, Any]:
    """Perform EPSF-weighted forced photometry in mJy on a SPHEREx DR1 30\" FITS cutout."""
    with fits.open(io.BytesIO(fits_bytes), memmap=False) as hdul:
        img_hdr = hdul["IMAGE"].header
        img = np.asarray(hdul["IMAGE"].data, dtype=np.float64)
        var = np.asarray(hdul["VARIANCE"].data, dtype=np.float64)
        flags = np.asarray(hdul["FLAGS"].data, dtype=np.int64)

        w_sky = WCS(img_hdr)
        px, py = w_sky.world_to_pixel_values(ra_deg, dec_deg)
        px, py = float(px), float(py)
        px_area_sr = float(proj_plane_pixel_area(w_sky)) * (np.pi / 180.0) ** 2
        mjy_per_pix = px_area_sr * 1e9  # 1 MJy/sr * sr * 1e9 = mJy

        # Wavelength & bandwidth at target detector coordinates via WCS 'A' + WCS-WAVE
        w_det = WCS(img_hdr, key="A")
        dx, dy = w_det.pixel_to_world_values(px, py)
        ww = hdul["WCS-WAVE"].data[0]
        interp = RegularGridInterpolator(
            (ww["Y"].astype(float), ww["X"].astype(float)),
            ww["VALUES"].astype(float),
            bounds_error=False,
            fill_value=None,
        )
        lam_um, dlam_um = [float(v) for v in interp([[float(dy), float(dx)]])[0]]

        # Choose nearest spatial/spectral EPSF bin
        epsf_tab = hdul["EPSF"].data
        d2 = (epsf_tab["XCENTER"] - float(dx)) ** 2 + (epsf_tab["YCENTER"] - float(dy)) ** 2
        best_idx = int(np.argmin(d2))
        epsf_os = np.asarray(epsf_tab["EPSF"][best_idx], dtype=np.float64)
        ov = int(hdul["EPSF"].header.get("OVSMPX", 5))
        psf = _bin_epsf_to_native_grid(epsf_os, img.shape, px, py, ov=ov)

        # Mask fatal detector/artifact bits only (bit 21 = SOURCE is informational)
        valid = (
            np.isfinite(img)
            & np.isfinite(var)
            & (var > 0)
            & ((flags & FATAL_FLAG_BITS) == 0)
        )
        ny, nx = img.shape
        if not (0.0 <= px <= nx - 1.0 and 0.0 <= py <= ny - 1.0):
            return {"valid": False, "reason": "off_cutout"}

        icx, icy = int(round(px)), int(round(py))
        if not valid[icy, icx]:
            return {"valid": False, "reason": "center_fatal_flag"}

        # Local sky background from perimeter pixels with low PSF footprint (< 3% of peak PSF)
        bkg_mask = valid & (psf < 0.03 * float(psf.max()))
        bkg_mjy_sr = float(np.median(img[bkg_mask])) if np.sum(bkg_mask) >= 4 else 0.0

        # Optimal PSF-weighted flux in MJy/sr * total_pixel_equivalent -> mJy
        w_inv = np.where(valid, 1.0 / np.maximum(var, 1e-12), 0.0)
        denom = float(np.sum((psf**2) * w_inv))
        if denom <= 0:
            return {"valid": False, "reason": "zero_weight"}
        flux_pix_sum = float(np.sum(psf * (img - bkg_mjy_sr) * w_inv) / denom)
        flux_err_pix_sum = float(1.0 / np.sqrt(denom))

        flux_mjy = flux_pix_sum * mjy_per_pix
        flux_err_mjy = flux_err_pix_sum * mjy_per_pix

        # Neighbor / edge contamination check (max background-ring pixel relative to central peak)
        peak_val = float(img[icy, icx] - bkg_mjy_sr)
        if np.sum(bkg_mask) >= 4 and peak_val > 0:
            edge_excess_ratio = float((np.max(img[bkg_mask]) - bkg_mjy_sr) / max(peak_val, 1e-6))
        else:
            edge_excess_ratio = 0.0

        return {
            "valid": True,
            "detector": int(img_hdr.get("DETECTOR", 0)),
            "lambda_um": lam_um,
            "dlambda_um": dlam_um,
            "flux_mjy": flux_mjy,
            "flux_err_mjy": flux_err_mjy,
            "bkg_mjy_sr": bkg_mjy_sr,
            "edge_excess_ratio": edge_excess_ratio,
            "n_valid_px": int(np.sum(valid)),
            "flag_center": int(flags[icy, icx]),
        }


def _fetch_one_cutout(args: Tuple[str, str, float, float, int, int]) -> Optional[Dict[str, Any]]:
    access_url, band_name, ra_deg, dec_deg, cutout_arcsec, timeout = args
    cutout_url = f"{access_url}?center={ra_deg:.6f},{dec_deg:.6f}&size={cutout_arcsec}arcsec"
    for att in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(cutout_url), timeout=timeout) as r:
                fits_bytes = r.read()
            rec = extract_forced_photometry_from_fits(fits_bytes, ra_deg, dec_deg)
            if rec.get("valid"):
                rec["band_name"] = band_name
                return rec
            return None
        except Exception:
            time.sleep(1.0 * (att + 1))
    return None


def fetch_spherex_spectrum(
    ra_deg: float,
    dec_deg: float,
    max_per_detector: int = 3,
    cutout_arcsec: int = 30,
    timeout: int = 25,
) -> pd.DataFrame:
    """Query SPHEREx DR1 SIA2 and extract EPSF-weighted mJy spectrum across D1-D6."""
    sia = query_spherex_sia(ra_deg, dec_deg, timeout=timeout)
    sel = select_representative_frames(sia, max_per_detector=max_per_detector)
    if sel.empty:
        return pd.DataFrame()
    tasks = [
        (
            str(row["access_url"]),
            str(row.get("energy_bandpassname", row.get("instrument_name", ""))),
            ra_deg,
            dec_deg,
            cutout_arcsec,
            timeout,
        )
        for _, row in sel.iterrows()
    ]
    with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
        results = list(pool.map(_fetch_one_cutout, tasks))
    records = [r for r in results if r is not None]
    return pd.DataFrame(records)
