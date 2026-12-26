"""ESA Gaia DR4 TAP & DataLink Epoch Astrometry client with exponential backoff."""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ESA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
ESA_DATALINK_URL = "https://gea.esac.esa.int/data-server/data"

# TCB reference offset in Gaia DR4 obs_time_tcb (nanoseconds -> days)
NS_PER_DAY = 86400.0e9


def tap_query(adql: str, timeout: int = 60, max_retries: int = 5) -> pd.DataFrame:
    """Execute a synchronous ADQL query against ESA Gaia DR4 TAP with backoff."""
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    ).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(ESA_TAP_URL, data=payload)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            cols = [m["name"] for m in raw["metadata"]]
            return pd.DataFrame(raw["data"], columns=cols)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 400:
                body = exc.read().decode("utf-8", errors="ignore")[:500]
                raise ValueError(f"Gaia TAP ADQL 400 error: {body}") from exc
            time.sleep(min(30.0, 1.5 * (2**attempt)))
        except Exception as exc:
            last_err = exc
            time.sleep(min(30.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Gaia TAP query failed after {max_retries} attempts: {last_err}")


def _parse_num_list(text: Optional[str], dtype=float) -> np.ndarray:
    if text is None or not text.strip():
        return np.array([], dtype=dtype)
    vals = []
    for tok in text.strip().split():
        if tok.lower() in ("nan", "null", ""):
            vals.append(np.nan if dtype == float else 0)
        elif tok.lower() in ("true", "t", "1"):
            vals.append(1 if dtype != float else 1.0)
        elif tok.lower() in ("false", "f", "0"):
            vals.append(0 if dtype != float else 0.0)
        else:
            vals.append(dtype(tok))
    return np.asarray(vals, dtype=dtype)


def _to_1d_float_array(val: Any) -> np.ndarray:
    arr = np.ma.asarray(val)
    if np.ma.isMaskedArray(arr):
        arr = arr.astype(np.float64).filled(np.nan)
    return np.asarray(arr, dtype=np.float64).ravel()


def _to_1d_bool_or_int(val: Any) -> np.ndarray:
    arr = np.ma.asarray(val)
    if np.ma.isMaskedArray(arr):
        arr = arr.filled(0)
    return np.asarray(arr, dtype=np.int64).ravel()


def parse_epoch_astrometry_votable(xml_bytes: bytes) -> Dict[str, Any]:
    """Parse Gaia DR4 DataLink EPOCH_ASTROMETRY VOTable (BINARY2 or TABLEDATA) into arrays."""
    from astropy.io.votable import parse_single_table

    try:
        tbl = parse_single_table(io.BytesIO(xml_bytes)).to_table()
    except Exception:
        return {"n_transits": 0, "n_ccd_valid": 0}

    if len(tbl) == 0:
        return {"n_transits": 0, "n_ccd_valid": 0}

    all_t_ns: List[float] = []
    all_psi: List[float] = []
    all_pif: List[float] = []
    all_al: List[float] = []
    all_err: List[float] = []
    all_tid: List[int] = []
    all_multi: List[bool] = []
    all_blend: List[bool] = []

    tr_t_ns: List[float] = []
    tr_psi: List[float] = []
    tr_pif: List[float] = []
    tr_al: List[float] = []
    tr_err: List[float] = []
    tr_multi: List[bool] = []
    tr_blend: List[bool] = []

    colnames = set(tbl.colnames)
    has_mp = "multipeak" in colnames
    has_bl = "blended" in colnames

    for row in tbl:
        t_arr = _to_1d_float_array(row["obs_time_tcb"])
        psi_arr = _to_1d_float_array(row["scan_pos_angle"])
        al_arr = _to_1d_float_array(row["centroid_pos_al"])
        err_arr = _to_1d_float_array(row["centroid_pos_error_al"])
        used_arr = _to_1d_bool_or_int(row["used_by_agis_al"])

        pif_raw = row["parallax_factor_al"]
        pif = float(pif_raw) if not np.ma.is_masked(pif_raw) else np.nan
        tid_raw = row["transit_id"]
        tid = int(tid_raw) if not np.ma.is_masked(tid_raw) else 0
        mp = bool(row["multipeak"]) if (has_mp and not np.ma.is_masked(row["multipeak"])) else False
        bl = bool(row["blended"]) if (has_bl and not np.ma.is_masked(row["blended"])) else False

        n = min(len(t_arr), len(psi_arr), len(al_arr), len(err_arr), len(used_arr))
        if n == 0 or not np.isfinite(pif):
            continue
        t_arr, psi_arr, al_arr, err_arr, used_arr = (
            t_arr[:n],
            psi_arr[:n],
            al_arr[:n],
            err_arr[:n],
            used_arr[:n],
        )
        good = (
            np.isfinite(t_arr)
            & np.isfinite(psi_arr)
            & np.isfinite(al_arr)
            & np.isfinite(err_arr)
            & (err_arr > 0)
            & (used_arr == 1)
        )
        if not np.any(good):
            continue

        all_t_ns.extend(t_arr[good].tolist())
        all_psi.extend(psi_arr[good].tolist())
        all_pif.extend([pif] * int(np.sum(good)))
        all_al.extend(al_arr[good].tolist())
        all_err.extend(err_arr[good].tolist())
        all_tid.extend([tid] * int(np.sum(good)))
        all_multi.extend([mp] * int(np.sum(good)))
        all_blend.extend([bl] * int(np.sum(good)))

        w = 1.0 / np.square(err_arr[good])
        tr_t_ns.append(float(np.median(t_arr[good])))
        tr_psi.append(float(np.median(psi_arr[good])))
        tr_pif.append(pif)
        tr_al.append(float(np.sum(w * al_arr[good]) / np.sum(w)))
        tr_err.append(float(1.0 / np.sqrt(np.sum(w))))
        tr_multi.append(mp)
        tr_blend.append(bl)

    if not all_t_ns:
        return {"n_transits": 0, "n_ccd_valid": 0}

    t_ns_arr = np.asarray(all_t_ns, dtype=np.float64)
    tr_t_ns_arr = np.asarray(tr_t_ns, dtype=np.float64)
    t_ref_ns = float(np.median(tr_t_ns_arr))

    return {
        "n_transits": int(len(tr_t_ns_arr)),
        "n_ccd_valid": int(len(t_ns_arr)),
        "t_ref_tcb_days": t_ref_ns / NS_PER_DAY,
        "t_days": (t_ns_arr - t_ref_ns) / NS_PER_DAY,
        "scan_angle_rad": np.deg2rad(np.asarray(all_psi, dtype=np.float64)),
        "parallax_factor_al": np.asarray(all_pif, dtype=np.float64),
        "centroid_al_mas": np.asarray(all_al, dtype=np.float64),
        "centroid_err_al_mas": np.asarray(all_err, dtype=np.float64),
        "transit_id": np.asarray(all_tid, dtype=np.int64),
        "multipeak": np.asarray(all_multi, dtype=bool),
        "blended": np.asarray(all_blend, dtype=bool),
        "transit_t_days": (tr_t_ns_arr - t_ref_ns) / NS_PER_DAY,
        "transit_scan_rad": np.deg2rad(np.asarray(tr_psi, dtype=np.float64)),
        "transit_pif_al": np.asarray(tr_pif, dtype=np.float64),
        "transit_al_mas": np.asarray(tr_al, dtype=np.float64),
        "transit_err_mas": np.asarray(tr_err, dtype=np.float64),
        "transit_multipeak": np.asarray(tr_multi, dtype=bool),
        "transit_blended": np.asarray(tr_blend, dtype=bool),
    }


def fetch_epoch_astrometry(
    source_id: int, timeout: int = 120, max_retries: int = 4
) -> Dict[str, Any]:
    """Fetch and parse Gaia DR4 EPOCH_ASTROMETRY for one source_id via DataLink."""
    url = (
        f"{ESA_DATALINK_URL}?ID=Gaia+DR4+{int(source_id)}"
        f"&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&FORMAT=votable"
    )
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as resp:
                xml_bytes = resp.read()
            parsed = parse_epoch_astrometry_votable(xml_bytes)
            parsed["source_id"] = int(source_id)
            return parsed
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 2.0 * (2**attempt)))
    raise RuntimeError(f"DataLink EPOCH_ASTROMETRY failed for {source_id}: {last_err}")


def parse_epoch_photometry_votable(xml_bytes: bytes) -> Dict[str, Any]:
    """Parse Gaia DR4 DataLink EPOCH_PHOTOMETRY VOTable into clean G, BP, RP light-curve arrays."""
    from astropy.io.votable import parse_single_table

    try:
        tbl = parse_single_table(io.BytesIO(xml_bytes)).to_table()
    except Exception:
        return {"status": "parse_error", "n_epochs_g": 0}

    if len(tbl) == 0:
        return {"status": "ok", "n_epochs_g": 0}

    def _col_float(name: str) -> np.ndarray:
        if name not in tbl.colnames:
            return np.full(len(tbl), np.nan, dtype=np.float64)
        arr = np.ma.asarray(tbl[name])
        if np.ma.isMaskedArray(arr):
            return arr.astype(np.float64).filled(np.nan)
        return np.asarray(arr, dtype=np.float64)

    g_t = _col_float("g_obs_time")
    g_mag = _col_float("g_mag")
    g_flux = _col_float("g_flux")
    g_ferr = _col_float("g_flux_error")
    bp_t = _col_float("bp_obs_time")
    bp_mag = _col_float("bp_mag")
    rp_t = _col_float("rp_obs_time")
    rp_mag = _col_float("rp_mag")

    # Convert flux error to magnitude error: sigma_m = (2.5 / ln(10)) * (sigma_F / F)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_merr = 1.0857362 * np.abs(g_ferr / np.where(g_flux > 0, g_flux, np.nan))
    g_merr = np.where(np.isfinite(g_merr) & (g_merr > 0), np.clip(g_merr, 0.001, 0.5), 0.01)

    good_g = np.isfinite(g_t) & np.isfinite(g_mag) & (g_mag > 2.0) & (g_mag < 23.0)
    good_bp = np.isfinite(bp_t) & np.isfinite(bp_mag) & (bp_mag > 2.0) & (bp_mag < 24.0)
    good_rp = np.isfinite(rp_t) & np.isfinite(rp_mag) & (rp_mag > 2.0) & (rp_mag < 24.0)

    return {
        "status": "ok",
        "n_epochs_g": int(np.sum(good_g)),
        "n_epochs_bp": int(np.sum(good_bp)),
        "n_epochs_rp": int(np.sum(good_rp)),
        "g_time_d": g_t[good_g],
        "g_mag": g_mag[good_g],
        "g_mag_err": g_merr[good_g],
        "bp_time_d": bp_t[good_bp],
        "bp_mag": bp_mag[good_bp],
        "rp_time_d": rp_t[good_rp],
        "rp_mag": rp_mag[good_rp],
    }


def fetch_epoch_photometry(
    source_id: int, timeout: int = 60, max_retries: int = 3
) -> Dict[str, Any]:
    """Fetch and parse Gaia DR4 EPOCH_PHOTOMETRY for one source_id via DataLink."""
    url = (
        f"{ESA_DATALINK_URL}?ID=Gaia+DR4+{int(source_id)}"
        f"&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&FORMAT=votable"
    )
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as resp:
                xml_bytes = resp.read()
            parsed = parse_epoch_photometry_votable(xml_bytes)
            parsed["source_id"] = int(source_id)
            return parsed
        except Exception as exc:
            last_err = exc
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    return {
        "status": "unavailable",
        "source_id": int(source_id),
        "n_epochs_g": 0,
        "error": str(last_err),
    }


def query_gaia_dr4_catalog_batch(
    table_name: str,
    source_ids: List[int],
    columns: str = "*",
    chunk_size: int = 120,
    timeout: int = 45,
) -> Dict[str, Any]:
    """Query a Gaia DR4 TAP table in batches by source_id, reporting exact availability."""
    if not source_ids:
        return {"status": "ok", "table": table_name, "df": pd.DataFrame()}
    dfs: List[pd.DataFrame] = []
    errors: List[str] = []
    for i in range(0, len(source_ids), chunk_size):
        chunk = [str(int(s)) for s in source_ids[i : i + chunk_size]]
        adql = f"SELECT {columns} FROM {table_name} WHERE source_id IN ({','.join(chunk)})"
        try:
            sub = tap_query(adql, timeout=timeout, max_retries=3)
            if not sub.empty:
                dfs.append(sub)
        except ValueError as exc:
            # Table or column does not exist (HTTP 400)
            return {"status": "schema_error", "table": table_name, "error": str(exc), "df": pd.DataFrame()}
        except Exception as exc:
            errors.append(str(exc))
    if errors and not dfs:
        return {"status": "unavailable", "table": table_name, "error": "; ".join(errors[:2]), "df": pd.DataFrame()}
    out_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return {
        "status": "partial" if errors else "ok",
        "table": table_name,
        "n_rows": int(len(out_df)),
        "df": out_df,
        **({"errors": errors} if errors else {}),
    }

