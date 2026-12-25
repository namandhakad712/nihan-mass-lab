"""Multi-wavelength & literature cross-match client (IRSA Gator 2MASS/AllWISE + SIMBAD/VSX)."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Any, Dict

from astropy.io import ascii as astro_ascii

GATOR_URL = "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query"
SIMBAD_SCRIPT_URL = "https://simbad.cds.unistra.fr/simbad/sim-script"
VIZIER_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"


def _gator_cone(catalog: str, ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0, timeout: int = 15):
    url = (
        f"{GATOR_URL}?catalog={catalog}&spatial=cone&radius={radius_arcsec:.1f}"
        f"&radunits=arcsec&objstr={ra_deg:.6f}+{dec_deg:+.6f}&outfmt=1"
    )
    for att in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if "\\RowsRetrieved =                 0" in txt or "RowsRetrieved = 0" in txt:
                return None
            tbl = astro_ascii.read(txt, format="ipac")
            return tbl if len(tbl) > 0 else None
        except Exception:
            time.sleep(1.0 * (att + 1))
    return None


def fetch_2mass_irsa(ra_deg: float, dec_deg: float, radius_arcsec: float = 4.0) -> Dict[str, float]:
    """Query IRSA Gator 2MASS fp_psc (~1.3s latency)."""
    tbl = _gator_cone("fp_psc", ra_deg, dec_deg, radius_arcsec=radius_arcsec)
    if tbl is None:
        return {}
    row = tbl[0]
    out: Dict[str, float] = {}
    for band, mcol, ecol in [("J", "j_m", "j_cmsig"), ("H", "h_m", "h_cmsig"), ("Ks", "k_m", "k_cmsig")]:
        if mcol in tbl.colnames:
            try:
                mv = float(row[mcol])
                if mv == mv:
                    out[f"{band}_mag"] = mv
                    ev = float(row[ecol]) if ecol in tbl.colnames else 0.04
                    out[f"{band}_err"] = ev if (ev == ev and ev > 0) else 0.04
            except Exception:
                pass
    return out


def fetch_allwise_vizier(ra_deg: float, dec_deg: float, radius_arcsec: float = 4.0) -> Dict[str, float]:
    """Query IRSA Gator AllWISE allwise_p3as_psd (~1.6s latency)."""
    tbl = _gator_cone("allwise_p3as_psd", ra_deg, dec_deg, radius_arcsec=radius_arcsec)
    if tbl is None:
        return {}
    row = tbl[0]
    out: Dict[str, float] = {}
    for band, mcol, ecol in [("W1", "w1mpro", "w1sigmpro"), ("W2", "w2mpro", "w2sigmpro"), ("W3", "w3mpro", "w3sigmpro")]:
        if mcol in tbl.colnames:
            try:
                mv = float(row[mcol])
                if mv == mv:
                    out[f"{band}_mag"] = mv
                    ev = float(row[ecol]) if ecol in tbl.colnames else 0.05
                    out[f"{band}_err"] = ev if (ev == ev and ev > 0) else 0.05
            except Exception:
                pass
    return out


def query_simbad_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    """Query SIMBAD sim-script cone query for known object ID and otype."""
    script = f'format object "%MAIN_ID | %OTYPE | %COO(d;A) | %COO(d;D)"\nquery coo {ra_deg:.6f} {dec_deg:+.6f} radius={radius_arcsec:.1f}s\n'
    data = urllib.parse.urlencode({"script": script}).encode("utf-8")
    for att in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(SIMBAD_SCRIPT_URL, data=data), timeout=15) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if "::data::" in txt:
                block = txt.split("::data::", 1)[1].strip()
                lines = [ln.strip() for ln in block.splitlines() if ln.strip() and "|" in ln]
                if lines:
                    parts = [p.strip() for p in lines[0].split("|")]
                    return {"simbad_hit": True, "main_id": parts[0], "otype": parts[1] if len(parts) > 1 else "", "raw": lines}
            return {"simbad_hit": False, "raw": []}
        except Exception:
            time.sleep(1.0 * (att + 1))
    return {"simbad_hit": False, "error": "timeout_or_http"}


def query_vsx_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    """Query AAVSO VSX via VizieR TAP B/vsx/vsx."""
    r_deg = radius_arcsec / 3600.0
    q = (
        'SELECT TOP 3 Name, Type, Period, max, min FROM "B/vsx/vsx" '
        f"WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {r_deg:.6f}))"
    )
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}).encode("utf-8")
    for att in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(VIZIER_TAP_URL, data=data), timeout=15) as r:
                res = json.loads(r.read().decode("utf-8"))
            rows = res.get("data") or []
            if not rows:
                return {"vsx_hit": False}
            cols = [m["name"] for m in res["metadata"]]
            return {"vsx_hit": True, "matches": [dict(zip(cols, rw)) for rw in rows]}
        except Exception:
            time.sleep(1.0 * (att + 1))
    return {"vsx_hit": False, "error": "timeout_or_http"}
