"""Multi-wavelength, X-ray, catalog, and literature cross-match client."""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

from astropy.io import ascii as astro_ascii
from astropy.io.votable import parse_single_table

GATOR_URL = "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query"
SIMBAD_SCRIPT_URL = "https://simbad.cds.unistra.fr/simbad/sim-script"
VIZIER_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
VIZIER_CFA_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
HEASARC_TAP_URL = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"
NED_TAP_URL = "https://ned.ipac.caltech.edu/tap/sync"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
SKYDEX_API_URL = "https://api.github.com/repos/macrogrants/skydex/contents/findings"


def _gator_cone(
    catalog: str, ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0, timeout: int = 20
):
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
            time.sleep(min(6.0, 1.0 * (att + 1)))
    return None


def fetch_2mass_irsa(ra_deg: float, dec_deg: float, radius_arcsec: float = 4.0) -> Dict[str, float]:
    """Query IRSA Gator 2MASS fp_psc."""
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
    """Query IRSA Gator AllWISE allwise_p3as_psd."""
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


def parse_simbad_script_response(txt: str) -> Dict[str, Any]:
    """Parse SIMBAD sim-script output; detect HTML/redirect/error outages."""
    low = txt.lower()
    if "<html" in low and "::data::" not in txt:
        return {"status": "unavailable", "simbad_hit": None, "error": "html_or_redirect"}
    if "::data::" in txt:
        block = txt.split("::data::", 1)[1].strip()
        lines = [ln.strip() for ln in block.splitlines() if ln.strip() and "|" in ln]
        if lines:
            parts = [p.strip() for p in lines[0].split("|")]
            return {
                "status": "ok",
                "simbad_hit": True,
                "main_id": parts[0],
                "otype": parts[1] if len(parts) > 1 else "",
                "raw": lines,
            }
        return {"status": "ok", "simbad_hit": False, "raw": []}
    if "::error::" in low:
        return {"status": "unavailable", "simbad_hit": None, "error": "simbad_script_error"}
    return {"status": "ok", "simbad_hit": False, "raw": []}


def query_simbad_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    """Query SIMBAD sim-script cone query; marks unavailable explicitly if mirror is down."""
    script = (
        'format object "%MAIN_ID | %OTYPE | %COO(d;A) | %COO(d;D)"\n'
        f"query coo {ra_deg:.6f} {dec_deg:+.6f} radius={radius_arcsec:.1f}s\n"
    )
    data = urllib.parse.urlencode({"script": script}).encode("utf-8")
    for att in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(SIMBAD_SCRIPT_URL, data=data), timeout=10) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            return parse_simbad_script_response(txt)
        except Exception as exc:
            err = str(exc)
            time.sleep(0.5 * (att + 1))
    return {"status": "unavailable", "simbad_hit": None, "error": err}


def parse_vizier_cfa_tsv(txt: str) -> Dict[str, Any]:
    """Parse VizieR asu-tsv response; distinguish STDB_ERR/outages from clean empty responses."""
    if "STDB_ERR" in txt or "not currently reachable" in txt or "Postgres connect error" in txt:
        return {"status": "unavailable", "vsx_hit": None, "error": "vizier_cfa_db_unreachable"}
    lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
    if len(lines) >= 3:
        headers = [h.strip() for h in lines[0].split("\t")]
        # Skip unit line if present, parse data rows
        data_rows = []
        for ln in lines[2:]:
            cols = [c.strip() for c in ln.split("\t")]
            if len(cols) == len(headers):
                data_rows.append(dict(zip(headers, cols)))
        return {"status": "ok", "vsx_hit": len(data_rows) > 0, "matches": data_rows}
    if "Content-Type: text/html" in txt and "VOTable Error" in txt:
        return {"status": "unavailable", "vsx_hit": None, "error": "vizier_cfa_error"}
    return {"status": "ok", "vsx_hit": False, "matches": []}


def query_vsx_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    """Query AAVSO VSX via VizieR TAP (Strasbourg) with CfA TSV fallback and honest outage status."""
    r_deg = radius_arcsec / 3600.0
    q = (
        'SELECT TOP 5 Name, Type, Period, max, min FROM "B/vsx/vsx" '
        f"WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {r_deg:.6f}))"
    )
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}).encode("utf-8")
    try:
        with urllib.request.urlopen(urllib.request.Request(VIZIER_TAP_URL, data=data), timeout=10) as r:
            res = json.loads(r.read().decode("utf-8"))
        rows = res.get("data") or []
        cols = [m["name"] for m in res.get("metadata", [])]
        return {"status": "ok", "vsx_hit": len(rows) > 0, "matches": [dict(zip(cols, rw)) for rw in rows]}
    except Exception:
        pass

    # Fallback: VizieR CfA asu-tsv
    params = urllib.parse.urlencode(
        {
            "-source": "B/vsx/vsx",
            "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out.max": "5",
            "-out.form": "Tab-Separated-Values",
        }
    )
    try:
        with urllib.request.urlopen(f"{VIZIER_CFA_URL}?{params}", timeout=10) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        return parse_vizier_cfa_tsv(txt)
    except Exception as exc:
        return {"status": "unavailable", "vsx_hit": None, "error": str(exc)}


def _tap_votable_cone(
    tap_url: str, adql: str, timeout: int = 20, max_retries: int = 2
) -> Dict[str, Any]:
    data = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql}
    ).encode("utf-8")
    err = ""
    for att in range(max_retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(tap_url, data=data), timeout=timeout) as r:
                raw = r.read()
            tbl = parse_single_table(io.BytesIO(raw)).to_table()
            rows = [{col: _clean_val(row[col]) for col in tbl.colnames} for row in tbl]
            return {"status": "ok", "count": len(rows), "matches": rows}
        except Exception as exc:
            err = str(exc)
            time.sleep(0.5 * (att + 1))
    return {"status": "unavailable", "count": None, "matches": [], "error": err}


def _clean_val(v: Any) -> Any:
    if hasattr(v, "item"):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="ignore")
    return v


def query_heasarc_cone(
    ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0, tables: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Query NASA HEASARC VO TAP across X-ray and pulsar catalogs (xmmmaster, chanmaster, pulsar)."""
    if tables is None:
        tables = ["xmmmaster", "chanmaster", "pulsar"]
    r_deg = radius_arcsec / 3600.0
    out: Dict[str, Any] = {"status": "ok", "hits": [], "table_status": {}}
    any_ok = False
    for tbl_name in tables:
        q = (
            f"SELECT TOP 5 name, ra, dec FROM {tbl_name} "
            f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_deg:.6f},{dec_deg:.6f},{r_deg:.6f}))=1"
        )
        res = _tap_votable_cone(HEASARC_TAP_URL, q, timeout=15)
        out["table_status"][tbl_name] = res["status"]
        if res["status"] == "ok":
            any_ok = True
            for m in res["matches"]:
                m["catalog"] = tbl_name
                out["hits"].append(m)
    if not any_ok:
        out["status"] = "unavailable"
    out["heasarc_hit"] = len(out["hits"]) > 0 if any_ok else None
    return out


def query_ned_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0) -> Dict[str, Any]:
    """Query NASA/IPAC NED TAP NEDTAP.objdir for extragalactic/AGN impostor vetting."""
    r_deg = radius_arcsec / 3600.0
    q = (
        "SELECT TOP 5 prefname, ra, dec, prefphytype, z FROM NEDTAP.objdir "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_deg:.6f},{dec_deg:.6f},{r_deg:.6f}))=1"
    )
    res = _tap_votable_cone(NED_TAP_URL, q, timeout=15)
    return {
        "status": res["status"],
        "ned_hit": (res["count"] > 0) if res["status"] == "ok" else None,
        "matches": res["matches"],
        **({"error": res["error"]} if "error" in res else {}),
    }


def parse_arxiv_atom(xml_bytes: bytes) -> List[Dict[str, str]]:
    """Parse arXiv Atom XML feed into title, id, published, authors."""
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = []
    for entry in root.findall("atom:entry", ns):
        aid = (entry.findtext("atom:id", "", ns) or "").strip()
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        pub = (entry.findtext("atom:published", "", ns) or "").strip()
        authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
        entries.append({"id": aid, "title": title, "published": pub, "authors": ", ".join(authors[:4])})
    return entries


def query_arxiv_literature(search_query: str, max_results: int = 5) -> Dict[str, Any]:
    """Query export.arxiv.org API for existing literature mentioning source ID or coordinates."""
    params = urllib.parse.urlencode({"search_query": search_query, "max_results": max_results})
    url = f"{ARXIV_API_URL}?{params}"
    for att in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=15) as r:
                raw = r.read()
            entries = parse_arxiv_atom(raw)
            return {"status": "ok", "n_hits": len(entries), "entries": entries}
        except Exception as exc:
            err = str(exc)
            time.sleep(1.0 * (att + 1))
    return {"status": "unavailable", "n_hits": None, "entries": [], "error": err}


def query_skydex_findings(keywords: Optional[List[str]] = None) -> Dict[str, Any]:
    """List findings in macrogrants/skydex and match optional identifiers/keywords."""
    try:
        req = urllib.request.Request(SKYDEX_API_URL, headers={"User-Agent": "nihan-mass-lab"})
        with urllib.request.urlopen(req, timeout=15) as r:
            items = json.loads(r.read().decode("utf-8"))
        names = [it["name"] for it in items if isinstance(it, dict) and "name" in it]
        matches = []
        if keywords:
            low_kw = [k.lower() for k in keywords if k]
            for nm in names:
                if any(k in nm.lower() for k in low_kw):
                    matches.append(nm)
        return {"status": "ok", "total_findings": len(names), "matches": matches, "all_names": names}
    except Exception as exc:
        return {"status": "unavailable", "matches": [], "error": str(exc)}


def crossmatch_all_archives(
    source_id: int, ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0
) -> Dict[str, Any]:
    """Run full multi-archive novelty and X-ray/AGN/variable vetting for one survivor."""
    return {
        "source_id": int(source_id),
        "ra": float(ra_deg),
        "dec": float(dec_deg),
        "heasarc": query_heasarc_cone(ra_deg, dec_deg, radius_arcsec=max(10.0, radius_arcsec)),
        "ned": query_ned_cone(ra_deg, dec_deg, radius_arcsec=radius_arcsec),
        "vsx": query_vsx_cone(ra_deg, dec_deg, radius_arcsec=radius_arcsec),
        "simbad": query_simbad_cone(ra_deg, dec_deg, radius_arcsec=radius_arcsec),
        "arxiv_sid": query_arxiv_literature(f'all:"{int(source_id)}"', max_results=5),
    }


_EXTRAGALACTIC_NED_TYPES = {
    "G", "QSO", "AGN", "SY1", "SY2", "GCLSTR", "GPAIR", "GTRPL",
    "GGROUP", "BCLG", "QGROUP", "BLLAC", "LINER", "SEYFERT", "GALAXY",
}
_IMPOSTOR_VSX_PREFIXES = ("EA", "EB", "EW", "EC", "ED", "ESD", "ELL", "CEP", "DCEP", "RR", "M", "SR", "LPV", "UG", "CV", "AM", "NL", "ZAND")


def _is_ned_extragalactic(matches: List[Dict[str, Any]]) -> bool:
    for m in matches or []:
        ptype = str(m.get("prefphytype", "") or "").strip().upper()
        try:
            z = float(m.get("z", 0.0) or 0.0)
        except Exception:
            z = 0.0
        if (ptype in _EXTRAGALACTIC_NED_TYPES) or (z > 0.002):
            return True
    return False


def _classify_vsx_matches(matches: List[Dict[str, Any]]) -> str:
    """Return 'impostor', 'benign_rot', or 'none' for VSX cone matches."""
    if not matches:
        return "none"
    for m in matches:
        vtype = str(m.get("Type", "") or "").strip().upper()
        tokens = [tok.strip() for tok in vtype.replace("+", "/").replace("|", "/").split("/") if tok.strip()]
        if any(any(tok.startswith(p) for p in _IMPOSTOR_VSX_PREFIXES) for tok in tokens):
            return "impostor"
    return "benign_rot"


def evaluate_novelty_gate(
    channel: str,
    archives: Dict[str, Any],
    skydex_check: Optional[Dict[str, Any]] = None,
    cat_solution_type: str = "",
    bh_catalog_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify Gate 7 novelty status honestly without overclaiming Channel 0 or hiding archive outages."""
    hits: List[str] = []
    notes: List[str] = []
    pending_archives: List[str] = []

    if isinstance(archives, dict) and archives.get("status") not in ("skipped", "not_run"):
        # HEASARC
        h_sub = archives.get("heasarc", {})
        if isinstance(h_sub, dict):
            if h_sub.get("status") != "ok":
                pending_archives.append("HEASARC")
            elif h_sub.get("heasarc_hit") is True:
                hits.append("HEASARC")

        # NED: only flag genuine extragalactic/AGN objects (not z=0 Galactic WISEA/2MASS stars!)
        n_sub = archives.get("ned", {})
        if isinstance(n_sub, dict):
            if n_sub.get("status") != "ok":
                pending_archives.append("NED")
            elif n_sub.get("ned_hit") is True:
                if _is_ned_extragalactic(n_sub.get("matches", [])):
                    hits.append("NED_EXTRAGALACTIC")
                else:
                    notes.append("NED_GALACTIC_STAR_ONLY")

        # VSX: distinguish eclipsing/pulsating impostors from benign low-amplitude rotational modulation
        v_sub = archives.get("vsx", {})
        if isinstance(v_sub, dict):
            if v_sub.get("status") != "ok":
                pending_archives.append("VSX")
            elif v_sub.get("vsx_hit") is True:
                v_cls = _classify_vsx_matches(v_sub.get("matches", []))
                if v_cls == "impostor":
                    hits.append("VSX_IMPOSTOR")
                else:
                    notes.append("VSX_ROT_OR_NON_ECLIPSING")

        # SIMBAD
        s_sub = archives.get("simbad", {})
        if isinstance(s_sub, dict):
            if s_sub.get("status") != "ok":
                pending_archives.append("SIMBAD")
            elif s_sub.get("simbad_hit") is True:
                hits.append("SIMBAD")

        # arXiv
        arx = archives.get("arxiv_sid", {})
        if isinstance(arx, dict):
            if arx.get("status") != "ok":
                pending_archives.append("ARXIV")
            elif (arx.get("n_hits") or 0) > 0:
                hits.append("ARXIV")
    else:
        pending_archives.append("ALL_EXTERNAL_ARCHIVES_SKIPPED")

    if isinstance(skydex_check, dict):
        if skydex_check.get("status") not in ("ok",):
            if skydex_check.get("status") != "not_run":
                pending_archives.append("SKYDEX")
        elif skydex_check.get("matches"):
            hits.append("SKYDEX")

    is_channel_0 = str(channel) == "channel_0"
    is_catalog_nss = bool(cat_solution_type) and ("Orbital" in str(cat_solution_type))

    if is_channel_0:
        status = "CHANNEL_0_CL2_INDEPENDENT_AUDIT"
        claim_note = (
            "Published Gaia DR4 bh_two_body_orbit CL2 candidate; framed strictly as "
            "independent confirmation or refutation, never as a new uncatalogued discovery."
        )
    elif bh_catalog_entry is not None:
        status = "KNOWN_GAIA_DR4_BH_CATALOG"
        claim_note = "Present in Gaia DR4 bh_two_body_orbit catalog."
    elif "NED_EXTRAGALACTIC" in hits:
        status = "KNOWN_EXTRAGALACTIC_OR_AGN"
        claim_note = "Matched to a genuine extragalactic/AGN source (z>0.002 or galaxy/QSO type) in NASA/IPAC NED."
    elif "VSX_IMPOSTOR" in hits:
        status = "KNOWN_VARIABLE_OR_ECLIPSING"
        claim_note = "Matched to an eclipsing/pulsating/CV variable in AAVSO VSX."
    elif "HEASARC" in hits:
        status = "KNOWN_XRAY_OR_PULSAR_COUNTERPART"
        claim_note = "Matched in NASA HEASARC X-ray/pulsar catalog (possible accreting/active counterpart)."
    elif "ARXIV" in hits or "SKYDEX" in hits:
        status = "KNOWN_IN_LITERATURE_OR_SKYDEX"
        claim_note = f"Already cited in {', '.join(hits)}."
    elif pending_archives:
        status = "NOVELTY_EXTERNAL_CHECK_PENDING"
        claim_note = (
            f"Clear in all reachable archives; external check pending for: {', '.join(pending_archives)}."
            + (" Also present in Gaia DR4 nss_two_body_orbit." if is_catalog_nss else "")
        )
    else:
        status = "NOVEL_GAIA_NSS_COMPACT_CANDIDATE" if is_catalog_nss else "NOVEL_UNCATALOGUED_CANDIDATE"
        claim_note = "Clear across all checked archives (HEASARC, NED, VSX, SIMBAD, arXiv, Skydex)."

    return {
        "novelty_status": status,
        "archive_hits": hits,
        "archive_notes": notes,
        "pending_archives": pending_archives,
        "is_channel_0_cl2": is_channel_0,
        "is_catalog_nss": is_catalog_nss,
        "claim_note": claim_note,
        "gate7_clean_of_impostors": not any(h in ("NED_EXTRAGALACTIC", "VSX_IMPOSTOR") for h in hits),
    }

