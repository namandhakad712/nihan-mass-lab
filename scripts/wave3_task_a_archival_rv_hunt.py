#!/usr/bin/env python3
"""Wave 3 Task A: Archival Spectroscopy 'Real Check' Hunt across public surveys.

Queries live public spectroscopic archives within 5 arcsec of our 5 top Wave 1 &
Wave 2C targets:
  - 6012744383779376640 (Wave 1 lead; Stahl 2026 independent confirmation)
  - 5923703183421288064 (Wave 1 new DR4-only)
  - 2244790053399892608 (Wave 2C GOLD #1 Super-Chandrasekhar NS)
  - 5400670862165771008 (Wave 2C GOLD #2 Super-Chandrasekhar NS)
  - 5382685703794320768 (Wave 2C Hold; high-e astrometric degeneracy)

Archives queried:
  1. Astro Data Lab TAP (DESI DR1, SDSS DR17/APOGEE/BOSS, LAMOST, RAVE, GALAH)
  2. Data Central TAP (GALAH DR4 & DR3)
  3. ESO Science Archive Phase 3 TAP (HARPS, FEROS, UVES, X-SHOOTER, ESPRESSO, GIRAFFE)
  4. Keck Observatory Archive (KOA) TAP (HIRES, ESI, DEIMOS, LRIS, KCWI, NIRES, NIRSPEC)
  5. VizieR Harvard ASU-TSV (LAMOST DR9/DR10/DR7, APOGEE DR17, SDSS, GALAH DR3/DR4, RAVE DR6)
"""
from __future__ import annotations

import io
import json
import math
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

socket.setdefaulttimeout(30)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "wave3_archival_rv_hunt.json"
OUT_CSV = ROOT / "data" / "wave3_archival_rv_hunt.csv"

RADIUS_ARCSEC = 5.0
RADIUS_DEG = RADIUS_ARCSEC / 3600.0

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "nihan-mass-lab-wave3/1.0"})


def load_targets() -> list[dict[str, Any]]:
    w1_cat = pd.read_csv(
        ROOT / "findings" / "code" / "gaia-dr4-spherex-6012744383779376640-compact-binaries" / "catalog.csv",
        dtype={"source_id": str},
    )
    w1_sum = json.loads(
        (ROOT / "findings" / "code" / "gaia-dr4-spherex-6012744383779376640-compact-binaries" / "summary.json").read_text()
    )
    w1_map = {str(c["source_id"]): c for c in w1_sum["candidates"]}

    w2c = json.loads((ROOT / "data" / "wave2c_epoch_verification.json").read_text())["targets"]

    targets = []
    for sid in ["6012744383779376640", "5923703183421288064"]:
        c = w1_map[sid]
        targets.append({
            "source_id": sid,
            "wave": "Wave1",
            "ra_deg": float(c["ra_deg"]),
            "dec_deg": float(c["dec_deg"]),
            "g_mag": float(c["phot_g_mean_mag"]),
            "period_d": float(c["period_med_d"]),
            "m2_msun": float(c["m2_med_msun"]),
            "k1_pred_kms": float(c["k1_pred_kms"]),
        })
    for sid in ["2244790053399892608", "5400670862165771008", "5382685703794320768"]:
        r = w2c[sid]
        m = r["mcmc_epoch"]
        targets.append({
            "source_id": sid,
            "wave": "Wave2C",
            "ra_deg": float(r["ra_deg"]),
            "dec_deg": float(r["dec_deg"]),
            "g_mag": float(r["phot_g_mean_mag"]),
            "period_d": float(m["period_d"]["median"]),
            "m2_msun": float(m["m2_msun"]["median"]),
            "k1_pred_kms": float(m["K1_pred_kms"]["median"]),
        })
    return targets


def tap_csv(url: str, adql: str, timeout: int = 30) -> tuple[str, pd.DataFrame | None, str]:
    try:
        r = SESSION.post(
            url,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
            timeout=timeout,
        )
        if not r.ok:
            return f"HTTP_{r.status_code}", None, r.text[:200]
        txt = r.text.strip()
        if not txt or txt.startswith("<"):
            return "NON_CSV_RESPONSE", None, txt[:200]
        df = pd.read_csv(io.StringIO(txt))
        return "OK", df, ""
    except Exception as e:
        return f"ERR_{type(e).__name__}", None, str(e)[:200]


def tap_json(url: str, adql: str, timeout: int = 30) -> tuple[str, pd.DataFrame | None, str]:
    try:
        r = SESSION.post(
            url,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            timeout=timeout,
        )
        if not r.ok:
            return f"HTTP_{r.status_code}", None, r.text[:200]
        j = r.json()
        if isinstance(j, list):
            df = pd.DataFrame(j)
            return "OK", df, ""
        cols = [m["name"] for m in j.get("metadata", [])]
        data = j.get("data", [])
        return "OK", pd.DataFrame(data, columns=cols), ""
    except Exception as e:
        return f"ERR_{type(e).__name__}", None, str(e)[:200]


def vizier_cfa_cone(catalog: str, ra: float, dec: float, radius_arcsec: float = 5.0) -> tuple[str, pd.DataFrame | None, str]:
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    params = {
        "-source": catalog,
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out.max": "50",
        "-out.add": "_r",
    }
    try:
        r = SESSION.get(url, params=params, timeout=25)
        if not r.ok:
            return f"HTTP_{r.status_code}", None, r.text[:200]
        lines = [ln for ln in r.text.splitlines() if ln and not ln.startswith("#")]
        if len(lines) < 3:
            return "OK", pd.DataFrame(), ""
        # VizieR TSV: line 0 = headers, line 1 = units, line 2 = dashes, line 3+ = data
        hdr = lines[0].split("\t")
        data_lines = []
        for ln in lines[1:]:
            if set(ln.replace("\t", "").strip()) <= {"-", " "} or ln.startswith("_r\t") or "arcsec" in ln[:20]:
                continue
            parts = ln.split("\t")
            if len(parts) == len(hdr):
                # skip units row (usually line 1)
                if ln == lines[1]:
                    continue
                data_lines.append(parts)
        if not data_lines:
            return "OK", pd.DataFrame(columns=hdr), ""
        df = pd.DataFrame(data_lines, columns=hdr)
        return "OK", df, ""
    except Exception as e:
        return f"ERR_{type(e).__name__}", None, str(e)[:200]


def main() -> None:
    targets = load_targets()
    print("=== WAVE 3 TASK A: ARCHIVAL SPECTROSCOPY HUNT (5 TARGETS, 5\" RADIUS) ===")
    for t in targets:
        print(f"  {t['source_id']} ({t['wave']}): RA={t['ra_deg']:.6f}, Dec={t['dec_deg']:+.6f}, G={t['g_mag']:.2f}, P={t['period_d']:.2f} d, K1_pred={t['k1_pred_kms']:.1f} km/s")

    # 1. Discover exact table names on DataLab, DataCentral, and KOA
    dl_url = "https://datalab.noirlab.edu/tap/sync"
    st_dl, df_dl_tbls, err_dl = tap_csv(
        dl_url,
        "SELECT table_name FROM tap_schema.tables WHERE "
        "table_name LIKE 'desi_dr1.%' OR table_name LIKE 'sdss_dr17.%' OR "
        "table_name LIKE 'sdss_dr18.%' OR table_name LIKE 'sdss_dr19.%' OR "
        "table_name LIKE 'galah_%' OR table_name LIKE 'rave_%' OR table_name LIKE 'lamost%'",
    )
    print(f"\n[DataLab tables] status={st_dl}, n={0 if df_dl_tbls is None else len(df_dl_tbls)} {err_dl}")
    dl_tables = [] if df_dl_tbls is None else df_dl_tbls["table_name"].astype(str).tolist()
    if dl_tables:
        print("  Sample DataLab spec tables:", [x for x in dl_tables if any(k in x for k in ("zpix", "rv", "star", "spec", "apogee", "boss", "mws"))][:30])

    dc_url = "https://datacentral.org.au/vo/tap/sync"
    st_dc, df_dc_tbls, err_dc = tap_json(
        dc_url,
        "SELECT table_name FROM tap_schema.tables WHERE table_name LIKE 'galah_dr4.%' OR table_name LIKE 'galah_dr3.%'",
    )
    dc_tables = [] if df_dc_tbls is None else df_dc_tbls["table_name"].astype(str).tolist()
    print(f"[DataCentral GALAH tables] status={st_dc}, tables={dc_tables}")

    koa_url = "https://koa.ipac.caltech.edu/TAP/sync"
    st_koa, df_koa_tbls, err_koa = tap_json(koa_url, "SELECT table_name FROM TAP_SCHEMA.tables")
    koa_tables = [] if df_koa_tbls is None else df_koa_tbls["table_name"].astype(str).tolist()
    print(f"[Keck KOA tables] status={st_koa}, n={len(koa_tables)}: {koa_tables[:20]}")

    results: dict[str, Any] = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "radius_arcsec": RADIUS_ARCSEC, "targets": {}}
    summary_rows = []

    for t in targets:
        sid = t["source_id"]
        ra, dec = t["ra_deg"], t["dec_deg"]
        ddec = RADIUS_DEG
        dra = RADIUS_DEG / max(0.1, math.cos(math.radians(dec)))
        t_res: dict[str, Any] = {"meta": t, "archives": {}, "hits": []}
        print(f"\n--- Querying {sid} (RA={ra:.6f}, Dec={dec:+.6f}) ---")

        # A. Astro Data Lab: DESI DR1 (zpix + rvpix / mws if present), SDSS DR17 (specobj/apogee)
        dl_queries = []
        for tbl_name, ra_col, dec_col, cols in [
            ("desi_dr1.zpix", "mean_fiber_ra", "mean_fiber_dec", "targetid, survey, program, spectype, z, zerr, mean_fiber_ra, mean_fiber_dec, mean_mjd"),
            ("desi_dr1.rvpix", "ra", "dec", "*"),
            ("sdss_dr17.specobj", "ra", "dec", "specobjid, ra, dec, mjd, plate, fiberid, z, z_err, class, subclass, instrument"),
            ("sdss_dr17.apogee_star", "ra", "dec", "apogee_id, ra, dec, vhelio_avg, vscatter, verr, nvisits, snr"),
        ]:
            if tbl_name in dl_tables:
                dl_queries.append((tbl_name, ra_col, dec_col, cols))
        # Also check any DESI DR1 MWS RV table
        for x in dl_tables:
            if x.startswith("desi_dr1.") and ("rv" in x or "mws" in x) and x not in [q[0] for q in dl_queries]:
                dl_queries.append((x, None, None, None))

        for tbl_name, ra_col, dec_col, cols in dl_queries:
            if ra_col is None:
                # Inspect columns once
                st_c, df_c, _ = tap_csv(dl_url, f"SELECT column_name FROM tap_schema.columns WHERE table_name='{tbl_name}'")
                if st_c != "OK" or df_c is None:
                    continue
                cnames = [c.lower() for c in df_c["column_name"].astype(str)]
                ra_col = next((c for c in ("ra", "target_ra", "mean_fiber_ra") if c in cnames), None)
                dec_col = next((c for c in ("dec", "target_dec", "mean_fiber_dec") if c in cnames), None)
                if not ra_col or not dec_col:
                    continue
                cols = "*"
            adql = (
                f"SELECT TOP 20 {cols} FROM {tbl_name} "
                f"WHERE {ra_col} BETWEEN {ra-dra:.6f} AND {ra+dra:.6f} "
                f"AND {dec_col} BETWEEN {dec-ddec:.6f} AND {dec+ddec:.6f}"
            )
            st, df, err = tap_csv(dl_url, adql)
            n = 0 if df is None else len(df)
            t_res["archives"][f"datalab:{tbl_name}"] = {"status": st, "n_hits": n, "error": err}
            if n > 0:
                recs = df.to_dict(orient="records")
                t_res["hits"].append({"archive": f"datalab:{tbl_name}", "records": recs})
                print(f"  *** HIT datalab:{tbl_name}: {n} rows! {recs[0]}")
            else:
                print(f"  [datalab:{tbl_name}] {st} n={n}")

        # B. DataCentral GALAH DR4 & DR3
        for g_tbl in [x for x in dc_tables if "main" in x or "allstar" in x or "vac_rv" in x or "vacxmatch" in x][:4]:
            # Quick column check for ra/dec
            st_c, df_c, _ = tap_json(dc_url, f"SELECT column_name FROM tap_schema.columns WHERE table_name='{g_tbl}'")
            if st_c != "OK" or df_c is None:
                continue
            cnames = df_c["column_name"].astype(str).tolist()
            ra_col = next((c for c in ("ra", "ra_dr2", "ra_dr3", "raj2000") if c in cnames), None)
            dec_col = next((c for c in ("dec", "dec_dr2", "dec_dr3", "dej2000") if c in cnames), None)
            if not ra_col or not dec_col:
                continue
            adql = (
                f"SELECT TOP 20 * FROM {g_tbl} "
                f"WHERE {ra_col} BETWEEN {ra-dra:.6f} AND {ra+dra:.6f} "
                f"AND {dec_col} BETWEEN {dec-ddec:.6f} AND {dec+ddec:.6f}"
            )
            st, df, err = tap_json(dc_url, adql)
            n = 0 if df is None else len(df)
            t_res["archives"][f"datacentral:{g_tbl}"] = {"status": st, "n_hits": n, "error": err}
            if n > 0:
                recs = df.to_dict(orient="records")
                t_res["hits"].append({"archive": f"datacentral:{g_tbl}", "records": recs})
                print(f"  *** HIT datacentral:{g_tbl}: {n} rows! {recs[0]}")
            else:
                print(f"  [datacentral:{g_tbl}] {st} n={n}")

        # C. ESO Science Archive Phase 3 TAP (HARPS, FEROS, UVES, X-SHOOTER, ESPRESSO, GIRAFFE, FLAMES)
        eso_adql = (
            "SELECT TOP 30 dp_id, target_name, instrument_name, s_ra, s_dec, t_min, t_max, t_exptime, "
            "em_min, em_max, em_res_power, snr, access_url "
            "FROM ivoa.ObsCore "
            f"WHERE dataproduct_type='spectrum' AND 1=CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {RADIUS_DEG:.6f}))"
        )
        st, df, err = tap_json("https://archive.eso.org/tap_obs/sync", eso_adql)
        n = 0 if df is None else len(df)
        t_res["archives"]["eso_phase3_obscore"] = {"status": st, "n_hits": n, "error": err}
        if n > 0:
            recs = df.to_dict(orient="records")
            t_res["hits"].append({"archive": "eso_phase3_obscore", "records": recs})
            print(f"  *** HIT ESO Phase 3: {n} spectra! {[(r.get('instrument_name'), r.get('t_min'), r.get('dp_id')) for r in recs[:5]]}")
        else:
            print(f"  [ESO Phase 3] {st} n={n}")

        # D. Keck KOA TAP (HIRES, ESI, DEIMOS, LRIS, KCWI, NIRES, NIRSPEC)
        koa_spec_tables = [k for k in koa_tables if k in ("koa_hires", "koa_esi", "koa_deimos", "koa_lris", "koa_kcwi", "koa_nires", "koa_nirspec")]
        koa_total = 0
        koa_errs = []
        for kt in koa_spec_tables:
            koa_adql = (
                f"SELECT TOP 20 koaid, targname, ra, dec, utdate, elaptime, instrument, progid "
                f"FROM {kt} WHERE ra BETWEEN {ra-dra:.6f} AND {ra+dra:.6f} AND dec BETWEEN {dec-ddec:.6f} AND {dec+ddec:.6f}"
            )
            st, df, err = tap_json(koa_url, koa_adql)
            if st != "OK":
                # Fallback if column names differ
                koa_adql2 = (
                    f"SELECT TOP 20 * FROM {kt} WHERE ra BETWEEN {ra-dra:.6f} AND {ra+dra:.6f} AND dec BETWEEN {dec-ddec:.6f} AND {dec+ddec:.6f}"
                )
                st, df, err = tap_json(koa_url, koa_adql2)
            n = 0 if df is None else len(df)
            if st != "OK":
                koa_errs.append(f"{kt}:{st}")
            elif n > 0:
                koa_total += n
                recs = df.to_dict(orient="records")
                t_res["hits"].append({"archive": f"keck_koa:{kt}", "records": recs})
                print(f"  *** HIT Keck KOA {kt}: {n} rows! {recs[0]}")
        t_res["archives"]["keck_koa_all_spec"] = {"status": "OK" if not koa_errs else f"PARTIAL({','.join(koa_errs)})", "n_hits": koa_total, "tables_checked": koa_spec_tables}
        print(f"  [Keck KOA ({len(koa_spec_tables)} instruments)] hits={koa_total}, errs={koa_errs}")

        # E. VizieR Harvard ASU-TSV across LAMOST, APOGEE DR17, SDSS, GALAH DR3/DR4, RAVE DR6, ESO Archive
        viz_catalogs = [
            ("LAMOST_DR9_LRS", "V/156/dr9lrs"),
            ("LAMOST_DR9_MRS", "V/156/dr9mrs"),
            ("LAMOST_DR7_LRS", "V/164/dr7"),
            ("APOGEE_DR17", "III/284/allstars"),
            ("SDSS_DR16_SPEC", "V/154/sdss16"),
            ("GALAH_DR3", "J/MNRAS/506/150/catalog"),
            ("GALAH_DR4_VIZ", "J/MNRAS/536/1262/table1"),
            ("RAVE_DR6", "III/283/rave_dr6"),
            ("ESO_ARCHIVE_VIZ", "B/eso/eso_arc"),
        ]
        for vlabel, vcat in viz_catalogs:
            st, df, err = vizier_cfa_cone(vcat, ra, dec, RADIUS_ARCSEC)
            n = 0 if df is None else len(df)
            t_res["archives"][f"vizier:{vlabel}({vcat})"] = {"status": st, "n_hits": n, "error": err}
            if n > 0:
                recs = df.to_dict(orient="records")
                t_res["hits"].append({"archive": f"vizier:{vlabel}({vcat})", "records": recs})
                print(f"  *** HIT vizier:{vlabel}: {n} rows! {list(recs[0].items())[:8]}")
        print(f"  [VizieR Harvard ({len(viz_catalogs)} catalogs)] done, total hits so far for {sid}: {len(t_res['hits'])}")

        results["targets"][sid] = t_res
        summary_rows.append({
            "source_id": sid,
            "wave": t["wave"],
            "ra_deg": ra,
            "dec_deg": dec,
            "g_mag": t["g_mag"],
            "period_d": t["period_d"],
            "k1_pred_kms": t["k1_pred_kms"],
            "n_archive_hits": sum(len(h["records"]) for h in t_res["hits"]),
            "hit_archives": ";".join(h["archive"] for h in t_res["hits"]) if t_res["hits"] else "NONE",
            "n_archives_queried": len(t_res["archives"]),
            "n_archives_ok": sum(1 for v in t_res["archives"].values() if str(v["status"]).startswith("OK")),
        })

    OUT_JSON.write_text(json.dumps(results, indent=2, default=str) + "\n")
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_CSV, index=False)
    print("\n=== WAVE 3 TASK A SUMMARY ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
