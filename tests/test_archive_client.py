"""Offline parser and outage-detection tests for archive_client."""
from __future__ import annotations

from nihan_mass_lab.archive_client import (
    parse_arxiv_atom,
    parse_simbad_script_response,
    parse_vizier_cfa_tsv,
)


def test_parse_simbad_detects_outage_vs_hit():
    html_redirect = "<html><head><title>SIMBAD</title></head><body>Redirecting</body></html>"
    res_down = parse_simbad_script_response(html_redirect)
    assert res_down["status"] == "unavailable"
    assert res_down["simbad_hit"] is None

    clean_empty = "::data::\n"
    res_empty = parse_simbad_script_response(clean_empty)
    assert res_empty["status"] == "ok"
    assert res_empty["simbad_hit"] is False

    clean_hit = "::data::\nGaia BH1 | BH* | 262.1712 | -0.5811\n"
    res_hit = parse_simbad_script_response(clean_hit)
    assert res_hit["status"] == "ok"
    assert res_hit["simbad_hit"] is True
    assert res_hit["otype"] == "BH*"


def test_parse_vizier_cfa_detects_stdb_err():
    stdb_err = "{\\html {\\head\n#Title: VOTable Error {\\body The database is not currently reachable.\n**** Report from: stdb_pg, Status: STDB_ERR\n"
    res_err = parse_vizier_cfa_tsv(stdb_err)
    assert res_err["status"] == "unavailable"
    assert res_err["vsx_hit"] is None

    tsv_ok = "Name\tType\tPeriod\n\t\td\nV* Test\tEA\t2.5\n"
    res_ok = parse_vizier_cfa_tsv(tsv_ok)
    assert res_ok["status"] == "ok"
    assert res_ok["vsx_hit"] is True
    assert res_ok["matches"][0]["Type"] == "EA"


def test_parse_arxiv_atom():
    atom_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2209.06833v1</id>
    <published>2022-09-14T18:00:00Z</published>
    <title>A Sun-like star orbiting a black hole</title>
    <author><name>Kareem El-Badry</name></author>
  </entry>
</feed>"""
    entries = parse_arxiv_atom(atom_xml)
    assert len(entries) == 1
    assert "black hole" in entries[0]["title"].lower()
    assert "Kareem El-Badry" in entries[0]["authors"]
