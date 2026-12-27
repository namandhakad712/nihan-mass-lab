"""Unit tests for Phase 3 runner, dashboard generator, and Skydex bundle generator."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.generate_skydex_bundle import _validate_skydex_bundle
from scripts.run_phase3_pipeline import load_cd_solution


def test_load_cd_solution_executes_numba_style_module(tmp_path: Path):
    sol_file = tmp_path / "cand_sol.py"
    sol_file.write_text(
        """
import numpy as np
import pandas as pd

class EvolvedTestSolver(Solution):
    def predict_all(self, meta_df, epochs_npz, seds_df):
        return pd.DataFrame({
            "bench_id": meta_df["bench_id"].astype(str),
            "score": np.full(len(meta_df), 0.25),
            "period_pred": np.full(len(meta_df), 400.0),
            "m2_pred": np.full(len(meta_df), 1.5),
        })
"""
    )
    inst = load_cd_solution(sol_file)
    df_in = pd.DataFrame({"bench_id": ["B1", "B2"]})
    out = inst.predict_all(df_in, {}, pd.DataFrame())
    assert list(out.columns) == ["bench_id", "score", "period_pred", "m2_pred"]
    assert len(out) == 2


def test_validate_skydex_bundle_catches_paths_and_accepts_clean(tmp_path: Path):
    md = tmp_path / "clean.md"
    code = tmp_path / "code"
    code.mkdir()
    (code / "analyze.py").write_text("print('ok')\n")
    md.write_text(
        '---\nid: test\nshort_description: "Clean summary under 120 chars"\n---\n\n## Plain-language summary\nOk.\n'
    )
    assert _validate_skydex_bundle(md, code) == []

    bad_md = tmp_path / "bad.md"
    fake_local_path = "/" + "home/" + "sandbox/secret"
    bad_md.write_text(
        f'---\nid: bad\nshort_description: "Clean summary"\n---\n{fake_local_path}\n'
    )
    errs = _validate_skydex_bundle(bad_md, code)
    assert any("local filesystem path" in e for e in errs)
