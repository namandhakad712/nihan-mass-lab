#!/usr/bin/env python3
"""Export Wave 2C Skydex finding bundles with PR-ready `findings/code/` paths.

Catch #1 helper: inside `nihan-mass-lab`, Wave 2C bundles live under `findings_wave2/`
so Wave 1 `findings/` remains completely untouched. When opening PR #3 (Bundle B)
and PR #4 (Bundle A) on `macrogrants/skydex`, Skydex requires each finding under
`findings/<slug>.md` with code assets under `findings/code/<slug>/`.

This utility exports one or both Wave 2C bundles into a target directory (or directly
into a local `skydex` git checkout), rewrites every `findings_wave2/code/` path in
YAML frontmatter and prose to `findings/code/`, runs the exported `analyze.py` from
the destination root, and optionally invokes `check_finding.py` to assert exit code 0.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WAVE2_DIR = ROOT / "findings_wave2"

BUNDLES = {
    "pr3": "gaia-dr4-wave2-uv-giant-audit-and-rvs-refutations",
    "pr4": "gaia-dr4-spherex-wave2-super-chandrasekhar-heroes",
}


def export_bundle(slug: str, dest_root: Path, check_script: Path | None = None) -> Path:
    src_md = WAVE2_DIR / f"{slug}.md"
    src_code = WAVE2_DIR / "code" / slug
    if not src_md.exists() or not src_code.is_dir():
        raise FileNotFoundError(f"Missing Wave 2 bundle source: {src_md} or {src_code}")

    dst_findings = dest_root / "findings"
    dst_code = dst_findings / "code" / slug
    dst_findings.mkdir(parents=True, exist_ok=True)
    if dst_code.exists():
        shutil.rmtree(dst_code)
    shutil.copytree(src_code, dst_code)

    text = src_md.read_text(encoding="utf-8")
    rewritten = text.replace("findings_wave2/code/", "findings/code/")
    if "findings_wave2" in rewritten:
        raise RuntimeError(f"Residual 'findings_wave2' reference remained in {slug}.md")

    dst_md = dst_findings / f"{slug}.md"
    dst_md.write_text(rewritten, encoding="utf-8")

    # Verify exported analyze.py runs cleanly from destination root
    cmd_analyze = [sys.executable, "-u", f"findings/code/{slug}/analyze.py"]
    res = subprocess.run(cmd_analyze, cwd=str(dest_root), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Exported analyze.py failed for {slug} (exit {res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )

    # Optionally run macrogrants/skydex scripts/check_finding.py
    if check_script is not None and check_script.exists():
        cmd_chk = [sys.executable, "-u", str(check_script), f"findings/{slug}.md"]
        res_chk = subprocess.run(cmd_chk, cwd=str(dest_root), capture_output=True, text=True)
        if res_chk.returncode != 0:
            raise RuntimeError(
                f"check_finding.py failed for exported {slug} (exit {res_chk.returncode}):\n"
                f"{res_chk.stdout}\n{res_chk.stderr}"
            )
        print(f"[check_finding.py PASS] {dst_md}\n{res_chk.stdout.strip()}")

    print(f"[EXPORTED & VERIFIED] {dst_md} + {dst_code}")
    return dst_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Wave 2C Skydex PR bundles with findings/code/ paths.")
    parser.add_argument(
        "--bundle",
        choices=["pr3", "pr4", "all"],
        default="all",
        help="Which Wave 2C PR bundle to export (pr3=Bundle B UV/RVS audit, pr4=Bundle A GOLD Super-Chandra, all=both).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        required=True,
        help="Destination repository root (creates dest/findings/<slug>.md and dest/findings/code/<slug>/).",
    )
    parser.add_argument(
        "--check-script",
        type=Path,
        default=None,
        help="Optional path to macrogrants/skydex scripts/check_finding.py to verify exported bundles.",
    )
    args = parser.parse_args()

    keys = ["pr3", "pr4"] if args.bundle == "all" else [args.bundle]
    args.dest.mkdir(parents=True, exist_ok=True)
    for k in keys:
        export_bundle(BUNDLES[k], args.dest, args.check_script)


if __name__ == "__main__":
    main()
