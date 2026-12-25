#!/usr/bin/env python3
"""Generate standalone interactive HTML dashboards under dashboard/."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DASH_DIR = ROOT / "dashboard"


def _base_html(title: str, subtitle: str, body_html: str, script_js: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #f8f9fa; --card: #ffffff; --fg: #1f2328; --muted: #59636e;
    --border: #d0d7de; --primary: #5e35b1; --accent: #00897b; --warn: #d84315;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0f1419; --card: #161b22; --fg: #e6edf3; --muted: #8b949e;
      --border: #30363d; --primary: #b39ddb; --accent: #4db6ac; --warn: #ff8a65;
    }}
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; line-height: 1.5; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px 0; font-size: 1.65rem; }}
  .sub {{ color: var(--muted); margin: 0 0 20px 0; font-size: 0.95rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--primary); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
  .two {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .pass {{ color: var(--accent); font-weight: 600; }}
  .fail {{ color: var(--warn); font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{title}</h1>
  <p class="sub">{subtitle}</p>
  {body_html}
</div>
<script>
{script_js}
</script>
</body>
</html>"""


def build_holdout_dashboard():
    hc = json.loads((ROOT / "data" / "holdout_comparison.json").read_text())
    hb = hc["holdout_baseline"]
    hp = hc["holdout_champion"]
    op = hc["opt_champion"]

    sub_rows = ""
    for cls_name in sorted(hp.get("subclasses", {}).keys()):
        b_s = hb["subclasses"].get(cls_name, {})
        c_s = hp["subclasses"][cls_name]
        if "tpr_at_0.5" in c_s:
            metric_str = f"TPR@0.5: {b_s.get('tpr_at_0.5', 0):.3f} -> <b>{c_s['tpr_at_0.5']:.3f}</b> | Param Rec: {b_s.get('param_recovery', 0):.3f} -> <b>{c_s['param_recovery']:.3f}</b>"
        else:
            metric_str = f"FPR@0.5: {b_s.get('fpr_at_0.5', 0):.3f} -> <b>{c_s['fpr_at_0.5']:.3f}</b>"
        sub_rows += f"<tr><td>{cls_name}</td><td>{c_s['n']}</td><td>{metric_str}</td><td>{c_s.get('median_score', 0):.3f}</td></tr>"

    body = f"""
    <div class="grid">
      <div class="kpi"><div class="lbl">Sealed Holdout S (Champion)</div><div class="val">{hp['S']:.4f}</div></div>
      <div class="kpi"><div class="lbl">Sealed Holdout S (Baseline)</div><div class="val">{hb['S']:.4f}</div></div>
      <div class="kpi"><div class="lbl">Holdout PR-AUC / F0.5</div><div class="val">{hp['pr_auc']:.3f} / {hp['f05']:.3f}</div></div>
      <div class="kpi"><div class="lbl">Holdout Impostor FPR</div><div class="val">{hp['fpr_impostor']:.3f}</div></div>
    </div>
    <div class="card"><div id="barPlot" style="height:360px;"></div></div>
    <div class="card">
      <h3>40% Sealed Holdout Subclass Breakdown</h3>
      <table><thead><tr><th>Subclass</th><th>N</th><th>Baseline -> Champion</th><th>Median Score</th></tr></thead><tbody>{sub_rows}</tbody></table>
    </div>"""

    js = f"""
    const metrics = ['S', 'PR-AUC', 'F0.5', 'Recovery', 'Impostor FPR'];
    const baseV = [{hb['S']:.4f}, {hb['pr_auc']:.4f}, {hb['f05']:.4f}, {hb['recovery']:.4f}, {hb['fpr_impostor']:.4f}];
    const champV = [{hp['S']:.4f}, {hp['pr_auc']:.4f}, {hp['f05']:.4f}, {hp['recovery']:.4f}, {hp['fpr_impostor']:.4f}];
    const optV = [{op['S']:.4f}, {op['pr_auc']:.4f}, {op['f05']:.4f}, {op['recovery']:.4f}, {op['fpr_impostor']:.4f}];
    Plotly.newPlot('barPlot', [
      {{ x: metrics, y: baseV, name: 'Starter Baseline (Holdout)', type: 'bar', marker: {{color: '#90a4ae'}} }},
      {{ x: metrics, y: champV, name: 'Evolved Champion (Holdout)', type: 'bar', marker: {{color: '#5e35b1'}} }},
      {{ x: metrics, y: optV, name: 'Evolved Champion (60% Opt)', type: 'bar', marker: {{color: '#00897b'}} }}
    ], {{ barmode: 'group', title: 'Frozen Benchmark Performance: Baseline vs Evolved Champion', yaxis: {{title: 'Metric Value'}} }}, {{responsive: true}});
    """
    (DASH_DIR / "benchmark_holdout_dashboard.html").write_text(
        _base_html("Nihan-Mass-Lab: Sealed 40% Holdout Verification", "Gaia DR4 + SPHEREx DR1 Dark Companion Benchmark", body, js)
    )


def build_discovery_dashboard():
    df = pd.read_parquet(ROOT / "data" / "discovery_scored.parquet")
    ch_counts = df["channel"].value_counts().to_dict()
    n_high = int(((df["score"] >= 0.5) & (df["m2_pred"] >= 1.2)).sum())
    body = f"""
    <div class="grid">
      <div class="kpi"><div class="lbl">Phase 2 Targets Scored</div><div class="val">{len(df)}</div></div>
      <div class="kpi"><div class="lbl">Score >= 0.5 & M2 >= 1.2</div><div class="val">{n_high}</div></div>
      <div class="kpi"><div class="lbl">Channel 0 (cl=2)</div><div class="val">{ch_counts.get('channel_0', 0)}</div></div>
      <div class="kpi"><div class="lbl">Channels A + B</div><div class="val">{len(df) - ch_counts.get('channel_0', 0)}</div></div>
    </div>
    <div class="two">
      <div class="card"><div id="massScorePlot" style="height:380px;"></div></div>
      <div class="card"><div id="skyPlot" style="height:380px;"></div></div>
    </div>"""
    channels = sorted(df["channel"].unique().tolist())
    traces_ms = []
    traces_sky = []
    for ch in channels:
        sub = df[df["channel"] == ch]
        traces_ms.append({
            "x": sub["m2_pred"].round(3).tolist(),
            "y": sub["score"].round(4).tolist(),
            "text": sub["bench_id"].tolist(),
            "mode": "markers",
            "type": "scatter",
            "name": ch,
        })
        traces_sky.append({
            "x": sub["ra"].round(3).tolist(),
            "y": sub["dec"].round(3).tolist(),
            "text": [f"{b} (score={s:.2f}, M2={m:.2f})" for b, s, m in zip(sub["bench_id"], sub["score"], sub["m2_pred"])],
            "mode": "markers",
            "type": "scatter",
            "name": ch,
        })
    js = f"""
    Plotly.newPlot('massScorePlot', {json.dumps(traces_ms)}, {{title: 'Inferred M2 vs Dark-Companion Score (568 Targets)', xaxis: {{title: 'Predicted M2 [Msun]', range: [0, 30]}}, yaxis: {{title: 'Champion Score'}}}}, {{responsive: true}});
    Plotly.newPlot('skyPlot', {json.dumps(traces_sky)}, {{title: 'All-Sky Distribution (ICRS RA / Dec)', xaxis: {{title: 'RA [deg]'}}, yaxis: {{title: 'Dec [deg]'}}}}, {{responsive: true}});
    """
    (DASH_DIR / "discovery_sky_dashboard.html").write_text(
        _base_html("Nihan-Mass-Lab: Phase 2 All-Sky Discovery Sweep", "568 Gaia DR4 + SPHEREx DR1 Targets Across Channels 0, A, and B", body, js)
    )


def build_critic_dashboard():
    cdf = pd.read_csv(ROOT / "data" / "critic_audit_summary.csv")
    n_surv = int(cdf["overall_survivor"].sum())
    rows_html = ""
    for _, r in cdf.sort_values(["overall_survivor", "champion_score"], ascending=[False, False]).head(40).iterrows():
        cls = "pass" if r["overall_survivor"] else "fail"
        rows_html += (
            f"<tr><td>{r['bench_id']}</td><td>{r['channel']}</td><td>{r['champion_score']:.3f}</td>"
            f"<td>{r['mcmc_m2_p50']:.2f} [{r['mcmc_m2_p16']:.2f}, {r['mcmc_m2_p84']:.2f}]</td>"
            f"<td>{r['delta_bic_ir']:+.1f}</td><td>{r['loto_pass']}</td>"
            f"<td class='{cls}'>{r['overall_survivor']}</td></tr>"
        )
    body = f"""
    <div class="grid">
      <div class="kpi"><div class="lbl">Audited Candidates</div><div class="val">{len(cdf)}</div></div>
      <div class="kpi"><div class="lbl">Undefeated Survivors</div><div class="val">{n_surv}</div></div>
      <div class="kpi"><div class="lbl">IR Veto Passed (dBIC > +10)</div><div class="val">{int(cdf['ir_pass'].sum())}</div></div>
      <div class="kpi"><div class="lbl">LOTO Jackknife Passed</div><div class="val">{int(cdf['loto_pass'].sum())}</div></div>
    </div>
    <div class="card"><div id="bicPlot" style="height:380px;"></div></div>
    <div class="card">
      <h3>Adversarial Skeptic Critic Audit Ledger (Top 40)</h3>
      <table><thead><tr><th>Target</th><th>Channel</th><th>Score</th><th>MCMC M2 [16-84%]</th><th>Delta BIC_IR</th><th>LOTO</th><th>Survivor</th></tr></thead><tbody>{rows_html}</tbody></table>
    </div>"""
    valid = cdf.dropna(subset=["mcmc_m2_p50", "delta_bic_ir"])
    js = f"""
    Plotly.newPlot('bicPlot', [{{
      x: {valid['mcmc_m2_p50'].round(3).tolist()},
      y: {valid['delta_bic_ir'].round(2).tolist()},
      text: {valid['bench_id'].tolist()},
      mode: 'markers',
      type: 'scatter',
      marker: {{ size: 9, color: {valid['champion_score'].round(3).tolist()}, colorscale: 'Viridis', showscale: true, colorbar: {{title: 'Score'}} }}
    }}], {{
      title: 'MCMC Companion Mass vs SPHEREx+IR Twin-Binary Delta BIC_IR',
      xaxis: {{title: 'MCMC Median M2 [Msun]'}},
      yaxis: {{title: 'Delta BIC_IR (H1 - H0)'}},
      shapes: [
        {{type: 'line', x0: 0, x1: 30, y0: 10, y1: 10, line: {{dash: 'dash', color: '#00897b'}}}},
        {{type: 'line', x0: 1.2, x1: 1.2, y0: -50, y1: 100, line: {{dash: 'dot', color: '#d84315'}}}}
      ]
    }}, {{responsive: true}});
    """
    (DASH_DIR / "critic_audit_dashboard.html").write_text(
        _base_html("Nihan-Mass-Lab: Phase 3 Adversarial Critic Audit", "Campbell MCMC + SPHEREx Twin-Binary IR Veto + LOTO Jackknife", body, js)
    )


def main():
    DASH_DIR.mkdir(parents=True, exist_ok=True)
    build_holdout_dashboard()
    build_discovery_dashboard()
    build_critic_dashboard()
    print("Generated 3 HTML dashboards under dashboard/.")


if __name__ == "__main__":
    main()
