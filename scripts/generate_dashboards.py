#!/usr/bin/env python3
"""Generate standalone interactive Phase 3 HTML dashboards under dashboard/."""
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
    color-scheme: light dark;
    --bg: light-dark(#f8f9fa, #11131a);
    --card: light-dark(#ffffff, #1b1e29);
    --fg: light-dark(#1f2328, #e8eaed);
    --muted: light-dark(#59636e, #9aa0a6);
    --border: light-dark(#d0d7de, #2e3342);
    --primary: light-dark(#4f44e1, #8b82ff);
    --accent: light-dark(#00897b, #4db6ac);
    --warn: light-dark(#d84315, #ff8a65);
    --gold: light-dark(#b45309, #fbbf24);
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; line-height: 1.5; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px 0; font-size: 1.65rem; }}
  .sub {{ color: var(--muted); margin: 0 0 20px 0; font-size: 0.95rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--primary); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 20px; overflow-x: auto; }}
  .two {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .pass {{ color: var(--accent); font-weight: 600; }}
  .fail {{ color: var(--warn); font-weight: 600; }}
  .gold {{ color: var(--gold); font-weight: 600; }}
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


def build_holdout_dashboard() -> None:
    hc = json.loads((ROOT / "data" / "holdout_comparison.json").read_text())
    hb = hc["holdout_baseline"]
    hc1 = hc["holdout_champion"]
    hp = hc["holdout_physics_clean"]
    op = hc["opt_physics_clean"]
    rt = hc.get("runtime_benchmark_162", {})

    sub_rows = ""
    for cls_name in sorted(hp.get("subclasses", {}).keys()):
        b_s = hb["subclasses"].get(cls_name, {})
        c1_s = hc1["subclasses"].get(cls_name, {})
        p_s = hp["subclasses"][cls_name]
        if "tpr_at_0.5" in p_s:
            m_str = (
                f"TPR@0.5: {b_s.get('tpr_at_0.5', 0):.3f} / {c1_s.get('tpr_at_0.5', 0):.3f} / <b>{p_s['tpr_at_0.5']:.3f}</b> | "
                f"Param Rec: {b_s.get('param_recovery', 0):.3f} / {c1_s.get('param_recovery', 0):.3f} / <b>{p_s['param_recovery']:.3f}</b>"
            )
        else:
            m_str = f"FPR@0.5: {b_s.get('fpr_at_0.5', 0):.3f} / {c1_s.get('fpr_at_0.5', 0):.3f} / <b class='pass'>{p_s['fpr_at_0.5']:.3f}</b>"
        sub_rows += (
            f"<tr><td>{cls_name}</td><td>{p_s['n']}</td><td>{m_str}</td>"
            f"<td>{b_s.get('median_score', 0):.3f} / {c1_s.get('median_score', 0):.3f} / <b>{p_s.get('median_score', 0):.3f}</b></td></tr>"
        )

    body = f"""
    <div class="grid">
      <div class="kpi"><div class="lbl">v2 Physics-Clean Holdout S</div><div class="val">{hp['S']:.4f}</div></div>
      <div class="kpi"><div class="lbl">v1 Cand-332 Holdout S</div><div class="val">{hc1['S']:.4f}</div></div>
      <div class="kpi"><div class="lbl">v0 Starter Holdout S</div><div class="val">{hb['S']:.4f}</div></div>
      <div class="kpi"><div class="lbl">v2 Holdout PR-AUC / F0.5</div><div class="val">{hp['pr_auc']:.4f} / {hp['f05']:.4f}</div></div>
      <div class="kpi"><div class="lbl">v2 Holdout Recovery / FPR</div><div class="val">{hp['recovery']:.4f} / {hp['fpr_impostor']:.4f}</div></div>
    </div>
    <div class="card"><div id="barPlot" style="height:390px;"></div></div>
    <div class="card">
      <h3>Locked 40% Sealed Holdout Subclass Breakdown (N = {hp['n_total']}; v0 / v1_cand332 / v2_physics_clean)</h3>
      <p style="color:var(--muted);font-size:0.86rem;margin-top:0;">
        Harness lock SHA-256 verified: <code>{hc.get('harness_lock_file_sha256', '')[:24]}...</code> |
        162-target CPU runtime: v0={rt.get('v0_cpu_s_total', 0):.1f}s, v1={rt.get('v1_cand332_cpu_s_total', 0):.1f}s, v2={rt.get('v2_physics_clean_cpu_s_total', 0):.1f}s.
      </p>
      <table>
        <thead><tr><th>Subclass</th><th>N</th><th>Metrics (v0 / v1 / v2)</th><th>Median Score (v0 / v1 / v2)</th></tr></thead>
        <tbody>{sub_rows}</tbody>
      </table>
    </div>"""

    js = f"""
    const metrics = ['Composite S', 'PR-AUC', 'ROC-AUC', 'F0.5', 'Param Recovery', 'Impostor FPR'];
    const v0 = [{hb['S']:.4f}, {hb['pr_auc']:.4f}, {hb['roc_auc']:.4f}, {hb['f05']:.4f}, {hb['recovery']:.4f}, {hb['fpr_impostor']:.4f}];
    const v1 = [{hc1['S']:.4f}, {hc1['pr_auc']:.4f}, {hc1['roc_auc']:.4f}, {hc1['f05']:.4f}, {hc1['recovery']:.4f}, {hc1['fpr_impostor']:.4f}];
    const v2h = [{hp['S']:.4f}, {hp['pr_auc']:.4f}, {hp['roc_auc']:.4f}, {hp['f05']:.4f}, {hp['recovery']:.4f}, {hp['fpr_impostor']:.4f}];
    const v2o = [{op['S']:.4f}, {op['pr_auc']:.4f}, {op['roc_auc']:.4f}, {op['f05']:.4f}, {op['recovery']:.4f}, {op['fpr_impostor']:.4f}];
    Plotly.newPlot('barPlot', [
      {{ x: metrics, y: v0, name: 'v0 Starter Baseline (40% Holdout)', type: 'bar', marker: {{color: '#90a4ae'}} }},
      {{ x: metrics, y: v1, name: 'v1 Champion 332 (40% Holdout)', type: 'bar', marker: {{color: '#0284c7'}} }},
      {{ x: metrics, y: v2h, name: 'v2 Physics-Clean (40% Holdout)', type: 'bar', marker: {{color: '#4f44e1'}} }},
      {{ x: metrics, y: v2o, name: 'v2 Physics-Clean (60% Opt)', type: 'bar', marker: {{color: '#00897b'}} }}
    ], {{
      barmode: 'group',
      title: 'Zero-Leakage Sealed Holdout Comparison (N = 65)',
      yaxis: {{title: 'Metric Value (0 to 1)', range: [0, 1.05]}},
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      legend: {{orientation: 'h', y: 1.12}}
    }}, {{responsive: true}});
    """
    (DASH_DIR / "benchmark_holdout_dashboard.html").write_text(
        _base_html(
            "Nihan-Mass-Lab: Sealed 40% Holdout Verification",
            "Three-Way Evaluation: v0 Starter Baseline vs v1 Champion 332 vs v2 Physics-Clean Solver (Gaia DR4 + SPHEREx DR1)",
            body,
            js,
        )
    )


def build_discovery_dashboard() -> None:
    df = pd.read_parquet(ROOT / "data" / "discovery_scored.parquet")
    ch_counts = df["channel"].value_counts().to_dict()
    n_v2_prom = int(df["v2_promoted"].sum()) if "v2_promoted" in df.columns else int((df["v2_score"] >= 0.5).sum())
    n_crit = int(df["critic_promoted"].sum()) if "critic_promoted" in df.columns else n_v2_prom
    n_high_mass = int(((df["v2_score"] >= 0.5) & (df["v2_m2_pred"] >= 1.2)).sum())

    body = f"""
    <div class="grid">
      <div class="kpi"><div class="lbl">All-Sky Enriched Targets</div><div class="val">{len(df)}</div></div>
      <div class="kpi"><div class="lbl">v2 Score &ge; 0.5 &amp; M2 &ge; 1.2</div><div class="val">{n_high_mass}</div></div>
      <div class="kpi"><div class="lbl">Promoted to 7-Gate Critic</div><div class="val">{n_crit}</div></div>
      <div class="kpi"><div class="lbl">Channel 0 (DR4 CL2)</div><div class="val">{ch_counts.get('channel_0', 0)}</div></div>
      <div class="kpi"><div class="lbl">Channel A / Channel B</div><div class="val">{ch_counts.get('channel_a_acc', 0) + ch_counts.get('channel_a_ruwe', 0)} / {ch_counts.get('channel_b_bh', 0) + ch_counts.get('channel_b_ns', 0)}</div></div>
    </div>
    <div class="two">
      <div class="card"><div id="massScorePlot" style="height:400px;"></div></div>
      <div class="card"><div id="skyPlot" style="height:400px;"></div></div>
    </div>
    <div class="card"><div id="v1v2Plot" style="height:360px;"></div></div>"""

    channels = sorted(df["channel"].unique().tolist())
    traces_ms, traces_sky, traces_cmp = [], [], []
    for ch in channels:
        sub = df[df["channel"] == ch]
        m2_c = np.clip(sub["v2_m2_pred"].fillna(0.0).to_numpy(), 0.0, 35.0)
        traces_ms.append({
            "x": [round(float(x), 3) for x in m2_c],
            "y": [round(float(y), 4) for y in sub["v2_score"].fillna(0.0)],
            "text": [f"{b} | P={p:.1f}d | M2={m:.2f} Msun | dBIC_IR={d:+.1f}" for b, p, m, d in zip(sub["bench_id"], sub["v2_period_pred"].fillna(0), sub["v2_m2_pred"].fillna(0), sub["v2_dbic_ir"].fillna(0))],
            "mode": "markers",
            "type": "scatter",
            "name": ch,
        })
        traces_sky.append({
            "x": [round(float(x), 3) for x in sub["ra"]],
            "y": [round(float(y), 3) for y in sub["dec"]],
            "text": [f"{b} (v2={s:.2f}, M2={m:.2f} Msun)" for b, s, m in zip(sub["bench_id"], sub["v2_score"].fillna(0), sub["v2_m2_pred"].fillna(0))],
            "mode": "markers",
            "type": "scatter",
            "name": ch,
        })
        traces_cmp.append({
            "x": [round(float(x), 4) for x in sub["v1_score"].fillna(0.0)],
            "y": [round(float(y), 4) for y in sub["v2_score"].fillna(0.0)],
            "text": sub["bench_id"].tolist(),
            "mode": "markers",
            "type": "scatter",
            "name": ch,
        })

    js = f"""
    const baseL = {{paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)'}};
    Plotly.newPlot('massScorePlot', {json.dumps(traces_ms)}, Object.assign({{}}, baseL, {{
      title: 'v2 Physics-Clean Companion Mass vs Score (568 Targets)',
      xaxis: {{title: 'Predicted M2 [Msun] (clipped at 35)', range: [0, 36]}},
      yaxis: {{title: 'v2 Physics-Clean Score', range: [-0.02, 1.05]}}
    }}), {{responsive: true}});
    Plotly.newPlot('skyPlot', {json.dumps(traces_sky)}, Object.assign({{}}, baseL, {{
      title: 'All-Sky Target Distribution (ICRS RA / Dec)',
      xaxis: {{title: 'RA [deg]'}}, yaxis: {{title: 'Dec [deg]'}}
    }}), {{responsive: true}});
    Plotly.newPlot('v1v2Plot', {json.dumps(traces_cmp)}, Object.assign({{}}, baseL, {{
      title: 'Dual-Solver Agreement: v1 Champion 332 vs v2 Physics-Clean',
      xaxis: {{title: 'v1_cand332 Score'}}, yaxis: {{title: 'v2_physics_clean Score'}}
    }}), {{responsive: true}});
    """
    (DASH_DIR / "discovery_sky_dashboard.html").write_text(
        _base_html(
            "Nihan-Mass-Lab: Phase 3 All-Sky Discovery Sweep",
            "568 Gaia DR4 + SPHEREx DR1 Enriched Targets Scored Across Channels 0, A, and B",
            body,
            js,
        )
    )


def build_critic_dashboard() -> None:
    cdf = pd.read_csv(ROOT / "data" / "critic_audit_summary.csv")
    n_surv = int(cdf["overall_survivor"].sum())
    n_dark_ns = int((cdf["final_tier"] == "UNDEFEATED_7GATE_DARK_NS").sum())
    n_cl2_bh = int((cdf["final_tier"] == "CL2_INDEPENDENTLY_CONFIRMED_DARK_BH").sum())
    n_unc = int((cdf["final_tier"] == "ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED").sum())
    n_ref = int((cdf["final_tier"] == "REFUTED").sum())
    n_gold_rv = int((cdf["rv_verdict"] == "GOLD_JOINT_ASTRO_RV_CONFIRMED").sum())

    tier_order = {
        "CL2_INDEPENDENTLY_CONFIRMED_DARK_BH": 0,
        "UNDEFEATED_7GATE_DARK_NS": 1,
        "DARK_SURVIVOR_RV_TENSION_CAVEAT": 2,
        "ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED": 3,
        "REFUTED": 4,
    }
    cdf["_rank"] = cdf["final_tier"].map(lambda x: tier_order.get(str(x), 9))
    top_df = cdf.sort_values(["_rank", "delta_bic_ir", "m2_p05_msun"], ascending=[True, False, False]).head(45)

    rows_html = ""
    for _, r in top_df.iterrows():
        tier = str(r["final_tier"])
        cls = "pass" if r["overall_survivor"] else ("gold" if "UNCONSTRAINED" in tier or "CAVEAT" in tier else "fail")
        m2_s = f"{r['m2_med_msun']:.2f} (P05={r['m2_p05_msun']:.2f})" if pd.notna(r["m2_med_msun"]) else "N/A"
        p_s = f"{r['period_med_d']:.1f} d" if pd.notna(r["period_med_d"]) else "N/A"
        bic_s = f"{r['delta_bic_ir']:+.1f}" if pd.notna(r["delta_bic_ir"]) else "N/A"
        ctrl_s = f"{int(r['n_controls_fetched'])} ({r['controls_pass']})" if pd.notna(r["n_controls_fetched"]) and int(r["n_controls_fetched"]) > 0 else "—"
        rows_html += (
            f"<tr><td>{r['source_id']}</td><td>{r['channel']}</td><td>{p_s}</td><td>{m2_s}</td>"
            f"<td>{r['rv_verdict']}</td><td>{r['phot_verdict']}</td><td>{r['sed_status']}</td>"
            f"<td>{bic_s}</td><td>{ctrl_s}</td><td class='{cls}'>{tier}</td></tr>"
        )

    body = f"""
    <div class="grid">
      <div class="kpi"><div class="lbl">Targets Audited (7 Gates)</div><div class="val">{len(cdf)}</div></div>
      <div class="kpi"><div class="lbl">Overall Dark 7-Gate Survivors</div><div class="val">{n_surv} ({n_cl2_bh} BH + {n_dark_ns} NS)</div></div>
      <div class="kpi"><div class="lbl">Gold Joint Astro+RV Confirmed</div><div class="val">{n_gold_rv}</div></div>
      <div class="kpi"><div class="lbl">Astrometric (SED Unconstrained)</div><div class="val">{n_unc}</div></div>
      <div class="kpi"><div class="lbl">Refuted by 7-Gate Critic</div><div class="val">{n_ref}</div></div>
    </div>
    <div class="two">
      <div class="card"><div id="bicPlot" style="height:400px;"></div></div>
      <div class="card"><div id="tierBar" style="height:400px;"></div></div>
    </div>
    <div class="card">
      <h3>Phase 3 7-Gate Adversarial Critic Ledger (Top 45 Ranked by Tier &amp; Evidence)</h3>
      <table>
        <thead><tr><th>Gaia DR4 ID</th><th>Channel</th><th>Period</th><th>MCMC M2 (Msun)</th><th>Gate 2 RV</th><th>Gate 3 Phot</th><th>Gate 5 SED</th><th>Delta BIC_IR</th><th>Controls</th><th>Final Tier</th></tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>"""

    valid = cdf.dropna(subset=["m2_med_msun", "delta_bic_ir"]).copy()
    valid["m2_clip"] = np.clip(valid["m2_med_msun"], 0.0, 25.0)
    valid["bic_clip"] = np.clip(valid["delta_bic_ir"], -150.0, 400.0)
    tier_colors = {
        "CL2_INDEPENDENTLY_CONFIRMED_DARK_BH": "#4f44e1",
        "UNDEFEATED_7GATE_DARK_NS": "#00897b",
        "DARK_SURVIVOR_RV_TENSION_CAVEAT": "#d97706",
        "ASTROMETRIC_SURVIVOR_SED_UNCONSTRAINED": "#0284c7",
        "REFUTED": "#dc2626",
    }
    scatter_traces = []
    for tier, color in tier_colors.items():
        sub = valid[valid["final_tier"] == tier]
        if len(sub) == 0:
            continue
        scatter_traces.append({
            "x": [round(float(x), 3) for x in sub["m2_clip"]],
            "y": [round(float(y), 2) for y in sub["bic_clip"]],
            "text": [f"Gaia DR4 {s} ({c}) | P={p:.1f}d | M2={m:.2f} Msun | dBIC={d:+.1f} | {rv}" for s, c, p, m, d, rv in zip(sub["source_id"], sub["channel"], sub["period_med_d"].fillna(0), sub["m2_med_msun"], sub["delta_bic_ir"], sub["rv_verdict"])],
            "mode": "markers",
            "type": "scatter",
            "name": tier,
            "marker": {"size": 10 if "DARK" in tier else 7, "color": color, "opacity": 0.9 if "DARK" in tier else 0.65},
        })

    ctab = pd.crosstab(cdf["channel"], cdf["final_tier"])
    bar_traces = []
    for tier, color in tier_colors.items():
        if tier in ctab.columns:
            bar_traces.append({
                "x": ctab.index.tolist(),
                "y": [int(v) for v in ctab[tier].tolist()],
                "name": tier,
                "type": "bar",
                "marker": {"color": color},
            })

    js = f"""
    const baseL = {{paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)'}};
    Plotly.newPlot('bicPlot', {json.dumps(scatter_traces)}, Object.assign({{}}, baseL, {{
      title: 'MCMC Companion Mass vs SPHEREx+IR Delta BIC_IR (262 Audited Targets)',
      xaxis: {{title: 'MCMC Median M2 [Msun] (clipped at 25)'}},
      yaxis: {{title: 'Delta BIC_IR (H1 - H0, clipped [-150, 400])'}},
      legend: {{orientation: 'h', y: -0.25}},
      shapes: [
        {{type: 'line', x0: 0, x1: 25, y0: 10, y1: 10, line: {{dash: 'dash', color: '#00897b'}}}},
        {{type: 'line', x0: 1.2, x1: 1.2, y0: -150, y1: 400, line: {{dash: 'dot', color: '#d84315'}}}},
        {{type: 'line', x0: 3.0, x1: 3.0, y0: -150, y1: 400, line: {{dash: 'dot', color: '#4f44e1'}}}}
      ]
    }}), {{responsive: true}});
    Plotly.newPlot('tierBar', {json.dumps(bar_traces)}, Object.assign({{}}, baseL, {{
      barmode: 'stack',
      title: '7-Gate Final Tier Breakdown by Discovery Channel',
      xaxis: {{title: 'Discovery Channel'}},
      yaxis: {{title: 'Target Count'}},
      legend: {{orientation: 'h', y: -0.25}}
    }}), {{responsive: true}});
    """
    (DASH_DIR / "critic_audit_dashboard.html").write_text(
        _base_html(
            "Nihan-Mass-Lab: Phase 3 7-Gate Adversarial Critic Audit",
            "Campbell MCMC + Gaia DR4 RV/Photometry + 200-Draw Bootstrap/LOTO + SPHEREx DR1 IR Veto + 15-Star Matched Controls",
            body,
            js,
        )
    )


def main() -> None:
    DASH_DIR.mkdir(parents=True, exist_ok=True)
    build_holdout_dashboard()
    build_discovery_dashboard()
    build_critic_dashboard()
    print("Generated 3 Phase 3 HTML dashboards under dashboard/.")


if __name__ == "__main__":
    main()
