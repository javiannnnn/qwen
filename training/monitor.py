"""Lightweight monitoring dashboard and CLI summary for SFT and GSPO metrics."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any


def loss_to_perplexity(loss: float) -> float:
    """Convert natural-log cross-entropy loss to perplexity with overflow guard."""
    return math.exp(min(max(float(loss), -80.0), 80.0))


def load_jsonl_rows(path: Path | None) -> list[dict[str, Any]]:
    """Load non-empty JSONL metric records from disk if the file exists."""
    if path is None or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def summarize_metrics(
    sft_rows: list[dict[str, Any]],
    gspo_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract latest scalar health indicators for SFT and GSPO runs."""
    summary: dict[str, Any] = {"sft_steps": len(sft_rows), "gspo_steps": len(gspo_rows)}
    if sft_rows:
        last = sft_rows[-1]
        loss = float(last["loss"])
        val_loss = last.get("val_loss")
        summary["sft_latest"] = {
            "step": last["step"],
            "loss": round(loss, 4),
            "perplexity": round(float(last.get("perplexity", loss_to_perplexity(loss))), 3),
            "val_loss": round(float(val_loss), 4) if val_loss is not None else None,
            "val_perplexity": (
                round(float(last.get("val_perplexity", loss_to_perplexity(float(val_loss)))), 3)
                if val_loss is not None
                else None
            ),
            "mean_entropy": round(float(last["mean_entropy"]), 4),
            "grad_norm": round(float(last["grad_norm"]), 4),
            "learning_rate": last["learning_rate"],
            "tokens_per_sec": round(float(last.get("tokens_per_sec", 0.0)), 1),
            "mfu": round(float(last.get("mfu", 0.0)), 4),
            "entropy_collapsed": bool(last.get("entropy_collapsed", False)),
        }
    if gspo_rows:
        last = gspo_rows[-1]
        summary["gspo_latest"] = {
            "step": last["step"],
            "loss": round(float(last["loss"]), 4),
            "approx_kl": round(float(last["approx_kl"]), 6),
            "clip_fraction": round(float(last["clip_fraction"]), 4),
            "mean_reward": round(float(last["mean_reward"]), 4),
            "pass_rate": round(float(last["pass_rate"]), 4),
            "mean_entropy": round(float(last["mean_entropy"]), 4),
            "grad_norm": round(float(last["grad_norm"]), 4),
        }
    return summary


def _build_svg_polyline(
    values: list[float],
    *,
    width: int = 440,
    height: int = 120,
    color: str = "#22d3ee",
) -> str:
    if not values:
        return '<svg viewBox="0 0 440 120" class="chart"><text x="12" y="64" fill="rgba(255,255,255,0.4)" font-size="12">No data yet</text></svg>'
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else 1.0
    pad_x, pad_y = 8.0, 12.0
    usable_w = width - 2 * pad_x
    usable_h = height - 2 * pad_y
    n = len(values)
    pts: list[str] = []
    for idx, val in enumerate(values):
        x = pad_x + (usable_w * idx / (n - 1) if n > 1 else usable_w / 2.0)
        y = pad_y + usable_h * (1.0 - (val - lo) / span)
        pts.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<line x1="{pad_x}" y1="{pad_y}" x2="{width - pad_x}" y2="{pad_y}" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>'
        f'<line x1="{pad_x}" y1="{height - pad_y}" x2="{width - pad_x}" y2="{height - pad_y}" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>'
        f'<text x="{pad_x}" y="{pad_y + 10}" fill="rgba(255,255,255,0.45)" font-size="10">{hi:.4g}</text>'
        f'<text x="{pad_x}" y="{height - pad_y - 4}" fill="rgba(255,255,255,0.45)" font-size="10">{lo:.4g}</text>'
        f"</svg>"
    )


def _metric_block(label: str, value: str, values: list[float], color: str = "#22d3ee") -> str:
    return (
        '<div class="metric">'
        f'<div class="metric-head"><span class="label">{html.escape(label)}</span>'
        f'<span class="value">{html.escape(value)}</span></div>'
        f"{_build_svg_polyline(values, color=color)}"
        "</div>"
    )


def render_dashboard_html(
    sft_rows: list[dict[str, Any]],
    gspo_rows: list[dict[str, Any]],
) -> str:
    """Render a self-contained dark-theme HTML monitoring dashboard."""
    summary = summarize_metrics(sft_rows, gspo_rows)
    sft_loss = [float(r["loss"]) for r in sft_rows]
    sft_ppl = [float(r.get("perplexity", loss_to_perplexity(float(r["loss"])))) for r in sft_rows]
    sft_val_loss = [float(r["val_loss"]) for r in sft_rows if r.get("val_loss") is not None]
    sft_ent = [float(r["mean_entropy"]) for r in sft_rows]
    sft_mfu = [float(r.get("mfu", 0.0)) * 100.0 for r in sft_rows]

    gspo_kl = [float(r["approx_kl"]) for r in gspo_rows]
    gspo_loss = [float(r["loss"]) for r in gspo_rows]
    gspo_reward = [float(r["mean_reward"]) for r in gspo_rows]
    gspo_pass = [float(r["pass_rate"]) for r in gspo_rows]

    sft_latest = summary.get("sft_latest") or {}
    gspo_latest = summary.get("gspo_latest") or {}

    def _fmt(val: Any, fmt_str: str = ".4f") -> str:
        return "—" if val is None else format(val, fmt_str)

    sft_section = "".join([
        _metric_block("Prediction Loss (CE)", _fmt(sft_latest.get("loss")), sft_loss),
        _metric_block("Perplexity (exp loss)", _fmt(sft_latest.get("perplexity"), ".3f"), sft_ppl),
        _metric_block("MFU (%)", _fmt(None if sft_latest.get("mfu") is None else sft_latest["mfu"] * 100.0, ".1f"), sft_mfu),
        _metric_block("Val Loss", _fmt(sft_latest.get("val_loss")), sft_val_loss, color="rgba(241,245,249,0.8)"),
        _metric_block("Token Entropy (nats)", _fmt(sft_latest.get("mean_entropy")), sft_ent, color="rgba(241,245,249,0.65)"),
    ])
    gspo_section = "".join([
        _metric_block("Approx KL Divergence", _fmt(gspo_latest.get("approx_kl"), ".6f"), gspo_kl),
        _metric_block("GSPO Policy Loss", _fmt(gspo_latest.get("loss")), gspo_loss),
        _metric_block("Mean Reward", _fmt(gspo_latest.get("mean_reward")), gspo_reward, color="rgba(241,245,249,0.8)"),
        _metric_block("Pass Rate", _fmt(gspo_latest.get("pass_rate")), gspo_pass, color="rgba(241,245,249,0.65)"),
    ])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>MiMo-V2.6 Qwen-9B Training Monitor</title>
<style>
  :root {{
    --bg: #0b0d10;
    --line: rgba(255, 255, 255, 0.10);
    --ink: #f1f5f9;
    --muted: rgba(241, 245, 249, 0.58);
    --accent: #22d3ee;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 32px;
    background: var(--bg);
    color: var(--ink);
    font-family: "Space Grotesk", "Plus Jakarta Sans", "Bahnschrift", "Segoe UI Variable", sans-serif;
    font-variant-numeric: tabular-nums;
  }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 28px;
  }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.01em; }}
  h2 {{ margin: 28px 0 12px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 500; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 24px;
    padding-bottom: 24px;
    border-bottom: 1px solid var(--line);
  }}
  .metric {{ padding-top: 8px; border-top: 1px solid var(--line); }}
  .metric-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }}
  .label {{ color: var(--muted); font-size: 12px; letter-spacing: 0.02em; }}
  .value {{ font-size: 20px; font-weight: 600; color: var(--ink); }}
  .chart {{ width: 100%; height: 120px; display: block; }}
</style>
</head>
<body>
  <header>
    <h1>MiMo-V2.6-Distill-Qwen-9B · Training Monitor</h1>
    <span class="meta">SFT steps: {len(sft_rows)} · GSPO steps: {len(gspo_rows)} · Auto-refresh 30s</span>
  </header>
  <h2>Stage A · SFT (Prediction Loss, Perplexity &amp; Entropy)</h2>
  <section class="grid">{sft_section}</section>
  <h2>Stage B · GSPO (KL Divergence, Loss, Reward &amp; Pass Rate)</h2>
  <section class="grid">{gspo_section}</section>
</body>
</html>
"""


def write_dashboard_html(
    *,
    sft_metrics_path: Path | None = None,
    gspo_metrics_path: Path | None = None,
    out_path: Path = Path("runs/monitor.html"),
) -> dict[str, Any]:
    """Read SFT/GSPO JSONL logs, write monitor HTML, and return summary dict."""
    sft_rows = load_jsonl_rows(sft_metrics_path)
    gspo_rows = load_jsonl_rows(gspo_metrics_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_dashboard_html(sft_rows, gspo_rows), encoding="utf-8")
    return summarize_metrics(sft_rows, gspo_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build HTML monitor from SFT/GSPO JSONL logs.")
    parser.add_argument("--sft-metrics", type=Path, default=None)
    parser.add_argument("--gspo-metrics", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/monitor.html"))
    args = parser.parse_args(argv)

    summary = write_dashboard_html(
        sft_metrics_path=args.sft_metrics,
        gspo_metrics_path=args.gspo_metrics,
        out_path=args.out,
    )
    print(json.dumps({"out": str(args.out), **summary}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
