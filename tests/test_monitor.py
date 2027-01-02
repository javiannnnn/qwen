"""Unit tests for training monitor (perplexity, KL divergence, HTML dashboard)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from training.monitor import loss_to_perplexity, render_dashboard_html, write_dashboard_html


def test_loss_to_perplexity_and_overflow_guard() -> None:
    assert abs(loss_to_perplexity(0.0) - 1.0) < 1e-9
    assert abs(loss_to_perplexity(math.log(8.0)) - 8.0) < 1e-6
    assert math.isfinite(loss_to_perplexity(500.0))


def test_write_dashboard_html_with_sft_and_gspo_logs(tmp_path: Path) -> None:
    sft_log = tmp_path / "sft_metrics.jsonl"
    gspo_log = tmp_path / "gspo_metrics.jsonl"
    out_html = tmp_path / "monitor.html"

    sft_log.write_text(
        "\n".join([
            json.dumps({"step": 0, "loss": 2.0, "perplexity": math.exp(2.0), "val_loss": None, "mean_entropy": 2.4, "grad_norm": 0.9, "learning_rate": 1e-6}),
            json.dumps({"step": 1, "loss": 1.5, "perplexity": math.exp(1.5), "val_loss": 1.6, "val_perplexity": math.exp(1.6), "mean_entropy": 2.1, "grad_norm": 0.7, "learning_rate": 2e-6}),
        ]),
        encoding="utf-8",
    )
    gspo_log.write_text(
        json.dumps({"step": 0, "loss": 0.12, "approx_kl": 0.0042, "clip_fraction": 0.05, "mean_reward": 0.65, "pass_rate": 0.625, "mean_entropy": 1.9, "grad_norm": 0.4}),
        encoding="utf-8",
    )

    summary = write_dashboard_html(
        sft_metrics_path=sft_log,
        gspo_metrics_path=gspo_log,
        out_path=out_html,
    )
    assert summary["sft_steps"] == 2
    assert summary["gspo_steps"] == 1
    assert summary["sft_latest"]["perplexity"] == round(math.exp(1.5), 3)
    assert summary["gspo_latest"]["approx_kl"] == 0.0042

    content = out_html.read_text(encoding="utf-8")
    assert "Prediction Loss" in content
    assert "Perplexity" in content
    assert "Approx KL Divergence" in content
    assert "border-radius: 999" not in content
    assert "<polyline" in content


def test_render_empty_dashboard() -> None:
    content = render_dashboard_html([], [])
    assert "No data yet" in content
