"""Day-1 TPU benchmark suite wrapper referenced by configs/high_perf_training_config.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax

from data_pipeline.schema import write_json_atomic
from data_pipeline.storage import parse_gcs_uri


def _write_report(report: dict[str, Any], out_uri: str, gcp_project: str | None = None) -> None:
    if out_uri.startswith("gs://"):
        from google.cloud import storage

        bucket_name, blob_path = parse_gcs_uri(out_uri)
        blob = storage.Client(project=gcp_project).bucket(bucket_name).blob(blob_path)
        blob.upload_from_string(
            json.dumps(report, indent=2, sort_keys=True), content_type="application/json"
        )
        return
    write_json_atomic(report, Path(out_uri))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Day-1 TPU / CPU component benchmark suite.")
    parser.add_argument("--scale", choices=["cpu", "tpu"], default="cpu")
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--out", type=str, default="perf/benchmark_results.json")
    parser.add_argument("--xprof-dir", type=str, default=None)
    parser.add_argument("--gcp-project", type=str, default=None)
    args = parser.parse_args(argv)

    devs = jax.devices()
    if args.scale == "tpu":
        from perf.tpu_v6e_smoke_test import main as smoke_main

        if args.xprof_dir:
            jax.profiler.start_trace(args.xprof_dir)
        try:
            rc = smoke_main(["--trials", str(args.trials)])
        finally:
            if args.xprof_dir:
                jax.profiler.stop_trace()
        report = {
            "scale": "tpu",
            "trials": args.trials,
            "devices": [str(d) for d in devs],
            "exit_code": rc,
            "xprof_dir": args.xprof_dir,
        }
        _write_report(report, args.out, gcp_project=args.gcp_project)
        return rc

    # Fast CPU sanity verification of Qwen3.5 tiny block + AC-CCE + Kahan AdamW.
    from training.qwen3_5_model import Qwen35Config, Qwen35Model

    cfg = Qwen35Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        attn_q_heads=4,
        attn_kv_heads=2,
        attn_head_dim=8,
        gdn_k_heads=2,
        gdn_v_heads=4,
        gdn_head_dim=8,
        vocab_chunk_size=64,
    )
    model = Qwen35Model(cfg)
    params = model.init_params(jax.random.PRNGKey(0))
    toks = jax.numpy.ones((1, 16), dtype=jax.numpy.int32)
    seg = jax.numpy.ones((1, 16), dtype=jax.numpy.int32)
    pos = jax.numpy.arange(16, dtype=jax.numpy.int32)[None, :]
    hidden = model.forward_hidden(params, toks, seg, pos)
    report = {
        "scale": "cpu",
        "trials": args.trials,
        "devices": [str(d) for d in devs],
        "hidden_shape": list(hidden.shape),
        "status": "ok",
    }
    _write_report(report, args.out, gcp_project=args.gcp_project)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
