# MiMo-V2.6-Distill-Qwen-9B Post-Training Project

Data ingestion, distillation, cleaning, tokenization, cross-bucket active-capped BFD packing, and Cloud TPU Trillium (`v6e`) performance verification for post-training `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`.

## Directory layout

- `configs/` — YAML configs (`data_pipeline.yaml`, `distill_deepseek.yaml`, `high_perf_training_config.yaml`).
- `data_pipeline/` — End-to-end typed, idempotent data pipeline:
  - `schema.py`, `storage.py` — Pydantic v2 schemas, PyArrow schemas, and local/GCS sharded storage.
  - `ingest.py` — Adapters for DeepSeek-V4.1-Flash, SWE-smith, OpenHands, R2E-Gym, KernelBook, DrKernel, Triton SFT, Terminal/DevOps, and local JSONL/Parquet.
  - `distill.py`, `prepare_tasks.py` — Off-peak-guarded, RMB-budget-capped parallel DeepSeek-V4.1-Flash-1214 distiller.
  - `prepare_rl_and_eval.py` — Stage B RL prompt pool and locked held-out eval suite builder.
  - `clean.py`, `verify.py` — Scrubbing, dedup, decontamination, and Gemini Decision (`gemini-decision-1`) + secondary judge verifier.
  - `tokenize_mask.py`, `pack.py`, `pack_streaming.py` — Assistant-only loss masking and low-memory streaming cross-bucket BFD packer.
  - `cli.py` — 5-stage pipeline orchestrator (`ingest,clean,verify,tokenize,pack`).
- `data/` *(gitignored)*:
  - `data/sft/distill_deepseek_v4_1_flash_8k/` — 8,000 distilled traces (320 shards, ¥404.42 RMB total).
  - `data/sft/processed/packed/{train,val}/` — **28,475** packed docs (**497.7M** train real tokens, **0.35%** padding waste, `99.99%` fill at 64k/131k).
  - `data/rl/rl_prompts.jsonl` — 8,000 executable Stage B RL prompts (`4,800` SWE, `2,000` Systems ML, `1,200` `gcloud`).
  - `data/eval/eval_locked.jsonl` — 300 locked held-out eval tasks (`150` `SWE-bench_Verified`, `150` disjoint `gcloud`).
- `perf/` — Cloud TPU `v6e-1` smoke test script and measured Trillium results (`tpu_v6e_smoke_results.json`).
- `tests/` — Behavioral tests for the data pipeline and distillation guards (`pytest`).
- `TRAINING_PLAN.md`, `PERFORMANCE_AUDIT.md` — Architecture, roofline analysis, and TRC plan.

## Common commands

```powershell
# Run unit tests
pytest tests/test_data_pipeline.py tests/test_distill.py -v -W error

# Run data pipeline stages
python -m data_pipeline.cli --config configs/data_pipeline.yaml --output-dir data/sft/processed

# Re-pack tokenized shards with low-memory streaming BFD packer
python -m data_pipeline.pack_streaming
```
