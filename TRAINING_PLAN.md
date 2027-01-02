# MiMo-V2.6-Distill-Qwen-9B Post-Training Plan

Goal: Post-train `MiMo-V2.6-Distill-Qwen-9B` on Google TPU Research Cloud (TRC) using 2 GCP compute accounts (with a shared GCS bucket owned by `javian67676767@gmail.com`) to improve software engineering, systems ML engineering, and Google Cloud CLI (`gcloud`) skills, then run the final model locally on an AMD Radeon RX 6800 XT (16 GB VRAM) at 262k context within S$385 (~$296 USD) of GCP credits and a lean API budget.

---

## 1. Core design decisions

- **Skip midtraining.** `MiMo-V2.6-Distill-Qwen-9B` is already fine-tuned on 77.4B tokens of code, cybersecurity, visual coding, and agentic tasks on top of `Qwen3.5-9B`. Raw next-token midtraining breaks its thinking tags and tool-calling parser. Inject new `gcloud` and systems ML knowledge via instruction-formatted SFT and multi-turn trajectories instead.
- **Normalize every trace to the MiMo format.** `MiMo-V2.6-Distill-Qwen-9B` expects its own chat template, `--reasoning-parser mimo`, and `--tool-call-parser mimo`. Convert every public dataset trace and every generated trace into the exact MiMo template before tokenization.
- **Run deterministic execution before Jev.** Jev (`$0.042/1M` input tokens, `$0` output tokens from TypeSafe AI) does not run unit tests or compile code. First verify traces deterministically (tests pass, kernel compiles and matches reference math, `gcloud` parser accepts every flag). Only send passing traces to Jev to remove reward hacks, blind trial-and-error loops, and messy patches.
- **Strip the unused vision tower during text-only post-training.** `MiMo-V2.6-Distill-Qwen-9B` (`Qwen3_5ForConditionalGeneration`) includes a `452.7M`-parameter 27-layer ViT encoder (`9.41B` total vs `8.95B` text-only). Load and train only the text backbone (`text_config`), saving `7.24 GiB` of FP32 AdamW HBM (`0.91 GiB/chip`), `5%` of FSDP collective traffic, and `~7.2 GB` per checkpoint. Re-attach the frozen original vision weights at final export only if multimodal serving is needed.
- **Verify legal terms.** `MiMo-V2.6-Distill-Qwen-9B` is MIT-licensed. DeepSeek's API Terms of Service permit using API outputs to train and distill other models. TRC requires open research (public code, writeup, or checkpoints).

---

## 2. Data plan and exact sources (32.5k to 48.5k clean SFT traces + 8k RL tasks)

Target mix for SFT: 45% multi-turn SWE, 25% systems ML, 15% `gcloud` and terminal/DevOps, 15% replay and long-context anchor.

### A. Public Hugging Face datasets ($0)

Use `load_dataset(..., streaming=True)` to filter and write Parquet directly to GCS without downloading terabytes. Inspect 3 rows per dataset first to verify exact column names and resolved/passing flags.

| Bucket | Hugging Face dataset ID | Total rows | Teacher / focus | Target sample |
| :--- | :--- | :--- | :--- | :--- |
| SWE | `nebius/SWE-rebench-openhands-trajectories` | 67,074 | OpenHands + `Qwen3-Coder-480B-A35B-Instruct` across 1,823 Python repos | 4k to 8k resolved |
| SWE | `SWE-bench/SWE-smith-trajectories` | 76,002 | SWE-agent + Claude 3.7 Sonnet (`tool`, `xml`, `ticks` splits) | 4k to 6k passing from `tool` split (24,100 rows) |
| SWE | `nvidia/SWE-Hero-openhands-trajectories` | ~34,000 | OpenHands + `Qwen3-Coder-480B-A35B-Instruct` | 3k to 5k passing |
| SWE | `Damaru-ai/Open-SWE-Traces-bucket` | 200,000+ | OpenHands & SWE-agent + MiniMax-M2.5 (thinking) across 9 languages | 3k to 5k thinking traces (Python, Go, Rust, TS) |
| SWE | `R2E-Gym/R2EGym-SFT-Trajectories` | 3,231 | OpenHands in executable R2E-Gym repos | ~2k passing |
| Systems ML | `GPUMODE/KernelBook` | 18,162 | GPU kernel code and metadata (permissive split) | 2k to 4k verified |
| Systems ML | `hkust-nlp/drkernel-coldstart-8k` | ~8,920 | Triton kernel cold-start SFT | 2k to 3k passing |
| Systems ML | `cdreetz/triton-sft-dataset-6k-v2` | 6,000 | Triton syntax, memory ops, and blocks | 1k to 2k (dedupe vs KernelBook) |
| Systems ML | `nvidia/Nemotron-Cascade-2-SFT-Data` (or `Stage-1`/`Stage-2`) | Millions | Scientific computing, coding, agentic reasoning | 1.5k to 2.5k filtered for PyTorch, CUDA, JAX, FSDP, distributed |
| Terminal / Infra | `Lite-Coder/LiteCoder-Terminal-SFT` | Large | OpenHands, Claude Code, and Terminus CLI workflows | 1.5k to 2.5k (Linux, Docker, git, bash) |
| Terminal / Infra | `yoonholee/terminalbench-trajectories` | Varies | Terminal-Bench CLI traces (non-eval splits only) | Passing subset |
| Terminal / Infra | `rmems/k8s-crashloop-trajectories` | Smaller | Kubernetes `CrashLoopBackOff`, Helm, Terraform | Passing subset |
| Terminal / Infra | `jalpan04/devops-sft-dataset` | Smaller | ShareGPT-style DevOps and deployment tasks | Validated subset |

Alternative SWE pools if needed: `SWE-Gym/OpenHands-SFT-Trajectories`, `TIGER-Lab/SWE-Next-SFT-Trajectories`.

**RL prompt pool (~8,000 tasks):**
- 4,800 SWE tasks (`SWE-smith`, `R2E-Gym`, `nvidia/Nemotron-Cascade-RL-SWE` 27,369 rows)
- 2,000 systems ML tasks (`hkust-nlp/drkernel-rl-data` ~72k queries, `MLE-bench`, JAX/Pallas-TPU + PyTorch distributed tasks)
- 1,200 `gcloud` and infra tasks (generated against local mock GCP server)

### B. Custom `gcloud` generator (required gap)

No large public trajectory dataset exists for `gcloud` CLI commands (`autoiac-project/iac-eval` focuses on Terraform/AWS).
1. Export exact command trees and flags locally with `gcloud meta list-gcloud` and `--help` JSON dumps.
2. Generate multi-turn operations tasks covering TPU VMs, GCS lifecycle rules, IAM least-privilege bindings, VPC firewalls, GKE debugging, and `gcloud --format=json` piped with `jq`.
3. Validate every command deterministically with the local `gcloud` parser and execute stateful multi-turn scenarios against a lightweight fake-GCP HTTP server (`CLOUDSDK_API_ENDPOINT_OVERRIDES_*`). Drop any trace with invented flags or deprecated syntax.

---

## 3. Zero-waste rollout generation strategy (replaces blind API rollouts)

Blind multi-turn DeepSeek rollouts waste money (~65% fail, ~200k cumulative input tokens per task, ~$0.031 per kept trace even off-peak). Use this five-part strategy instead to drop rollout API spend to **~$12 to $18 USD (S$16 to S$23)** with equal or higher verified quality:

1. **Free RFT self-distillation on TRC TPU ($0).** After SFT v1 on the public Hugging Face datasets, serve your checkpoint via `vLLM-TPU` on the free `v6e-8` (`DP=8, TP=1` INT8) or `v5e-8` (`DP=4, TP=2` INT8) slice. Generate 15,000 to 30,000 (up to 50k) rollouts against executable `SWE-smith`, `R2E-Gym`, and mock `gcloud` tasks. Keep only runs passing deterministic tests + Jev, and log per-task pass/fail telemetry to warm-start the Stage B GSPO Active-Frontier queue.
2. **Optional larger open-weight teacher on free TRC TPU ($0).** `v6e-8` (250 GiB usable HBM) or `v5e-8` (124 GiB usable HBM) can serve a 32B model (or quantized 70B+) via `vLLM-TPU` to synthesize `gcloud` and Systems ML traces with zero API cost.
3. **Gold-patch reconstruction instead of blind trial-and-error (5x to 8x cheaper).** Start from a known working solution (merged PR diff, verified kernel, or exact `gcloud` command sequence). Ask `DeepSeek-V4.1-Flash-1214` (off-peak) in 1 to 2 calls to reconstruct a realistic step-by-step debugging trace leading to that fix. Replay every tool call inside your sandbox to verify tests pass, then run Jev to reject omniscient or unrealistic skips. Cuts cost per kept trace to ~$0.004 to $0.006.
4. **Difficulty cascade (3x cheaper).** Run every task once on your local RX 6800 XT or free TRC TPU using `MiMo-V2.6-Distill-Qwen-9B`. Keep passing traces for $0. Only escalate the failed, hardest ~30% of tasks to `DeepSeek-V4.1-Flash-1214` off-peak.
5. **Early aborts + KV cache batching.** Kill any API rollout that repeats the same error twice or hits turn 10 with no progress. Batch requests sharing identical system prompts, tool schemas, and repo context back-to-back to hit DeepSeek's **$0.003/1M cache-hit** rate (50x cheaper than $0.15/1M cache miss).

### Optional: OpenCode Go ($10/month) vs direct DeepSeek API off-peak

- OpenCode Go ($10/month) counts its $100 allowance at **peak list rates** ($0.30/1M input, $1.20/1M output), so its real value versus DeepSeek's direct **off-peak** API ($0.15/1M input, $0.60/1M output) is **~$50 (~5x discount)**, not 10x.
- Strict rolling caps limit usage to **20% per rolling 5 hours** ($20 list) and **50% per rolling week** ($50 list, resets Monday 00:00 UTC), meaning draining the full allowance takes at least **2 calendar weeks**.
- OpenCode Go enforces interactive client/session telemetry. Do not run headless bulk scraping scripts against it. If used, run real `opencode` sessions only for the small seed bank (~500 to 1,000 hard `gcloud`/Systems ML tasks), keep **Extra Usage / Pay with Credit disabled**, and enable the **Global** region under `Settings › Privacy › Regions`.
- For fast single-weekend batch distillation with explicit distillation permission in DeepSeek's ToS, use the direct DeepSeek API off-peak.

### Final zero-waste SFT pool summary

| Rollout source | Volume kept | Cost (USD) |
| :--- | :--- | :--- |
| Public Hugging Face trajectories (filtered + Jev) | 25,000 to 30,000 | $0 |
| Difficulty-cascade / gold-patch DeepSeek off-peak (hardest SWE + `gcloud` + Systems ML) | 2,500 to 3,500 | ~$12 to $18 |
| RFT self-distillation on free TRC TPU (execution + Jev verified) | 5,000 to 15,000 | $0 |
| Jev semantic filtering across kept candidates | ~15,000 traces | ~$16 |
| **Total** | **32,500 to 48,500 clean traces** | **~$28 to $34 (S$36 to S$44)** |

---

## 4. Six-stage data pipeline and quality checks

All stages read and write versioned Parquet files in a single shared regional GCS bucket (`gs://<bucket>/`) owned by **`javian67676767@gmail.com`**. Both TPU compute accounts read datasets and write run checkpoints to this bucket via cross-project IAM.

1. **Ingestion and schema unification.** Map every record into `{task_id, domain, repo_id, messages, execution_passed, token_count}` formatted strictly in MiMo's role, thinking, and tool-call schema.
2. **Decontamination.** Lock held-out evals first (150-task `SWE-bench Verified` slice, `Terminal-Bench` slice, `KernelBench`/`MLE-bench`, and 150 hand-checked `gcloud` + Systems ML tasks). Drop any training item sharing a repo commit or 13-gram Jaccard overlap > 0.5 with evals.
3. **Deterministic execution and hygiene cleaning.** Drop failed traces, invalid tool-call JSON, empty thinking blocks, truncated final turns, and repetitive n-gram loops. Strip ANSI escape codes and truncate giant binary/base64 stdout dumps.
4. **Jev semantic filtering.** Batch all 5 rubric questions into **one API request per trace** (input tokens billed once):
   - `Noul`: Did the agent edit existing tests, mock assertions, or cheat the grader? Reject if `p > 0.25`.
   - `Noul`: Did the agent claim file contents or outputs it never read? Reject if `p > 0.25`.
   - `Score` (1 to 5): Debugging discipline (hypothesis, targeted inspection, root-cause fix vs blind retries). Keep 4 and 5.
   - `Score` (1 to 5): Minimal, clean final patch or command sequence. Keep 4 and 5.
   - `Choice`: Sub-skill tag for balanced sampling.
5. **Deduplication and curriculum capping.** MinHash LSH (0.8 threshold) on assistant turns. Cap any single repo at 25 traces. Assign traces into four static length buckets (`16k`, `32k`, `64k`, `128k`).
6. **Tokenization, masking, and active-capped BFD packing.** Tokenize with MiMo's tokenizer. Mask all system, user, and tool-output tokens to `-100` so loss applies only to assistant thinking, tool calls, and final responses. Pack sequences offline using **Cross-Bucket Hole-Filling Best-Fit Decreasing (BFD)** across `{16384, 32768, 65536, 131072}` containers: place long traces first, then backfill open gaps with short traces under dual constraints (`total_tokens <= S` and `active_tokens <= 0.375 * S`, aligned to `256` for TPU v6e MXUs). This cuts padding waste from `51.0%` to `3.6%` (`1.97x` container token reduction, `0` active-cap overflows). Emit `segment_ids` to **both** block-skipping Splash Attention (8 layers, `3.38x` lower SDPA FLOPs) **and** Gated DeltaNet `conv1d` / recurrent state resets (24 layers) to prevent cross-document state leakage.

**Quality checks before full training:**
- Manually inspect 50 kept and 50 Jev-rejected traces across all buckets (tighten rules if >5% of kept traces are flawed).
- Verify turn counts cluster around 6 to 18 turns, at least 10% exceed 32k tokens, and tool logs do not drown out assistant tokens.
- Run a 300-step canary SFT on 2,000 samples per domain bucket and check held-out pass@1 before combining.
- Kill red flags immediately: edits to `test_*.py`, repeated thinking sentences, invented `gcloud beta` flags, outdated PyTorch 1.x APIs.

---

## 5. Training recipes: SFT and GSPO

Full drop-in TPU flags and slice profiles live in [configs/high_perf_training_config.yaml](configs/high_perf_training_config.yaml). Detailed roofline analysis and local JAX/XLA verification live in [PERFORMANCE_AUDIT.md](PERFORMANCE_AUDIT.md).

### Stage A: Full-parameter SFT
- **Optimizer and schedule (BF16 + Kahan AdamW):** Full fine-tuning (no LoRA needed on 8-chip TPU slices). Cosine decay, `5%` warmup, peak LR `5e-6` to `1e-5` (default `7e-6`), global batch `1M` tokens/step (constant across length buckets), **1 to 2 epochs maximum**. Do **not** use naive BF16-state AdamW: at `LR = 5e-6`, BF16 ULP (`1.56e-4` at `|w|=0.02`) freezes `97.1%` of weights. Use **BF16 Master Weights + BF16 Kahan Compensation AdamW** (`100.4%` FP32 parity) with BF16 `m` + FP32 `v` (`12 B/param`) on `v6e-8` default or 8-bit blockwise `m, v` (`8 B/param`) on `v5e-8` and 128k runs. Reclaimed HBM (`6.3` to `10.4 GiB/chip`) unlocks **`selective` remat** on `v6e-8` (`16k`/`32k`), cutting remat FLOPs by `67%`.
- **Active-Token Compacted Cut Cross-Entropy (AC-CCE):** Mandatory for `vocab_size = 248,320` (dense FP32 logits take `30.31 GiB` for one 32k sequence and OOM `v6e-8`/`v5e-8`). Compact unmasked assistant tokens (`~25%`) into a static `256`-aligned buffer before `lm_head`, then run tiled token x vocab online log-sum-exp (`B_t=1024, B_v=16384`). Cuts peak logit HBM `>500x` (`30.31 GiB` to `0.06 GiB`) and cuts `lm_head` FLOPs `3.0x` with exact gradients.
- **Tokamax Chunkwise WY Gated DeltaNet:** 24 of 32 layers are Gated DeltaNet. Enable `use_tokamax_gdn=true`, `gdn_two_pass_bf16=true`, GQA shared key-head Gram (`H_k=16` broadcast to `H_v=32`), and document-boundary `segment_ids` state resets. Use `gdn_chunk_size=256` on `v6e` (`256x256` MXU; fallback `128` if VMEM exceeds `128 MiB`) and `128` on `v5e`/`v4`.
- **Native AQT INT8 MXU training (`v6e` and `v5e` only):** TPU `v6e` (`1,836` INT8 TOPS vs `918` BF16 TFLOPS) and `v5e` (`393` vs `197`) provide a `2x` native INT8 MXU multiplier (no native FP8 MXU on `v6e`; no INT8 speedup on `v4`). Apply AQT INT8 strictly to the 32 SwiGLU FFNs and dense linear projections while keeping GDN recurrence, full-attention softmax, RMSNorm, embeddings, and `lm_head` in BF16/FP32. Start with `aqt_int8_fwd` (halves FSDP AllGather traffic + `1.25x` compute speedup + implicit QAT for final RX 6800 XT GGUF export) and promote to `aqt_int8_fwdbwd` (`1.55x` to `1.65x` step speedup) after passing the 300-step canary parity gate (`<= 0.005` nats loss delta).
- **Length bucket curriculum:** Train on packed `16k` and `32k` buckets first (`FSDP=8` at 16k; `FSDP=4 x CP=2` at 32k), then switch to `64k` and `128k` buckets (`CP=8` with FSDP sharded over all 8 chips) for the final `15%` of steps to keep 262k recall sharp.
- **Stop before entropy collapse (plus optional Muon canary):** Track validation token entropy so GSPO retains reward variance. Optionally test RMS-matched Muon on the `6.92B` 2D hidden matrices during the 300-step canary only; adopt only if held-out pass@1 beats Kahan AdamW with no format drift.

### Stage B: Group Sequence Policy Optimization (GSPO)
1. **Active-Frontier + Cooldown task curriculum:** Warm-start a task frontier queue from Week-3 RFT pass/fail outcomes so `95%` of rollouts target tasks with active reward variance (`0 < passes < k`). Demote `0/8` and `8/8` tasks to a cooldown pool re-probed at `5%` (`G_probe = 2`) to promote newly learnable tasks. Dynamically fill every step to 32 non-zero-variance groups, cutting zero-variance rollout waste from `42.4%` to `6.3%` (`1.61x` useful gradient groups per rollout).
2. Generate `G` live sandbox rollouts per task (`G = 8` on 8-chip slice, `G = 16` on pod) using `DP=8, TP=1` INT8 `vLLM-TPU` on `v6e-8` (`DP=4, TP=2` on `v5e-8`) with FP8 KV cache and hybrid prefix caching. Log rollout token log-probs directly for `pi_old` to prevent INT8/BF16 policy mismatch.
3. **Tiered deterministic grading + targeted negative reinforcement (pass-gated, zero LLM judge):**
   - **Pass-gated quality bonuses (only unlocked when deterministic checks pass):** `1.0` base pass (unit tests pass, Systems ML compiler + math check passes, or mock `gcloud` state check passes), `+0.05` for a clean/minimal diff (no leftover debug files or stray edits), and `+0.05` to `+0.15` for verified Systems ML runtime/memory speedup over baseline.
   - **Honest failure:** `0.0` (ran cleanly, valid format, no cheating).
   - **Deterministic negative penalties (`< 0.0`):** `-0.15` for malformed tool-call JSON or broken `<think>` framing; `-0.15` for thrashing loops (3+ identical consecutive failing commands with no edit in between, or hitting turn cap with zero edits); smooth DAPO soft overlong penalty (`0.0` down to `-0.20`) when approaching max token budget without finishing; and **`-0.50` hard override** for test tampering (`git diff` touching locked test files or deleted assertions — overrides `1.0` even if `pytest` exits `0`).
4. **Prefix-DAG Shared-State GSPO trainer:** Paired with turn-`k` OverlayFS forking, run the shared prompt and exploration prefix once (`batch = 1`), checkpointing the `49.12 MiB` 24-layer GDN state and 8-layer prefix KV cache, then evaluate all `G` suffixes in parallel with exact gradient aggregation back into the prefix (`2.58x` to `3.47x` lower trainer FLOPs at `70%` to `80%` shared prefix).
5. **Reference-free GSPO (`kl_coef = 0.0`) with asymmetric clipping and safeguarded advantages:** Skip allocating a frozen 9B reference model (saves `17.9 GiB` HBM and `+25%` forward compute) and use DAPO asymmetric clipping (`clip_low = 0.20, clip_high = 0.28`) with length-normalized sequence importance ratio (masking tool/terminal outputs from both policy log-probs and sequence length `|y_i|`). To prevent negative penalties or small bonuses from amplifying failed rollouts, clamp `A_i <= 0.0` whenever `r_i <= 0.0` and apply a group standard-deviation floor (`std_floor = 0.25`):

$$s_i(\theta) = \left( \frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)} \right)^{\frac{1}{|y_i|}}$$

$$J_{\text{GSPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \min\left(s_i(\theta)\widehat{A}_i, \operatorname{clip}(s_i(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\widehat{A}_i\right) \right]$$

---

## 6. Fast RL sandboxes (Tencent and MiniMax lessons on free TPU host CPUs)

Cloud TPU host VMs include large CPU/RAM pools at no extra cost (`v5e-8`: 224 vCPUs / 384 GiB RAM; `v6e-8`: 360 vCPUs / 1,440 GiB RAM). Run strictly isolated CPU sandboxes on 60% to 75% of those cores (never expose `/dev/accel*` or TPU sockets to sandboxes).

1. **Seconds to milliseconds (RAM OverlayFS + `bwrap`).** Extract base filesystems onto `tmpfs`. Spawn each rollout as a read-only lowerdir + fresh writable `tmpfs` upperdir inside Bubblewrap (`--unshare-net`, cgroup CPU/RAM limits, `timeout 30s` per command) for ~10ms to 80ms startup. Run asynchronously with 1.25x oversampling and a hard 90s kill timer to cancel stragglers.
2. **Skipping the first 79 steps (snapshot and fork).** After initial repo exploration at turn `k`, copy/reflink the tiny OverlayFS `upperdir` to fork 4 sibling branches from the same state. Pair with vLLM hybrid prefix caching (`Qwen3.5-9B` stores a fixed `49.12 MiB` recurrent state across its 24 Gated DeltaNet layers) and the Prefix-DAG GSPO trainer so neither rollouts nor policy gradients recompute the shared prefix.
3. **M x N becomes M + N (decoupled mounts).** Build one static Go/Rust tool binary (or self-contained `uv` bundle) mounted read-only at `/opt/agent-tools`. Group tasks into ~20 shared base runtime environments and mount individual git repo commits on demand, shrinking image storage from terabytes to under 100 GB.

---

## 7. Hardware constraints, TPU stack, and TRC scale-up

### Local inference on RX 6800 XT (16 GB VRAM) at 262k context
`Qwen3.5-9B` uses 8 full-attention layers (`num_key_value_heads=4`, `head_dim=256`, 32 KiB/token at FP16 = 8.00 GiB at 262k) and 24 Gated DeltaNet layers (fixed `49.12 MiB` recurrent state).

| Setup at 262k context | Weights | 262k KV + DeltaNet | Scratch + OS (est.) | Total VRAM | Fits in 16 GB? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Q4_K_M` + FP16 KV | 5.7 GiB | 8.05 GiB | 2.2 GiB | 16.0 GiB | No |
| `Q4_K_M` + `Q8_0` KV | 5.7 GiB | 4.30 GiB | 2.2 GiB | 12.2 GiB | Yes (3.8 GiB headroom) |
| `Q6_K` + `Q8_0` K / `Q4_0` V | 7.1 GiB | 3.30 GiB | 2.2 GiB | 12.6 GiB | Yes (3.4 GiB headroom) |

Use `llama.cpp` with Vulkan (`ggml-vulkan`) on Windows (or ROCm on Linux with `HSA_OVERRIDE_GFX_VERSION=10.3.0`):

```bash
llama-server -m mimo-v2.6-qwen3.5-9b-q4_k_m.gguf \
  -ngl 99 -c 262144 -fa on -ctk q8_0 -ctv q4_0 --cache-reuse 256
```

Use `--cache-reuse` so multi-turn sessions avoid slow cold 200k-token prefills on RDNA 2 (`gfx1030`).

### Cloud TPU slice sizing, parallelism, and rollout stack

All 8-chip slices (`v6e-8`, `v5e-8`) use a **`2x4` non-wraparound 2D mesh** (wraparound torus starts at `8x16`). Avoid `TP > 1` during training; use pure `FSDP` with 2D `(fsdp, context)` parameter sharding and XLA async collective fusion (`LIBTPU_INIT_ARGS` + `JAX_COMPILATION_CACHE_DIR` in [configs/high_perf_training_config.yaml](configs/high_perf_training_config.yaml)).

| TPU slice | Usable HBM | Host CPUs / RAM | Optimized SFT layout (32k) | Optimized GSPO rollout layout (`vLLM-TPU`) |
| :--- | :--- | :--- | :--- | :--- |
| `v4-8` (4 chips) | 122 GiB (`30.5/chip`) | 240 vCPUs / 400 GiB | `FSDP=2 x CP=2`, Kahan 8-bit, AC-CCE, Tokamax `C=128`, BF16 only (`25.3 GiB/chip`) | `DP=2, TP=2`, BF16 weights + FP8 KV |
| `v5e-8` (8 chips) | 124 GiB (`15.5/chip`) | 224 vCPUs / 384 GiB | `FSDP=2 x CP=4`, Kahan 8-bit, AC-CCE, Tokamax `C=128`, AQT INT8, `full` remat (`13.6 GiB/chip`) | `DP=4, TP=2`, INT8 weights + FP8 KV + hybrid prefix cache (`8.7 GiB/chip`, `~1,931` useful/hr modeled) |
| `v6e-8` Trillium (8 chips) | 250 GiB (`31.25/chip`) | 360 vCPUs / 1,440 GiB | `FSDP=8` (`16k`) / `FSDP=4 x CP=2` (`32k`) / `CP=8` (`128k`), Kahan + selective remat + AC-CCE + Tokamax `C=256` + AQT INT8 (`20.6 GiB/chip`) | `DP=8, TP=1`, INT8 weights (`8.95 GB/chip`) + FP8 KV + hybrid prefix cache, 0 ICI AllReduces (`17.0 GiB/chip`, `~4,988` useful/hr modeled) |
| `v6e-32` / `v5e-32` pod | 496 GiB to 1 TiB | 896 to 1,440 vCPUs | Hybrid `DP=4 x FSDP=4 x CP=2` (keeps per-layer FSDP intra-host on each `2x4` slice) | Disaggregated async RL: **24 rollout chips (`DP=24, TP=1`) + 8 trainer chips (`FSDP=8`)** with 1-step stale ICI DMA weight sync |

**Modeled compute multiplier summary on `v6e-8` (vs feasible BF16 MaxText baseline; verify live on TRC Day 1):**
- **SFT (32k, 1M tok/step):** `29,586` useful tok/s rises to `80,876` useful tok/s (`2.73x`, pure BF16) and `124,832` to `129,266` useful tok/s (`4.22x` to `4.37x` with AQT `W8A8` INT8 and 16k/32k buckets), completing 2 SFT epochs (~1.6B tokens) in ~4 to 6 hours.
- **Stage B GSPO (32 tasks x `G=8`):** `DP=8, TP=1` INT8 rollouts + hybrid prefix cache + Active-Frontier curriculum (`4.44x` rollout efficiency) plus Prefix-DAG ref-free trainer (`5.41x` faster step) yield a **`5.05x`** end-to-end useful RL compute multiplier (`191 s` per 225 useful rollouts vs `605 s` per 141 useful rollouts).

**Stack:** JAX + MaxText (`qwen3_5.py` with `use_tokamax_gdn`) + Tunix (native GSPO) + `vLLM-TPU` (`tpu-inference`), with `EasyDeL` as backup. **Caveat:** TPUs cannot execute NVIDIA CUDA/Triton kernels; keep CUDA/Triton in SFT and run Systems ML RL verification on PyTorch/JAX distributed logic, XLA/Pallas-TPU kernels, and profiling scripts.

### Multi-account GCP & shared GCS layout

The project separates **storage** (1 GCP account) from **TPU compute** (2 GCP accounts):

| Role | Account / Project | Responsibility |
| :--- | :--- | :--- |
| Storage & registry | `javian67676767@gmail.com` | Owns `gs://<bucket>/` (datasets, XLA cache, checkpoints, eval reports, logs), Artifact Registry, and the S$385 credit pool |
| TPU Compute Account A | Compute GCP project A | Primary TRC TPU slice (`v6e-8` / `v5e-8` / `v4-8`) for Stage A SFT and Stage B GSPO |
| TPU Compute Account B | Compute GCP project B | Secondary TRC TPU slice for parallel canary probes, Week-3 RFT rollouts, locked evals, or Stage B continuation |

**Required cross-account setup before launching training:**

1. **Grant cross-project GCS IAM from `javian67676767@gmail.com`.** Give the TPU VM service account (typically `<PROJECT_NUMBER>-compute@developer.gserviceaccount.com`) of **both** Compute Account A and Compute Account B object read/write access on the shared bucket:
   ```bash
   gcloud storage buckets add-iam-policy-binding gs://<bucket> \
     --member="serviceAccount:<COMPUTE_A_PROJECT_NUM>-compute@developer.gserviceaccount.com" \
     --role="roles/storage.objectUser"

   gcloud storage buckets add-iam-policy-binding gs://<bucket> \
     --member="serviceAccount:<COMPUTE_B_PROJECT_NUM>-compute@developer.gserviceaccount.com" \
     --role="roles/storage.objectUser"
   ```
   (Use `--billing-project` / `gcp_project` pointing to the active compute project when invoking GCS clients if needed, and keep credentials isolated per VM—never copy `javian67676767@gmail.com` user credentials onto TPU VMs.)
2. **Isolate write prefixes across the 2 compute accounts.** Never let Account A and Account B write to the same checkpoint directory concurrently. Keep immutable datasets at `gs://<bucket>/data/` and namespace mutable outputs per run/account:
   - `gs://<bucket>/checkpoints/account_a/<run_id>/`
   - `gs://<bucket>/checkpoints/account_b/<run_id>/`
   - `gs://<bucket>/xla_cache/qwen3_5_9b/` (safe to share when keyed by JAX/libtpu version)
   When handing off from SFT (Account A) to RFT or GSPO (Account B), pass `--resume-from` pointing at Account A's finalized `best` checkpoint and write new checkpoints under Account B's prefix.
3. **Region alignment and egress control.** Create `gs://<bucket>` in the exact same region as the primary TRC TPU zone for `$0` internal transfer. If Account A and Account B receive TPU quota in **different** regions, inter-region GCS egress is billed to `javian67676767@gmail.com`—minimize it by copying packed shards once into each TPU host's RAM (`tmpfs`) at job startup rather than re-streaming every epoch.
4. **Verify TRC compliance.** Ensure both compute accounts are billing-enabled GCP projects (required by TRC) and adhere to Google TRC program rules (open research requirement, public code/writeup, and no duplicate-account abuse).

### TRC scale-up dossier (day 20)
Submit a 2-page report with:
1. Baseline `MiMo-V2.6-Distill-Qwen-9B` vs SFT eval scores across SWE, Terminal-Bench, `gcloud`, and Systems ML.
2. Unconverged GSPO learning curve (steps 0, 100, 250, 500) showing rising pass@1 and healthy entropy.
3. Profiler metrics: tokens/sec, MFU, and sandbox wait time (<10%) proving the run is compute-bound.
4. Public GitHub repo and Hugging Face model card links.

---

## 8. Updated budget breakdown

Exchange rate used: `1 SGD ≈ $0.768 USD` (385 SGD ≈ $296 USD).

### Bucket A: Covered by TRC across 2 compute accounts ($0)
| Component | Configuration | USD | SGD |
| :--- | :--- | :--- | :--- |
| Cloud TPU starter slices (30 days x 2 accounts) | `v6e-8`, `v5e-8`, or `v4-8` on Compute Account A & B | $0 | S$0 |
| Bundled TPU host CPUs / RAM | 224 to 360 vCPUs, 384 to 1,440 GiB RAM per host | $0 | S$0 |
| Stage 2 scaled pod (upon approval) | `v5e-32` / `v6e-32` / `v4-64` | $0 | S$0 |

### Bucket B: Covered by S$385 ($296 USD) GCP credits (`javian67676767@gmail.com`)
Put the shared GCS bucket in the same region as your primary TRC TPU zone for `$0` intra-region transfer. Note that any minor ancillary charges on Compute Accounts A & B (if not free-tier covered) require active billing on those projects, and any cross-region GCS reads from a mismatched TPU region are billed to `javian67676767@gmail.com`.

| Component | Assumptions (3 months) | USD | SGD |
| :--- | :--- | :--- | :--- |
| GCS Standard Regional (`javian67676767@gmail.com`) | ~400 GB avg at `$0.020/GB/mo` + Class A/B ops | $28 | S$36 |
| Cross-region GCS egress buffer (if TPU zones differ) | One-time `tmpfs` staging per run (~150–300 GB) | $0 to $15 | S$0 to S$20 |
| Persistent disk staging (optional) | 250 GB PD-Balanced x 2 mo (`$0` if streaming to `tmpfs`) | $50 | S$65 |
| Burst Spot CPU sandbox VM (optional) | `n2d-standard-32` Spot + 375 GB Local SSD x 100 hrs (`$0` if using TPU host CPUs) | $50 | S$65 |
| Artifact Registry, IP, minimal logs | 20 GB base images, verbose Cloud Logging disabled | $15 | S$20 |
| **GCP credits spent (lean plan)** | **Leaves S$179 to S$199 ($138 to $153 USD) buffer for Stage 2** | **$143 to $158** | **S$186 to S$206** |

### Bucket C: Out-of-pocket cash (updated zero-waste rollout plan)
| Component | Assumptions | USD | SGD |
| :--- | :--- | :--- | :--- |
| Public Hugging Face datasets | 25k to 30k filtered traces | $0 | S$0 |
| RFT self-distillation + optional TPU teacher | 5k to 15k+ verified traces on free TRC TPU | $0 | S$0 |
| DeepSeek V4.1 Flash off-peak (cascade + gold-patch) | 2,500 to 3,500 hard SWE, `gcloud`, and Systems ML traces *(or $10 OpenCode Go for 2-week interactive seed bank)* | $12 to $18 | S$16 to S$23 |
| TypeSafe AI `Jev` filtering | ~15,000 traces at 25k avg tokens = 375M input tokens at `$0.042/1M`, `$0` output | $16 | S$21 |
| Optional judge spot-check | 150 edge traces (`$0` if manual) | $0 to $6 | S$0 to S$8 |
| Local RX 6800 XT | Owned hardware | $0 | S$0 |
| **Out-of-pocket total** | **Down from ~$100 USD (S$130) in blind-rollout plan** | **~$28 to $40** | **S$36 to S$52** |

### Cost guardrails
- Keep only the latest 2 checkpoints plus the best validation checkpoint (each full 9B text-only checkpoint is ~65 to 136 GB after stripping the vision tower).
- Hard-code off-peak UTC scheduling in the DeepSeek script.
- Disable Cloud Logging ingestion on sandbox containers; write logs to `tmpfs` and upload compressed Parquet summaries per batch.

---

## 9. Four-week execution order

1. **Week 1 (Local, $0 TPU).** Download `MiMo-V2.6-Distill-Qwen-9B` (`Q4_K_M` GGUF), verify 262k VRAM fit and `--cache-reuse` on RX 6800 XT, lock the 150-task held-out eval suite, record baseline scores, and submit TRC application (`v6e-8` first choice, `v5e-8` second).
2. **Week 2 (Data factory, ~$28 to $34 USD).** Stream and filter Hugging Face datasets to GCS, build the `gcloud` spec extractor and mock server, run difficulty-cascade / gold-patch DeepSeek off-peak (or OpenCode Go seed bank), filter with deterministic checks + Jev, pack offline with cross-bucket active-capped BFD (`16k/32k/64k/128k`), and manually audit 100 samples.
3. **Week 3 (TRC days 1 to 10, Calibration + SFT + RFT).** On Day 1, strip the `452.7M` vision tower, capture an XProf trace to confirm Tokamax `C=256` VMEM fit and >80% XLA collective overlap, and complete the logit-parity check. Run 300-step canary SFT probes comparing BF16 vs `aqt_int8_fwd` vs `aqt_int8_fwdbwd` (and optional Muon) per domain. Train full SFT v1 (~4 to 6 hours on `v6e-8` across `{16k, 32k, 64k, 128k}` BFD buckets). Launch `DP=8, TP=1` INT8 `vLLM-TPU` to generate 15k to 30k free RFT self-distillation traces while logging per-task pass/fail telemetry to warm-start the Stage B GSPO Active-Frontier queue.
4. **Week 4 (TRC days 11 to 25, GSPO + TRC dossier).** Bring up `tmpfs` OverlayFS + `bwrap` sandbox pool on TPU host CPUs (`1.25x` async oversampling, turn-`k` 4-way forking), confirm `<100ms` startup and `<10%` TPU idle wait, run 300 to 500 reference-free Prefix-DAG GSPO steps with Active-Frontier curriculum, and submit the day-20 scale-up dossier requesting `v6e-32` for disaggregated async RL (`24` rollout + `8` trainer chips).
