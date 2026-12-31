# Performance audit and compute multiplier study for MiMo-V2.6-Distill-Qwen-9B on Cloud TPU

Goal: maximize useful post-training progress (tokens per second, MFU, and gradient-producing RL rollouts per TPU-hour) for `MiMo-V2.6-Distill-Qwen-9B` on Google TPU Research Cloud (`v6e-8`, `v5e-8`, `v4-8`, and `v6e-32` scale-up) without fabricating TPU measurements or breaking mathematical correctness.

Every number in this report carries an explicit provenance tag. Local execution and compiler counts come from JAX 0.9.1 on this workstation (`perf/local_xla_verification.json`), verified by `pytest` (`8 passed`). Cloud TPU throughput and step times are first-principles roofline projections (`perf/tpu_roofline.py`) grounded in verified `Qwen3.5-9B` shapes and Google Cloud TPU hardware specifications, paired with a Day-1 TPU + XProf verification command.

---

## Executive summary

An end-to-end audit of [TRAINING_PLAN.md](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/TRAINING_PLAN.md) reveals three findings that reshape the 30-day TRC compute budget.

1. **Stage B GSPO and RFT dominate total TPU-hours.** On `v6e-8`, 2 epochs of SFT over 40k traces (~1.6B tokens) take ~4 to 10 hours. By contrast, 500 GSPO steps (256 rollouts per step at 24k average tokens, or 3.07B rollout tokens plus 3.07B policy-training tokens) consume >80% of the 30-day TPU budget, with `vLLM-TPU` rollout generation taking ~75% to 85% of each GSPO step.
2. **The literal plan OOMs or stalls silently on Day 1.** Three hidden failure modes sit inside the current plan.
   - `vocab_size = 248,320` creates a `30.31 GiB` FP32 logits tensor for a single 32k sequence (`[1, 32768, 248320]`), exceeding usable HBM on both `v6e-8` (`31.25 GiB/chip`) and `v5e-8` (`15.5 GiB/chip`) before model weights or activations load `[Verified: exact arithmetic]`.
   - Naive BF16-state AdamW (suggested for `v5e-8` and `v4-8`) stalls completely at the plan's `5e-6` learning rate because BF16 ULP at `|w| = 0.02` is `1.56e-4` (31x larger than the step). In our 200-step JAX test, `97.07%` of weights never updated and loss dropped by only `2.5%` of FP32 AdamW `[Measured: JAX 0.9.1]`.
   - Standard MaxText `segment_ids` packing isolates only the 8 full-attention layers. Without document-boundary state resets in the 24 Gated DeltaNet layers, packed trajectories leak recurrent state across unrelated tasks (`0.313` max output error in our negative control) `[Measured: JAX 0.9.1]`.
3. **Eight multiplicative optimizations compound to 4.2x to 5.1x higher useful throughput over a tuned conventional baseline.**
   - **SFT (`v6e-8`, 32k):** `29,586` useful tokens/s (feasible BF16 MaxText baseline) rises to `80,876` useful tokens/s (`2.73x`, pure BF16) and `124,832` to `129,266` useful tokens/s (`4.22x` to `4.37x`, adding native INT8 AQT MXU execution and 16k/32k length buckets) while dropping peak HBM from `27.35 GiB` to `20.61 GiB/chip` `[Modeled: TPU roofline]`.
   - **Stage B GSPO (`v6e-8`, 32 tasks x 8 rollouts):** rollout throughput rises from `1,124` to `4,988` useful rollouts/hour (`4.44x`), policy training steps drop from `154.2 s` to `28.5 s` (`5.41x`), and combined useful rollouts per TPU-second rise **`5.05x`** `[Modeled: TPU roofline]`.

---

## Phase 1. System audit and execution pipeline map

All architectural parameters below are verified against the Hugging Face `config.json` for `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` (`Qwen3_5ForConditionalGeneration`) and Google Cloud TPU documentation.

### 1.1 Existing system inventory (all 14 audit categories)

| Category | Verified specification from `TRAINING_PLAN.md`, `config.json`, and TPU docs |
| :--- | :--- |
| Model architecture and parameter count | Hybrid multimodal `Qwen3_5ForConditionalGeneration`. **8,953,803,264** text parameters (`6.920B` non-embedding + `1.017B` `embed_tokens` + `1.017B` untied `lm_head`) plus **452,657,664** vision tower parameters (`27`-layer ViT, `hidden=1152`), totaling **9,406,460,928** checkpoint parameters `[Verified: perf/tpu_roofline.py]`. 32 text layers in a 3:1 hybrid pattern: **24 Gated DeltaNet** linear-attention layers (`H_k=16`, `H_v=32`, `d_k=d_v=128`, `conv1d=4`) and **8 Full Gated Attention** layers (`H_q=16`, `H_kv=4`, `d_head=256`, `attn_output_gate=true`, `partial_rotary_factor=0.25`, `rope_theta=1e6`). SwiGLU FFN (`d=4096`, `ff=12288`) accounts for `4.832B` params (`54.0%` of text params). |
| Training framework and versions | Planned TPU stack: JAX + MaxText (`src/maxtext/models/qwen3_5.py` with `use_tokamax_gdn` Mosaic TPU adapter) + Tunix (GSPO) + `vLLM-TPU` (`tpu-inference`). Local verification environment: Python `3.14.0`, JAX `0.9.1` (1 CPU device, 14 logical cores), PyTorch `2.14.0+cpu`, pytest `9.0.2`. Exact TRC TPU software pins are not yet locked in `TRAINING_PLAN.md` (gap flagged in Phase 2). |
| TPU generation and configuration | Primary TRC target: `v6e-8` Trillium (`918` BF16 TFLOPS, `1,836` INT8 TOPS, `32 GB` / `31.25 GiB` usable HBM at `1,638 GB/s`, `128 MiB` VMEM, two `256x256` MXUs per chip, `800 GB/s` bidir ICI, `360` host vCPUs / `1,440 GiB` RAM). Fallback 1: `v5e-8` (`197` BF16 TFLOPS, `393` INT8 TOPS, `16 GB` / `15.5 GiB` usable HBM at `819 GB/s`, `128 MiB` VMEM, four `128x128` MXUs, `400 GB/s` bidir ICI, `224` vCPUs / `384 GiB` RAM). Fallback 2: `v4-8` (4 chips, 8 TensorCores, `275` BF16/INT8 TFLOPS, `32 GB` / `30.5 GiB` usable HBM at `1,200 GB/s`, `16 MiB` VMEM per TensorCore, `800 GB/s` bidir ICI). |
| Number of TPU chips and topology | Starter slice: 8 chips in a **`2x4` non-wraparound 2D mesh** (`v6e-8` / `v5e-8`, single host) or 4 chips in `2x2x1` (`v4-8`). Stage 2 scale-up: 32 chips in a **`4x8` non-wraparound 2D mesh** (`v6e-32` / `v5e-32`, 4 hosts). Wraparound torus links only begin at `8x16` and `16x16` on v5e/v6e. |
| Global and per-device batch sizes | SFT: 32 to 64 global sequences (~1M to 2M tokens/step). On 8 chips at 32k context, 1M tokens/step requires `4` to `8` gradient-accumulation microbatches at `microbatch=1` per DP replica. GSPO: 32 tasks/step x `G=8` rollouts = `256` sequences/step (`~6.14M` tokens/step at 24k avg length) on 8 chips, or `G=16` (`512` sequences/step) on a 32-chip pod. |
| Sequence length and vocabulary size | `vocab_size = 248,320` (untied). SFT length ramp: `32,768` for Epoch 1, `65,536` to `131,072` for final 15% of steps. Native context limit is `262,144`. Corpus has `>=10%` traces >32k and `~75%` masked non-assistant tokens (system prompts, tool schemas, file reads, terminal stdout). |
| Precision and numerical formats | Plan assumes BF16 weights/activations with FP32 AdamW on `v6e-8` and Adafactor or unspecified "BF16-state AdamW" on `v5e-8`/`v4-8`. Plan does **not** use TPU v6e/v5e's native 2x INT8 MXU compute (`1,836` / `393` TOPS) during training or rollouts. TPU v6e has no native FP8 MXU hardware. |
| Optimizer and LR scheduler | Full-parameter AdamW (`peak LR = 5e-6` to `1e-5`, cosine decay, `5%` warmup, 1 to 2 epochs) for SFT. GSPO uses sequence-level length-normalized importance ratio with symmetric clipping `epsilon`, no explicit KL term shown. |
| Parallelism and sharding strategy | Plan mentions FSDP on 8 chips and context parallelism (CP) at 128k, without specifying axis layouts, 2D `(fsdp, context)` parameter sharding, `TP=1` vs `TP>1` tradeoffs for rollouts, or inter-host `DP x FSDP` partitioning on `v6e-32`. |
| Attention implementation | Only 8 of 32 layers are Full GQA Attention (`32 KiB/token` FP16 KV). 24 of 32 layers are Gated DeltaNet (`49.12 MiB` fixed FP32 recurrent state + conv buffer across 24 layers). Plan does not specify chunked WY GDN kernels, chunk sizes, or segment-skipping Splash Attention. |
| Data loading and preprocessing pipeline | Six-stage offline pipeline writing versioned Parquet files to regional GCS (`gs://<bucket>/`), with deterministic test execution, Jev semantic filtering, MinHash LSH deduplication, `-100` masking on non-assistant tokens, and MaxText `segment_ids` packing. |
| Compilation strategy and execution graph | Unspecified in `TRAINING_PLAN.md`. Without `scan_layers=true`, static bucket shapes (`16k/32k/64k/128k`), static AC-CCE capacity buckets, and `JAX_COMPILATION_CACHE_DIR`, XLA compilation will thrash or fail on dynamic active-token shapes. |
| Current memory consumption | No HBM budget existed for training. Our exact audit shows the literal naive plan needs **`128.38 GiB/chip`** on `v6e-8` (OOM by `97.1 GiB`), and even a chunked-GDN + FP32 AdamW setup with dense logits needs **`63.48 GiB/chip`** (OOM on both `v6e-8` and `v5e-8`) `[Modeled: perf/tpu_roofline.py]`. |
| Existing performance benchmarks | None recorded in `TRAINING_PLAN.md` (Week 1 baseline evals and Week 3 TRC profiling have not run yet). Local JAX 0.9.1 XLA microbenchmarks and HLO inspections are now established in [local_xla_verification.json](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/local_xla_verification.json). |

### 1.2 Complete training execution pipeline map

```
[GCS Parquet] -> Host CPU Prefetch & Packing -> H2D DMA (PCIe/ICI)
                                                      |
   +--------------------------------------------------+
   | SFT / GSPO Policy Forward + Backward (per microbatch across 32 layers)
   |   1. Embed lookup [B_loc, S_loc, 4096] (1.017B params, FSDP AllGather)
   |   2. 24x Gated DeltaNet layers (75% of layers, 1.618B params):
   |        - FSDP Weight AllGather (overlapped behind previous layer)
   |        - Dense projections in_proj_qkv / z / a / b + out_proj (MXU compute)
   |        - Causal conv1d (k=4) + Chunked WY recurrence (VMEM/MXU, segment-reset)
   |        - SwiGLU FFN (151M params/layer, 4.832B total = 54% of dense FLOPs)
   |   3. 8x Full Gated Attention layers (25% of layers, 0.470B params):
   |        - Q+gate / K / V / O projections (MXU compute)
   |        - Splash Attention + Ring CP KV exchange (at S >= 32k, 32 KiB/tok)
   |        - SwiGLU FFN
   |   4. LM Head + Masked Loss (1.017B params, V=248,320):
   |        - Naive: [B_loc, S_loc, 248320] FP32 HBM cliff (30.31 GiB at 32k!)
   |        - Optimized: Compact active tokens -> Chunked CCE (0.06 GiB peak)
   |   5. Backward + Remat + FSDP Gradient ReduceScatter -> Optimizer Update
   +--------------------------------------------------+
   | Stage B GSPO Outer Loop (80%+ of total 30-day TRC TPU-hours)
   |   1. vLLM-TPU Rollout Generation (HBM-BW bound decode + multi-turn prefill)
   |   2. Host CPU Bubblewrap + tmpfs OverlayFS Sandbox Execution (360 vCPUs)
   |   3. Group Advantage Filtering (42% zero-variance drop under uniform sampling)
   |   4. In-Memory / Async ICI Weight Sync (Trainer -> Rollout Replicas)
   +--------------------------------------------------+
```

---

## Phase 2. Performance bottleneck analysis

### 2.1 Ridge-point physics and FLOP distribution

TPU v6e has a BF16 ridge point of **`560.4 FLOPs/byte`** and an INT8 ridge point of **`1,120.9 OPs/byte`** (`v5e`: `240.5` BF16 / `479.9` INT8; `v4`: `229.2` both) `[Verified: perf/tpu_roofline.py]`. Any kernel below those arithmetic intensities stalls the MXUs on HBM bandwidth.

For a `1,048,576`-token SFT step at `S = 32,768` (`feasible baseline`, unpacked, `full` remat, `75,322.5 TFLOPs` total) `[Modeled: perf/tpu_roofline.py]`:
- **SwiGLU FFN (32 layers):** `30,399.3 TFLOPs` (`40.4%`)
- **Rematerialization recompute (`full` policy):** `17,230.8 TFLOPs` (`22.9%`)
- **Gated DeltaNet linear projections (24 layers):** `10,178.9 TFLOPs` (`13.5%`)
- **Full-attention SDPA (8 layers, causal):** `7,881.3 TFLOPs` (`10.5%`, drops to `4,329.3 TFLOPs` with segment-skipping)
- **LM head + cross-entropy (`V = 248,320`):** `6,399.2 TFLOPs` (`8.5%`, drops to `1,812.2 TFLOPs` with AC-CCE)
- **Full-attention linear projections (8 layers):** `2,955.9 TFLOPs` (`3.9%`)
- **Gated DeltaNet chunkwise core:** `277.1 TFLOPs` (`0.4%` of FLOPs, yet **`62.6%` of step wall-clock (`32.2 s / 51.5 s`)** if left as a naive `0.75 FLOP/byte` sequential scan!)

### 2.2 Critical bottlenecks identified across the stack

1. **Large-vocabulary logits HBM cliff (`V = 248,320`) and masked-token waste.**
   - A single 32k sequence produces `[32768, 248320]` FP32 logits = `30.31 GiB` (`121.25 GiB` at 128k). Even after chunking logits to fit HBM, `75%` of tokens in agentic SWE/`gcloud` traces are masked (`-100`) system prompts and tool outputs whose gradients are identically zero. Evaluating `lm_head` on all tokens wastes `~4,587 TFLOPs` per 1M-token step `[Modeled]`.
2. **Naive Gated DeltaNet recurrence collapses MFU to <1% on 75% of layers.**
   - Per-token recurrence moves `2 * 128 * 128 * 4 = 131 KB` per head per token to execute `98.3 KFLOPs` (`0.75 FLOPs/byte`, or `747x` below TPU v6e's ridge point). Even with standard CUDA FLA `chunk_size = 64`, TPU v6e's `256x256` MXU fills only `25%` of its systolic dimension, and naive GQA head-repeat doubles `Q@K^T` and `K@K^T` traffic across `H_k=16 -> H_v=32`.
3. **FP32 AdamW HBM bloat forces `full` remat (+33% FLOPs), while naive BF16 AdamW stalls silently.**
   - Standard FP32 AdamW + BF16 copy requires `18 B/param` (`161.2 GiB` across 8 chips, or `20.15 GiB/chip`). On `v5e-8` (`15.5 GiB/chip`), weights and optimizer state alone OOM before activations exist. On `v6e-8` (`31.25 GiB/chip`), only `~11 GiB` remains, forcing `remat_policy=full` (`+17,231 TFLOPs/step`).
   - Switching to naive BF16 weights without Kahan compensation fails because `LR = 5e-6` is 31x smaller than BF16 ULP (`1.56e-4` at `|w|=0.02`), freezing `97.07%` of weights `[Measured: JAX 0.9.1]`.
4. **Unused `452.7M` vision tower dead weight.**
   - `MiMo-V2.6-Distill-Qwen-9B` carries a 27-layer ViT (`452.7M` params) that receives zero inputs during text-only post-training. Keeping it trainable wastes `7.24 GiB` of FP32 AdamW HBM (`0.91 GiB/chip`), `5%` of FSDP AllGather/ReduceScatter traffic, and `~7.2 GB` per checkpoint.
5. **Unpacked 32k/128k SFT batches waste `51.03%` of FLOPs on padding.**
   - Across 4,000 synthetic traces matching `TRAINING_PLAN.md`'s length mix (`>=10% > 32k`), padding to 32k/128k wastes `51.03%` of all container tokens `[Measured: perf/packing_and_curriculum.py]`. Strict per-bucket packing without cross-bucket hole filling still wastes `20.16%` because `22k` traces leave unfillable `10k` gaps inside `32k` bins.
6. **Unused native 2x INT8 MXU hardware on TPU v6e and v5e.**
   - TPU v6e delivers `1,836` INT8 TOPS vs `918` BF16 TFLOPS (`v5e`: `393` vs `197`). Dense projections (`FFN + QKV/O`) make up `75.5%` of non-remat FLOPs and `~82%` of total step compute, making BF16-only training leave nearly half the chip's silicon idle. Note that TPU v4 (`275` BF16 / `275` INT8) has no INT8 multiplier.
7. **GSPO rollout bottleneck: `TP=8` BF16 decode + zero-variance task waste + synchronous sandbox stalls.**
   - Running `vLLM-TPU` at `TP=8` BF16 pays 64 ICI AllReduces per decode token across a non-wraparound `2x4` mesh (`4,898` decode tok/s on `v6e-8`), while uniform task sampling drops `42.36%` of completed 8-rollout groups for zero reward variance `[Measured: simulation]`, and synchronous CPU sandbox execution adds `25%` to `35%` idle tail wait.
8. **GSPO trainer bottleneck: `G=8` redundant prefix recomputation + frozen reference model.**
   - With turn-`k` OverlayFS snapshot forking (`70%` shared prefix across `G=8` rollouts), flat `[256, 24576]` GSPO recomputes identical masked prefix layers 8 times. Adding a frozen BF16 reference model adds `17.9 GiB` HBM and `+112,243 TFLOPs/step` (`+25.7%` compute).
9. **Topology trap on `2x4` and `4x8` non-wraparound meshes.**
   - `v6e-8`/`v5e-8` (`2x4`) and `v6e-32` (`4x8`) lack wraparound torus links. Using `TP>1` during training puts activation AllReduces on the critical path. On `v6e-32`, pure `FSDP=32` runs per-layer AllGather across all 4 hosts, whereas hybrid `DP=4 x FSDP=4 x CP=2` confines per-layer FSDP to single-host `2x4` fabrics and reduces inter-host traffic to one DP AllReduce per optimizer step.

---

## Phase 3. Compute multipliers catalog

Each multiplier below specifies its mechanism and classifies its primary effect across four axes: **Theoretical compute reduction (TCR)**, **Hardware utilization (HWU)**, **Wall-clock time reduction (WCT)**, and **Convergence efficiency (CE)**.

| # | Optimization | Primary mechanism | Impact class |
| :--- | :--- | :--- | :--- |
| M1 | **INT8 `DP=8, TP=1` vLLM-TPU rollouts + FP8 KV + hybrid prefix cache + async sandbox pool** | Fits 8.95B INT8 text weights (`8.95 GB`) onto one 32 GB `v6e` chip (`TP=1`), eliminating 64 ICI AllReduces/token, doubling HBM weight bandwidth, caching 65% shared prefixes, and hiding sandbox latency behind async oversampling. | HWU + WCT (`4.44x` useful rollouts/hr on `v6e-8`, `4.58x` on `v5e-8`) |
| M2 | **Prefix-DAG Shared-State GSPO trainer (GDN state + split-KV fork) + Ref-Free GSPO (`kl_coef=0`)** | Runs shared prompt + turn-`k` exploration prefix once (`batch=1`), forks `G=8` suffixes from the `49.12 MiB` GDN state and shared 8-layer prefix KV, and sums branch gradients once into the prefix. Eliminates frozen 9B reference pass. | TCR + WCT (`3.47x` measured XLA FLOP cut at 80% prefix; `5.41x` combined GSPO trainer speedup) |
| M3 | **Active-Token Compacted Cut Cross-Entropy (AC-CCE)** | Compacts only unmasked assistant tokens (`~25%`) into a static `256`-aligned XLA capacity buffer (`jnp.nonzero(..., fill_value=-1)`) before `lm_head`, then tiles token x vocab online log-sum-exp with `custom_vjp`. | TCR + HWU + WCT (`3.0x` LM-head FLOP cut; `>500x` peak logit HBM cut at 32k) |
| M4 | **Cross-Bucket Hole-Filling BFD Packing + Segment-Skipping Splash Attention** | Packs large traces into `{16k, 32k, 64k, 128k}` buckets, backfills gaps with short traces under dual `(total, active)` caps, and skips inter-document blocks in Splash Attention. | TCR + WCT (`1.97x` container token cut; `3.38x` full-attn quadratic FLOP cut; `3.6%` pad waste) |
| M5 | **Tokamax Chunkwise WY Gated DeltaNet (`C=128/256`) + GQA Shared Key Gram + Segment Reset** | Converts `0.75 FLOP/byte` sequential scan into TPU-aligned MXU GEMMs via recursive block-doubling triangular inversion, shares `Q@K^T` and `K@K^T` across `H_k=16 -> H_v=32`, and resets state on `segment_ids` transitions. | HWU + WCT (`3.38x` local CPU speedup; `>250x` vs naive scan on TPU v6e) |
| M6 | **Native AQT INT8 MXU training (`W8A8` FFN + linear projections, BF16 GDN/SDPA/LM-head)** | Exploits TPU v6e's `1,836` INT8 TOPS (`v5e`: `393` TOPS), cuts FSDP AllGather volume in half (`1 B/param`), and acts as implicit QAT for the local RX 6800 XT `Q4_K_M`/`Q6_K` GGUF export. | HWU + WCT (`1.55x` to `1.70x` dense GEMM speedup on v6e/v5e; `0x` on v4) |
| M7 | **BF16 + Kahan Summation AdamW (with optional 8-bit moments) + Selective Remat** | Eliminates FP32 master weights (`35.8 GiB` saved) without BF16 ULP underflow stall, unlocking `selective` remat on `v6e-8` (cutting remat FLOPs by `67%`) and making `v5e-8` 32k SFT fit in `13.59 GiB/chip`. | HWU + WCT + CE (`33%` to `56%` opt-state HBM cut; `+20%` SFT speed via remat unlock) |
| M8 | **Active-Frontier + Cooldown GSPO Curriculum (warm-started from Week-3 RFT)** | Prioritizes tasks with observed reward variance (`0 < passes < k`), demotes `0/8` and `8/8` tasks to a cooldown pool re-probed at `5%` (`G_probe=2`), and dynamically fills full 32-group batches. | CE + WCT (`1.61x` useful gradient groups per rollout reusing RFT; `1.44x` net paying fresh pre-screen) |
| M9 | **Vision tower stripping + 2D `(fsdp, context)` sharding + Intra-host FSDP on `v6e-32`** | Drops unused `452.7M` ViT during text-only training (`7.2 GiB` HBM saved), shards weights across `(fsdp, context)` at 32k/128k, and confines FSDP collectives within each `2x4` host on `v6e-32`. | TCR + HWU + WCT (`5%` HBM/comm cut + >92% pod scaling efficiency) |

---

## Phase 4. Benchmark and validation results

### 4.1 Local JAX 0.9.1 XLA verification (measured)

Executed via `python -m perf.benchmark_suite --scale local --trials 7 --out perf/local_xla_verification.json` on JAX `0.9.1` (CPU backend, 14 logical cores). Compile time was measured separately from 7 alternating `(A, B)` steady-state trials after 2 warmups. Every benchmark passed numerical parity checks and a seeded negative control. All 8 unit tests in [test_compute_multipliers.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/tests/test_compute_multipliers.py) passed (`8 passed in 89.30s`).

| Kernel benchmark `[Measured: JAX 0.9.1 XLA CPU]` | Compile A / B (s) | Steady p50 A [range] (ms) | Steady p50 B [range] (ms) | Speedup (p50) | Exact FLOP ratio (A/B) | XLA temp mem A / B (MiB) | Max abs error | Negative control |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `active_compacted_cce` (`B=2, S=1024, D=512, V=32768`, 495 active, cap 512) | 0.255 / 0.725 | 1198.2 [1193.1, 1299.3] | 757.7 [695.8, 819.7] | **1.58x** | **3.00x** (`206.2G -> 68.7G`) | 512.02 / 149.26 (**3.43x**) | `9.54e-7` | Pass (shifted targets) |
| `chunkwise_wy_gdn` (`B=2, S=256, Hk=4, Hv=8, d=64, C=64`, packed docs) | 0.822 / 2.742 | 146.5 [135.1, 163.4] | 43.4 [37.1, 46.9] | **3.38x** | 0.72x (`302M -> 419M`, GEMM-bound) | 201.05 / 25.16 (**7.99x**) | `9.31e-10` | Pass (`0.313` leak without `segment_ids`) |
| `prefix_dag_gspo` (`G=8, L_p=256, L_s=64`, 80% shared, `D=256`) | 3.606 / 6.421 | 401.6 [368.1, 434.1] | 115.8 [108.3, 137.6] | **3.47x** | **3.47x** (`17.80G -> 5.12G` XLA HLO) | 141.83 / 36.69 (**3.87x**) | `1.49e-8` | Pass (flipped advantage) |

**Explain-the-Number diagnostics:**
- In `active_compacted_cce`, XLA's `HloCostAnalysis` reports `2.16 GFLOPs` for the nested `lax.scan` (one iteration out of `4 x 8 = 32` chunks), whereas true executed FLOPs are `68.72 GFLOPs` (`3.00x` less than dense `206.16 GFLOPs`). Local CPU speedup is `1.58x` instead of `3.00x` because of CPU scan dispatch and `1.33x` backward recompute; on TPU v6e at `S=32768, V=248320`, dense logits OOM (`30.31 GiB`) while AC-CCE peaks at `0.06 GiB`.
- In `chunkwise_wy_gdn`, chunkwise WY executes `1.39x` more FLOPs than naive scan yet runs **`3.38x` faster** on CPU (and `>250x` faster on TPU v6e) because it lifts arithmetic intensity from `0.75 FLOP/byte` into dense matrix multiplications and shrinks backward state memory `7.99x`.

### 4.2 Numerical stability, packing, and GSPO curriculum verification (measured)

- **BF16 Kahan AdamW vs naive BF16 AdamW (`200` steps at `LR = 5e-6`, `dim = 2048`) `[Measured: JAX 0.9.1]`:**
  - FP32 AdamW reference: loss `2.150e-6 -> 9.873e-7`.
  - Naive BF16 AdamW: loss `2.150e-6 -> 2.121e-6` (**`2.5%` progress**, **`97.07%` of weights frozen**).
  - Kahan BF16 AdamW: loss `2.150e-6 -> 9.822e-7` (**`100.44%` of FP32 progress**, max quantized BF16 diff `1` ULP `9.77e-4`, max compensated effective weight diff `8.40e-5`, only `4.93%` unchanged weights).
- **Cross-Bucket Active-Capped BFD Packing (`4,000` traces, `86.57M` real tokens, `24.84%` active) `[Measured: simulation]`:**
  - Naive 32k/128k padding: `176.78M` container tokens (**`51.03%` padding waste**).
  - Cross-Bucket BFD (`16k/32k/64k/128k`, active cap `37.5%`): `89.80M` container tokens (**`3.60%` padding waste**, `99.65%` fill at 128k, `97.71%` at 32k, `0` AC-CCE overflows), yielding **`1.969x`** fewer container tokens, **`3.376x`** fewer quadratic full-attention FLOPs (with Splash block-skipping), and **`5.250x`** fewer `lm_head` tokens combined with AC-CCE.
- **Active-Frontier + Cooldown GSPO Sampling (`8,000` tasks, `500` steps, `G=8`) `[Measured: simulation]`:**
  - Uniform baseline: `42.36%` zero-variance drop rate (`0.5764` useful groups per 8 rollouts).
  - Active-Frontier + Cooldown (`5%` `G=2` re-probe, `198` tasks promoted): `6.27%` zero-variance drop rate, **`1.609x`** useful gradient signal per rollout reusing Week-3 RFT telemetry, or **`1.442x` net** paying for a fresh `16,000`-rollout pre-screen.

### 4.3 End-to-end TPU roofline comparison (modeled)

All step times and token rates below are `[Modeled: perf/tpu_roofline.py]` and must be confirmed on TRC hardware using the Day-1 verification script in Section 4.4.

| Scenario `[Modeled: TPU roofline]` | TPU slice | Fits HBM? | Peak HBM / chip (GiB) | Step time (s) | Useful tok/s | Effective 6N MFU (BF16 eq.) | Primary limiter |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SFT Naive literal plan (FP32, dense logits, naive GDN, vision kept) | `v6e-8` | **No (OOM)** | 128.38 / 31.25 | 51.47 | 11,191 | 8.2% | OOM (`30.3 GiB` logits + GDN) |
| SFT Feasible Baseline (FP32, chunked logits, C=64 GDN, unpacked, CP=2, full remat) | `v6e-8` | Yes | 27.35 / 31.25 | 19.47 | **29,586** | 21.6% | BF16 MXU + remat + padding |
| SFT Optimized BF16 (AC-CCE, C=128, Kahan, selective remat, BFD pack, CP=2) | `v6e-8` | Yes | 25.57 / 31.25 | 12.77 | **80,876 (2.73x)** | 59.2% | BF16 MXU dense GEMMs |
| SFT Full Stack INT8 32k (AQT W8A8, C=256, Kahan 8b, selective remat, CP=2) | `v6e-8` | Yes | 20.61 / 31.25 | 8.27 | **124,832 (4.22x)** | 91.3% | INT8 MXU dense GEMMs |
| SFT Full Stack INT8 16k bucket (FSDP=8, CP=1, selective remat) | `v6e-8` | Yes | 20.61 / 31.25 | 7.99 | **129,266 (4.37x)** | 94.6% | INT8 MXU dense GEMMs |
| SFT 128k Ramp Optimized (CP=8 over FSDP=8, Kahan 8b, AC-CCE, AQT INT8 fwd) | `v6e-8` | Yes | 16.53 / 31.25 | 17.63 | **58,577** | 42.9% | INT8 fwd / BF16 bwd + SDPA |
| SFT Naive `v5e-8` (FP32 AdamW, dense logits, 32k) | `v5e-8` | **No (OOM)** | 63.48 / 15.50 | 94.00 | 6,128 | 20.9% | OOM (`63.5 GiB > 15.5 GiB`) |
| SFT Full Stack `v5e-8` 32k (Kahan 8b, AC-CCE, C=128, AQT INT8, CP=4, full remat) | `v5e-8` | Yes | 13.59 / 15.50 | 48.16 | **21,447** | 73.1% | INT8 MXU dense GEMMs |
| SFT Optimized `v4-8` 32k (Kahan 8b, AC-CCE, C=128, BF16 only, CP=2, full remat) | `v4-8` | Yes | 25.27 / 30.50 | 106.00 | **9,744** | 47.6% | BF16 MXU (no INT8 gain) |
| GSPO Trainer Feasible Baseline (flat 256 seqs, ref model, BF16, FP32 AdamW) | `v6e-8` | Yes | 27.97 / 31.25 | 154.21 | **36,522** | 26.7% | Redundant prefix + ref pass |
| GSPO Trainer Optimized (Prefix-DAG 70%, ref-free, AC-CCE, Kahan, INT8 fwd) | `v6e-8` | Yes | 20.94 / 31.25 | 28.50 | **217,470 (5.95x)** | 159.1%* | INT8 fwd + shared-prefix cut |
| GSPO Rollouts Baseline (`DP=1, TP=8, W16, KV16`, 0% prefix hit, 45% zero-var) | `v6e-8` | Yes | 7.21 / 31.25 | 450.9 / 256 seqs | **1,124 useful/hr** | n/a | HBM BW + 64 AllReduces/tok |
| GSPO Rollouts Optimized (`DP=8, TP=1, W8, KV8`, 65% prefix hit, 12% zero-var) | `v6e-8` | Yes | 16.97 / 31.25 | 162.6 / 256 seqs | **4,988 useful/hr (4.44x)** | n/a | HBM BW (0 TP collectives) |
| SFT Scale-Up `v6e-32` Hybrid (`DP=4 x FSDP=4 x CP=2`, 2M tok/step) | `v6e-32` | Yes | 20.61 / 31.25 | 4.14 | **498,927** | 91.2% | Intra-host FSDP + MXU |

*\*Effective 6N MFU exceeds 100% of BF16 peak in Prefix-DAG GSPO because deduplicating 70% shared prefix eliminates 61% of actual executed FLOPs relative to the flat `6 * N * T_raw` denominator.*

### 4.4 Day-1 TRC TPU + XProf validation protocol

Because no Cloud TPU is attached to this local Windows machine, run the built-in TPU benchmark and separate XProf capture on Day 1 of TRC before starting full SFT:

```bash
python -m perf.benchmark_suite --scale tpu --trials 7 \
  --out gs://<bucket>/perf/tpu_verification.json \
  --xprof-dir gs://<bucket>/xprof/day1_trace
```

Verify four gates in XProf (`TensorBoard -> Profile -> Overview / Trace Viewer / HLO Op Profile`):
1. `xla_tpu_overlap_compute_collective_tc` hides >80% of FSDP AllGather and ReduceScatter behind MXU cycles.
2. Tokamax GDN Pallas kernel reaches >40% MXU utilization at `C=256` (fall back to `C=128` if Mosaic throws VMEM `RESOURCE_EXHAUSTED` above `128 MiB`).
3. 300-step canary SFT confirms AQT `W8A8` validation loss matches BF16 within `<= 0.005` nats and held-out pass@1 does not regress.
4. `vLLM-TPU` `DP=8, TP=1` INT8 rollout log-probs match actor BF16 log-probs closely enough that GSPO clip fraction stays `< 15%`.

---

## Phase 5. Ranked optimization catalog

Optimizations are ranked by **expected end-to-end 30-day TRC gain relative to implementation effort**.

| Rank | Optimization | Target phase | Expected gain (vs feasible baseline) | Memory delta | Effort | Evidence status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `DP=8, TP=1` INT8/FP8-KV `vLLM-TPU` rollouts + hybrid prefix cache + async sandbox pool | RFT + GSPO | **3.0x to 4.4x** rollout throughput | Fits `16.97 GiB/chip` (`v6e-8`) | Low-Med | `[Modeled: TPU roofline]` |
| 2 | Cross-Bucket Active-Capped BFD Packing + Segment-Skipping Splash Attention | SFT | **1.97x** token throughput (`3.38x` SDPA FLOPs) | Neutral | Low | `[Measured: simulation]` + `[Modeled]` |
| 3 | Active-Token Compacted Cut Cross-Entropy (AC-CCE) | SFT + GSPO | **1.10x to 1.15x** step speed (`3.0x` LM-head FLOPs) | **-30.25 GiB/seq** (`>500x` logits HBM) | Low-Med | `[Measured: 1.58x local, 3.0x FLOPs, 3.43x mem]` |
| 4 | Tokamax Chunkwise WY Gated DeltaNet (`C=128/256`) + GQA Gram Sharing + Segment Reset | SFT + GSPO | **1.08x to 1.15x** vs `C=64` (`>250x` vs naive scan) | **-7.99x** temp mem vs naive scan | Low (MaxText flag) | `[Measured: 3.38x local, 7.99x mem]` |
| 5 | BF16 + Kahan Summation AdamW (8-bit moments on `v5e`/128k) + Selective Remat | SFT + GSPO | **1.20x to 1.28x** (unlocks selective remat) | **-6.3 to -10.4 GiB/chip** | Low | `[Measured: 100.4% FP32 parity vs 2.5% naive]` |
| 6 | Native AQT INT8 MXU Training (`W8A8` FFN + dense projections) | SFT + GSPO | **1.45x to 1.65x** on `v6e`/`v5e` (`1.0x` on `v4`) | **-50%** FSDP AllGather buffer | Low-Med | `[Modeled: TPU roofline]` (needs 300-step canary) |
| 7 | Active-Frontier + Cooldown GSPO Curriculum (RFT warm start) + Ref-Free GSPO | GSPO | **1.61x** rollout efficiency + **1.25x** trainer speed | **-17.9 GiB** (no ref model) | Low | `[Measured: 1.609x simulation]` + `[Modeled]` |
| 8 | Vision Tower Stripping + 2D `(fsdp, context)` Sharding + Hybrid `DP x FSDP` on `v6e-32` | SFT + GSPO | **1.05x** on 8 chips; **1.15x** scaling on 32 chips | **-7.24 GiB** across slice | Low | `[Verified: exact param count]` + `[Modeled]` |
| 9 | Prefix-DAG Shared-State GSPO Trainer (GDN state + split-KV fork) | GSPO | **2.5x to 3.5x** policy trainer speed (at 70% to 80% prefix) | **-3.87x** activation temp mem | Med-High | `[Measured: 3.47x local, 3.47x XLA FLOPs]` |
| 10 | Experimental: RMS-matched Muon on 2D hidden matrices (6.92B params) | SFT | **1.2x to 1.5x** fewer FLOPs to target loss (unverified on MiMo) | **-27.7 GiB** (no `v` buffer) | Medium | `[Theoretical]` (gate behind canary) |

### Detailed 10-field specifications

#### 1. `DP=8, TP=1` INT8 `vLLM-TPU` rollouts + FP8 KV + hybrid prefix cache + async sandboxes
- **Description:** Serve text-only INT8 `Qwen3.5-9B` as 8 independent single-chip replicas on `v6e-8` (`DP=4, TP=2` on `v5e-8`) with FP8 KV cache, hybrid prefix caching, and `1.25x` async CPU sandbox oversampling.
- **Identified bottleneck:** `TP=8` BF16 rollout decoding executes 64 ICI AllReduces per token across a non-wraparound `2x4` mesh, reads `17.9 GB` of BF16 weights per token, recomputes repeated multi-turn prefixes, and idles TPUs during synchronous sandbox tests.
- **Proposed solution:** Quantize rollout weights to INT8 (`8.95 GB`, fits on one 32 GB `v6e` chip with `~18 GB` left for 16 concurrent 32k rollouts), run `DP=8, TP=1`, enable hybrid KV+GDN prefix caching paired with turn-`k` OverlayFS forking, and overlap sandbox execution on the 360 host vCPUs.
- **Technical explanation:** Autoregressive decode is strictly HBM-bandwidth bound. Halving weight bytes doubles effective tokens/s per stream, while `TP=1` eliminates 100% of ICI collective latency. On `Qwen3.5-9B`, 8 full-attention layers at FP8 KV need only `16 KiB/token` (`512 MiB` at 32k) plus `49.1 MiB` GDN state, allowing 16 concurrent streams per chip.
- **Expected throughput improvement:** `4.44x` useful rollouts/hour on `v6e-8` (`1,124 -> 4,988/hr`), `4.58x` on `v5e-8` (`422 -> 1,931/hr`) `[Modeled]`.
- **Expected memory reduction:** Net higher per-chip HBM utilization (`16.97 GiB/chip` vs `7.21 GiB/chip`) to trade idle HBM for 8x replica parallelism and zero ICI comms.
- **Implementation complexity:** Low-Medium (vLLM-TPU launch flags + async request queue in Tunix).
- **Compatibility risks:** Verify `tpu-inference` supports hybrid GDN recurrent state snapshotting with `--enable-prefix-caching`; if not, disable prefix caching on GDN layers and rely on `DP=8, TP=1` INT8 (`~2.4x` gain still holds).
- **Numerical stability risks:** INT8 rollout vs BF16 actor policy drift. Mitigate by using rollout-logged log-probs for `pi_old` and monitoring GSPO clip fraction (`<15%`).
- **Actual benchmark results:** Modeled in [tpu_roofline.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/tpu_roofline.py); live measurement requires TRC TPU (`vLLM-TPU`).

#### 2. Cross-Bucket Hole-Filling BFD Packing + Segment-Skipping Splash Attention
- **Description:** Pack trajectories into `{16k, 32k, 64k, 128k}` buckets using cross-bucket hole-filling BFD under dual `(total_tokens, active_tokens)` caps, emitting `segment_ids` to block-skipping Splash Attention and Tokamax GDN.
- **Identified bottleneck:** Naive padding to 32k/128k wastes `51.03%` of FLOPs; strict per-bucket packing still wastes `20.16%`; unmasked causal attention across packed containers wastes quadratic FLOPs.
- **Proposed solution:** Sort traces descending, pack into tightest open bin across buckets satisfying both total length and `active_cap = 0.375 * S`, open a new tight bucket only when no hole fits, and compile 4 static XLA shapes.
- **Technical explanation:** Filling `10k` gaps left by `22k` traces in `32k` bins eliminates container waste (`3.60%` total padding). Segment-skipping Splash Attention skips off-diagonal inter-document `128x128` blocks in hardware so short filler traces pay only their own $O(L_i^2)$ attention cost.
- **Expected throughput improvement:** `1.97x` useful tokens/s (`3.38x` lower full-attention SDPA FLOPs) `[Measured: simulation]`.
- **Expected memory reduction:** Neutral per container; eliminates wasted activation HBM on pad tokens.
- **Implementation complexity:** Low (offline Parquet packing stage already implemented in [packing_and_curriculum.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/packing_and_curriculum.py)).
- **Compatibility risks:** Requires `segment_ids` support in both Splash Attention and Tokamax GDN.
- **Numerical stability risks:** None (exact document isolation verified to `0.0` cross-doc diff).
- **Actual benchmark results:** Measured on 4,000 traces: `51.03% -> 3.60%` padding waste, `1.969x` container token cut, `3.376x` quadratic attention cut, `0` AC-CCE overflows.

#### 3. Active-Token Compacted Cut Cross-Entropy (AC-CCE)
- **Description:** Compact only unmasked assistant tokens (`loss_mask > 0`) into a static `256`-aligned buffer before `lm_head`, then compute loss and gradients via token x vocab chunked online log-sum-exp (`custom_vjp`).
- **Identified bottleneck:** Dense `[1, 32768, 248320]` FP32 logits take `30.31 GiB` (instant OOM) and waste `75%` of `lm_head` FLOPs (`4.6 PFLOPs/step`) on masked tokens with zero gradient.
- **Proposed solution:** Use static-shape `jnp.nonzero(is_active, size=T_cap, fill_value=-1)` (zero token-0 aliasing) paired with tiled `[B_t=1024, B_v=16384]` CCE.
- **Technical explanation:** Masked tokens contribute zero to the loss and zero to `dL/dh_t` and `dL/dW`. Skipping them before the `[T, 4096] @ [4096, 248320]` matmul cuts `lm_head` FLOPs by `3.0x` while tiling eliminates `[T, V]` HBM materialization (`30.31 GiB -> 0.06 GiB`).
- **Expected throughput improvement:** `1.10x to 1.15x` full-step SFT speedup (`3.0x` LM-head FLOP reduction) `[Measured: local kernel + Modeled step]`.
- **Expected memory reduction:** `30.25 GiB/sequence` at 32k (`>500x` peak logit HBM cut).
- **Implementation complexity:** Low-Medium (implemented in [active_cce.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/active_cce.py); upgrade inner tile to Pallas TPU on Day 1 for peak VMEM speed).
- **Compatibility risks:** None; pure JAX `custom_vjp` lowers cleanly across FSDP and CP.
- **Numerical stability risks:** None (`max_abs_error = 9.54e-7` vs dense FP32 cross-entropy).
- **Actual benchmark results:** Measured on JAX 0.9.1 CPU (`trials=7`): `1198.2 ms -> 757.7 ms` (`1.58x`), `3.00x` exact FLOP cut, `3.43x` XLA temp memory cut (`512.0 -> 149.3 MiB`), `9.54e-7` max error.

#### 4. Tokamax Chunkwise WY Gated DeltaNet (`C=128/256`) + GQA Shared Key Gram + Segment Reset
- **Description:** Replace token-by-token GDN scan with MaxText's Tokamax Mosaic TPU chunkwise WY kernel at TPU-aligned chunk size (`C=128` on `v5e`/`v4`, `C=256` or `128` on `v6e`), GQA-shared `Q@K^T` and `K@K^T` Gram matrices, recursive block-doubling triangular inversion, and `segment_ids` state resets.
- **Identified bottleneck:** 24 of 32 layers are Gated DeltaNet. Sequential recurrence runs at `0.75 FLOP/byte` (`0.13%` MFU on `v6e`), `C=64` underfills `v6e`'s `256x256` MXU by `75%`, and missing `segment_ids` resets corrupt packed traces.
- **Proposed solution:** Enable `use_tokamax_gdn=true`, `gdn_two_pass_bf16=true`, `gdn_chunk_size=256` (`128` on `v5e`/`v4`), and pass document `segment_ids` into both `conv1d` and GDN state carries.
- **Technical explanation:** Block-doubling inversion converts serial triangular solves into $\log_2 C$ batched MXU GEMMs without overflow. Computing `Q@K^T` and `K@K^T` over `H_k=16` instead of `H_v=32` halves Gram FLOPs and HBM traffic.
- **Expected throughput improvement:** `>250x` on GDN core vs naive scan; `1.08x to 1.15x` full-step speedup vs `C=64` with head-repeat `[Modeled]`.
- **Expected memory reduction:** `7.99x` lower backward activation memory vs naive scan `[Measured: XLA HLO]`.
- **Implementation complexity:** Low in MaxText (`use_tokamax_gdn=true`); pure JAX reference implemented in [chunked_gdn.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/chunked_gdn.py).
- **Compatibility risks:** `C=256` may hit `128 MiB` VMEM limits in some Mosaic builds; verify `C=256` vs `C=128` on Day 1.
- **Numerical stability risks:** Keep state `S` and WY inverse in FP32 accumulation (exact parity `9.31e-10` verified).
- **Actual benchmark results:** Measured on JAX 0.9.1 CPU (`trials=7`, packed segments): `146.5 ms -> 43.4 ms` (`3.38x`), `7.99x` XLA temp memory cut (`201.1 -> 25.2 MiB`), `9.31e-10` max error, `0.313` leak caught by negative control.

#### 5. BF16 + Kahan Summation AdamW (with 8-bit moments option) + Selective Remat
- **Description:** Store weights in BF16 paired with a BF16 Kahan error-compensation buffer (`comp`) instead of FP32 master weights, plus BF16 `m` and FP32 (or 8-bit blockwise) `v`, reinvesting reclaimed HBM to relax `remat_policy` from `full` to `selective`.
- **Identified bottleneck:** FP32 AdamW consumes `18 B/param` (`20.15 GiB/chip` across 8 chips), OOMing `v5e-8` and forcing `+33%` full-remat FLOPs on `v6e-8`. Naive BF16 weights stall at `LR=5e-6`.
- **Proposed solution:** Implement Kahan compensated updates (`y = delta - comp; w_new = bf16(w + y); comp_new = bf16((w_new - w) - y)`), reducing optimizer + weight HBM to `12 B/param` (`v6e-8` default) or `8 B/param` (`v5e-8` / 128k).
- **Technical explanation:** Storing the BF16 rounding residual in `comp` yields ~14 to 16 bits of effective mantissa accumulation, preserving `5e-6` updates cleanly while reclaiming `6.3` to `10.4 GiB/chip` to drop FFN/attention remat overhead from `17.2 PFLOPs` to `5.6 PFLOPs/step`.
- **Expected throughput improvement:** `1.20x to 1.28x` SFT step speedup on `v6e-8` (via selective remat unlock); makes `v5e-8` 32k SFT feasible without OOM `[Modeled]`.
- **Expected memory reduction:** `33%` (`12 B/param`) to `56%` (`8 B/param`) parameter/optimizer HBM cut (`6.3` to `10.4 GiB/chip`).
- **Implementation complexity:** Low (implemented in [kahan_adamw.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/kahan_adamw.py), drops into Optax/MaxText).
- **Compatibility risks:** None; standard JAX elementwise ops.
- **Numerical stability risks:** Negligible for Kahan BF16 + FP32 `v`; validate 8-bit blockwise `v` on the 300-step canary before full run.
- **Actual benchmark results:** Measured on JAX 0.9.1 (`200` steps, `LR=5e-6`): naive BF16 achieved `2.5%` progress (`97.07%` frozen weights); Kahan BF16 achieved `100.44%` of FP32 AdamW progress with `8.40e-5` max effective-weight difference.

#### 6. Native AQT INT8 MXU Training (`W8A8` FFN + dense projections)
- **Description:** Apply Google's AQT (`Accurate Quantized Training`) INT8 quantization to the 32 SwiGLU FFNs and linear projections while keeping GDN recurrence, full-attention softmax, RMSNorm, embeddings, and `lm_head` in BF16/FP32.
- **Identified bottleneck:** TPU v6e (`1,836` INT8 TOPS vs `918` BF16 TFLOPS) and v5e (`393` vs `197`) leave 50% of MXU throughput unused in BF16 mode.
- **Proposed solution:** Enable `aqt_int8_fwd_bf16_bwd` first (safe mode: 2x less FSDP AllGather bandwidth + `1.25x` compute speedup), then promote to `aqt_int8_fwdbwd` (`1.55x to 1.65x` step speedup) after passing the 300-step canary parity gate. Skip on TPU `v4-8`.
- **Technical explanation:** Dense linear layers form `~82%` of total SFT compute. INT8 GEMMs execute at 2x peak MAC throughput on v6e/v5e MXUs and halve FSDP AllGather weight bytes (`1 B/param`). As a bonus, INT8 forward training improves robustness for final `Q4_K_M`/`Q6_K` GGUF export to the local RX 6800 XT.
- **Expected throughput improvement:** `1.45x to 1.65x` on `v6e-8`/`v5e-8` (`1.0x` on `v4-8`) `[Modeled]`.
- **Expected memory reduction:** `-50%` FSDP AllGather prefetch buffer (`0.81 -> 0.40 GiB/chip`).
- **Implementation complexity:** Low-Medium (native MaxText `quantization: int8` flag with module exclusion list).
- **Compatibility risks:** Must exclude GDN recurrence state and `lm_head`; confirm AQT compatibility with MaxText `qwen3_5.py` on Day 1.
- **Numerical stability risks:** Medium for backward INT8 (`aqt_int8_fwdbwd`); strictly gate on 300-step canary loss parity (`<= 0.005` nats) and keep GSPO policy updates on safer `aqt_int8_fwd` if clip rate spikes.
- **Actual benchmark results:** Modeled in [tpu_roofline.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/tpu_roofline.py); requires live TPU v6e/v5e verification.

#### 7. Active-Frontier + Cooldown GSPO Curriculum + Reference-Free GSPO (`kl_coef = 0.0`)
- **Description:** Warm-start a dynamic task frontier queue from Week-3 RFT pass/fail outcomes, demote zero-variance tasks (`0/8` or `8/8`) to a cooldown pool re-probed at `5%` (`G_probe=2`), and run GSPO reference-free with DAPO asymmetric clipping (`0.20 / 0.28`).
- **Identified bottleneck:** Uniform task sampling wastes `42.36%` of GSPO rollouts on all-pass or all-fail groups, while a frozen 9B reference model wastes `17.9 GiB` HBM and `+25%` trainer FLOPs.
- **Proposed solution:** Maintain an explicit frontier vs cooldown split so `95%` of rollouts hit active-variance tasks while `5%` cheap `G=2` probes promote newly learnable tasks as policy improves. Set `kl_coef = 0.0` in Tunix so no reference model is allocated.
- **Technical explanation:** Eliminating zero-variance groups increases gradient signal per rollout by `1.61x` and prevents effective batch-size collapse. Asymmetric clipping (`clip_high = 0.28`) prevents entropy collapse without needing an expensive reference forward pass.
- **Expected throughput improvement:** `1.61x` useful gradient groups per rollout (`1.44x` net paying fresh pre-screen) + `1.25x` trainer step speedup `[Measured: simulation + Modeled]`.
- **Expected memory reduction:** `-17.9 GiB` across slice (`-2.08 GiB/chip` sharded on 8 chips).
- **Implementation complexity:** Low (implemented in [packing_and_curriculum.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/packing_and_curriculum.py); `kl_coef=0.0` config flag).
- **Compatibility risks:** None.
- **Numerical stability risks:** Low-Medium (monitor validation token entropy every 50 steps; revert to low-weight KL only if entropy drops below threshold).
- **Actual benchmark results:** Measured on 8,000-task, 500-step simulation: zero-variance drop rate `42.36% -> 6.27%`, `198` cooldown tasks promoted, `1.609x` multiplier reusing RFT (`1.442x` net paying fresh pre-screen).

#### 8. Vision Tower Stripping + 2D `(fsdp, context)` Sharding + Hybrid `DP x FSDP` on `v6e-32`
- **Description:** Extract text-only weights before training (removing the `452.7M` ViT), shard FSDP parameters across both `(fsdp, context)` axes at 32k/128k, and use intra-host FSDP (`DP=4 x FSDP=4 x CP=2`) when scaling to `v6e-32`.
- **Identified bottleneck:** Training a multimodal checkpoint on text-only tasks wastes `7.24 GiB` HBM and `5%` FSDP bandwidth on dead vision weights; naive `FSDP=32` on a `4x8` non-wraparound mesh pushes per-layer weight collectives across all 4 hosts.
- **Proposed solution:** Load only `text_config` weights during SFT/GSPO; set `fsdp_over_cp=true`; partition `v6e-32` into 4 data-parallel hosts running local `2x4` FSDP+CP.
- **Technical explanation:** Confining per-layer FSDP AllGather/ReduceScatter inside each `2x4` single-host fabric cuts hop count and leaves only one gradient AllReduce per optimizer step across hosts, sustaining >92% pod scaling efficiency.
- **Expected throughput improvement:** `1.05x` on 8 chips; `1.10x to 1.18x` better scaling efficiency on `v6e-32` `[Modeled]`.
- **Expected memory reduction:** `-7.24 GiB` HBM across slice (`~7.2 GB` smaller checkpoints in GCS).
- **Implementation complexity:** Low (checkpoint key filter + MaxText mesh config).
- **Compatibility risks:** None for text-only coding deployment; re-attach frozen vision weights at export only if multimodal serving is required.
- **Numerical stability risks:** None (mathematically identical for text inputs).
- **Actual benchmark results:** Exact parameter count verified in [tpu_roofline.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/tpu_roofline.py) (`452,657,664` vision params = `4.81%` of checkpoint).

#### 9. Prefix-DAG Shared-State GSPO Trainer (GDN State + Split-KV Fork)
- **Description:** Execute the shared system prompt, repo context, and turn-`k` OverlayFS fork prefix once per task (`batch=1`), checkpointing the 24-layer `49.12 MiB` GDN recurrent state and 8-layer prefix KV cache, then evaluate all `G=8` suffixes in parallel with exact gradient aggregation back into the prefix.
- **Identified bottleneck:** Flat `[G, L_p + L_s]` GSPO recomputes identical masked prefixes `G=8` times across all 32 layers in both forward and backward passes.
- **Proposed solution:** Structure the Tunix/MaxText GSPO forward pass as a 2-stage DAG (prefix pass `batch=1` -> suffix pass `batch=G` initialized from `(S_p, K_p, V_p)`), letting `jax.value_and_grad` sum the `G` branch adjoints automatically at the fork boundary.
- **Technical explanation:** For prefix fraction $p$ and group size $G$, executed tokens drop by $\frac{G}{p + G(1 - p)}$ (`2.58x` at $p=0.70, G=8$; `3.33x` at $p=0.80, G=8$) with zero mathematical approximation because `Qwen3.5` GDN state summarizes the entire prefix in a fixed `49.12 MiB` tensor and only 8 layers require split-KV prefix attention.
- **Expected throughput improvement:** `2.58x to 3.47x` GSPO policy trainer speedup (`5.41x` combined with ref-free + AC-CCE + selective remat + INT8 fwd) `[Measured: local kernel + Modeled]`.
- **Expected memory reduction:** `3.87x` activation temp memory reduction `[Measured: XLA HLO]`.
- **Implementation complexity:** Medium-High (requires custom split-KV Splash Attention wrapper + prefix-state wiring in Tunix/MaxText; standalone JAX prototype implemented in [prefix_dag_gspo.py](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/perf/prefix_dag_gspo.py)).
- **Compatibility risks:** Moderate; requires aligning turn-`k` fork points across tasks in a batch or padding shared prefix to a static bucket length (`L_p`).
- **Numerical stability risks:** None (`max_abs_error = 1.49e-8` across loss and all 14 parameter gradients).
- **Actual benchmark results:** Measured on JAX 0.9.1 CPU (`trials=7`, `G=8, L_p=256, L_s=64`): `401.6 ms -> 115.8 ms` (`3.47x`), `3.47x` exact XLA HLO FLOP reduction (`17.80G -> 5.12G`), `3.87x` XLA temp memory cut (`141.8 -> 36.7 MiB`), `1.49e-8` max error.

#### 10. Experimental convergence multiplier: RMS-matched Muon on 2D hidden matrices
- **Description:** Apply Newton-Schulz orthogonalized momentum (Muon) with AdamW-matched RMS update scaling (`0.2 * sqrt(max(m, n))`) to the `6.92B` 2D hidden matrices while keeping Kahan AdamW on embeddings, `lm_head`, norms, and GDN scalars.
- **Identified bottleneck:** First-order diagonal preconditioning (AdamW) needs more tokens per unit loss reduction on dense FFN/projection matrices and stores a `v` buffer.
- **Proposed solution:** Gate strictly behind a 300-step SFT canary probe comparing held-out SWE/Systems-ML/`gcloud` pass@1 against Kahan BF16 AdamW. Adopt only if canary pass@1 matches or beats AdamW in fewer steps.
- **Technical explanation:** Orthogonalized updates equalize singular-value progress across ill-conditioned hidden layers and eliminate the `v` second-moment buffer on `6.92B` parameters (`27.7 GiB` saved).
- **Expected throughput improvement:** `1.2x to 1.5x` convergence compute reduction if validated `[Theoretical]`.
- **Expected memory reduction:** `-27.7 GiB` across slice vs FP32 AdamW `v` buffer.
- **Implementation complexity:** Medium (5-iteration BF16 Newton-Schulz step per 2D tensor; ~1% step-time overhead).
- **Compatibility risks:** Low in JAX/Optax.
- **Numerical stability risks:** High for short 1-to-2 epoch post-training of an already-distilled checkpoint (risk of format drift or forgetting MiMo tool tags). Do not use in GSPO RL without separate validation.
- **Actual benchmark results:** Not implemented; deliberately deferred to the Week-3 300-step TRC canary probe.

---

## Multiplicative optimization stack summary

Independent multipliers compound cleanly because they attack distinct stages of the execution graph.

### SFT on `v6e-8` (`32k` context, 1M tokens/step) `[Modeled: TPU roofline]`
1. Feasible BF16 MaxText baseline (unpacked 32k, FP32 AdamW, full remat, `C=64` GDN, chunked dense logits): **`29,586` useful tok/s** (`1.00x`).
2. + Cross-Bucket BFD Packing + Segment-Skipping Splash Attention (`1.97x` real token density + SDPA cut): **`~56,500` useful tok/s** (`1.91x`).
3. + AC-CCE + Tokamax `C=128` + Kahan BF16 + Selective Remat (`1.43x` on top): **`80,876` useful tok/s** (`2.73x`, pure BF16).
4. + Native AQT `W8A8` INT8 + Tokamax `C=256` + Kahan 8-bit (`1.54x` on top): **`124,832` useful tok/s** (`4.22x` at 32k; **`129,266` useful tok/s = `4.37x`** on 16k bucket).

### Stage B GSPO End-to-End on `v6e-8` (`32` tasks x `G=8` = `256` rollouts/step) `[Modeled: TPU roofline]`
1. Feasible baseline (`450.9 s` `TP=8` BF16 rollouts + `154.2 s` flat trainer = `605.1 s`, `45%` zero-var drop -> `141` useful rollouts/step): **`0.233` useful rollouts/s** (`1.00x`).
2. + `DP=8, TP=1` INT8/FP8-KV rollouts + `65%` hybrid prefix caching + async CPU sandboxes (`2.77x` rollout wall-clock speedup -> `162.6 s`) + Active-Frontier curriculum (`1.60x` useful rollout yield -> `225` useful rollouts/step): **`4.44x` rollout multiplier**.
3. + Prefix-DAG GSPO (`70%` shared prefix) + Ref-Free + AC-CCE + Kahan + AQT INT8 Fwd (`154.2 s -> 28.5 s` = `5.41x` trainer speedup).
4. **Combined GSPO end-to-end:** `191.1 s` per `225` useful rollouts = **`1.177` useful rollouts/s** (**`5.05x`** useful RL compute per TPU-hour on `v6e-8`).

---

## Recommended high-performance training configuration

The drop-in configuration covering `v6e-8`, `v5e-8`, `v4-8`, and `v6e-32` lives at [high_perf_training_config.yaml](file:///c:/Users/glenv/OneDrive/Documents/personal-programming-projects/llm-project/configs/high_perf_training_config.yaml). Key decisions:
- **Always on (zero convergence risk):** vision tower stripping, cross-bucket active-capped BFD packing (`16k/32k/64k/128k`), `use_tokamax_gdn=true` with `segment_ids` reset, segment-skipping Splash Attention, AC-CCE (`B_t=1024, B_v=16384`), BF16+Kahan AdamW, `JAX_COMPILATION_CACHE_DIR`, and TPU async collective fusion flags.
- **Canary-gated (300-step Week-3 probe):** `aqt_int8_fwdbwd` (`W8A8` FFN + dense projections) and 8-bit blockwise moments on `v6e-8` (mandatory on `v5e-8` for HBM fit).
- **Stage B GSPO:** `DP=8, TP=1` INT8/FP8-KV `vLLM-TPU` rollouts on `v6e-8` (`DP=4, TP=2` on `v5e-8`), Active-Frontier + Cooldown curriculum warm-started from Week-3 RFT, `kl_coef=0.0` with `clip_low=0.20 / clip_high=0.28`, and Prefix-DAG trainer.

---

## Roadmap for further performance improvements

1. **TRC Days 1 to 2 (Hardware calibration & zero-risk foundation).** Run `perf/benchmark_suite.py --scale tpu --xprof-dir ...` on the assigned slice, verify `C=256` vs `C=128` Tokamax VMEM fit, lock exact `jax`/`maxtext`/`tunix`/`tpu-inference` wheel versions, strip the `452.7M` vision tower, and run the 1-day logit-parity check.
2. **TRC Days 3 to 5 (Canary gate & SFT v1).** Run the 300-step canary comparing BF16 vs `aqt_int8_fwd` vs `aqt_int8_fwdbwd` (and optionally Muon on 2D matrices). Train full SFT v1 in ~4 to 6 hours on `v6e-8` using the 4-bucket BFD curriculum (`16k -> 32k -> 64k/128k`).
3. **TRC Days 6 to 10 (High-throughput RFT & Active-Frontier warm-start).** Launch `DP=8, TP=1` INT8 `vLLM-TPU` to generate 15k to 30k free RFT trajectories while recording per-task pass/fail telemetry to initialize the Stage B GSPO Active-Frontier queue at zero extra rollout cost.
4. **TRC Days 11 to 20 (GSPO + Prefix-DAG + Scale-up dossier).** Bring up `tmpfs` OverlayFS + `bwrap` sandboxes with turn-`k` forking (`4` siblings per fork) paired with hybrid prefix caching and Prefix-DAG GSPO. Capture XProf MFU, tokens/s, and `<10%` sandbox idle wait for the Day-20 TRC scale-up dossier.
5. **Stage 2 (`v6e-32` Pod Scale-Up, 32 chips).** Partition into disaggregated asynchronous GSPO (**24 chips `DP=24, TP=1` rollout pool + 8 chips `FSDP=8` Prefix-DAG trainer** with 1-step stale ICI DMA weight sync). This matches the 3:1 to 5:1 rollout-to-trainer ratio and eliminates trainer-rollout barriers completely, pushing GSPO throughput past `18,000` useful rollouts/hour `[Modeled]`.
6. **Follow-on kernel R&D (if pursuing >65% raw BF16 MFU).** Replace the pure-JAX `active_cce.py` inner tile loop with a fused Pallas TPU Mosaic VMEM kernel (eliminating intermediate HBM reads of `h_active` across vocab chunks) and add split-KV Prefix-DAG support directly inside MaxText's Pallas Splash Attention kernel.
