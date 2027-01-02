"""Deterministic TPU/CPU-executable Systems ML RL task generator ($0, zero CUDA dependency).

Generates verifiable JAX/XLA and ML-systems tasks with buggy starter code and strict
unit tests (`seed_files` + `test_command`) that run natively on Cloud TPU host CPUs or TPUs.
"""

from __future__ import annotations

import random
from typing import Any


def _task_rmsnorm_stability(rng: random.Random, idx: int) -> dict[str, Any]:
    dim = rng.choice([64, 128, 256, 512])
    eps = rng.choice([1e-6, 1e-5])
    buggy = (
        "import numpy as np\n\n"
        f"def rmsnorm_qwen35(x: np.ndarray, weight: np.ndarray, eps: float = {eps}) -> np.ndarray:\n"
        "    # BUG: computes mean(x**2) in input dtype without fp32 upcast and drops (1 + weight)\n"
        "    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)\n"
        "    return (x / rms) * weight\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import rmsnorm_qwen35\n\n"
        "def test_rmsnorm_parity():\n"
        f"    rng = np.random.default_rng({idx + 1})\n"
        f"    x = (rng.standard_normal((4, 16, {dim})) * 50.0).astype(np.float16)\n"
        f"    w = np.zeros(({dim},), dtype=np.float32)\n"
        f"    out = rmsnorm_qwen35(x, w, eps={eps})\n"
        "    x32 = x.astype(np.float32)\n"
        f"    ref = (x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + {eps})) * (1.0 + w)\n"
        "    assert np.all(np.isfinite(out))\n"
        "    assert np.allclose(out.astype(np.float32), ref, atol=1e-2, rtol=1e-2)\n"
    )
    prompt = (
        f"Fix `rmsnorm_qwen35` in `solution.py` for hidden dimension `{dim}` and `eps={eps}`. "
        "It currently overflows in low precision and misses Qwen3.5's zero-centered `(1.0 + weight)` scaling. "
        "Upcast the variance reduction to float32, apply `(1.0 + weight)`, and verify with `pytest -q test_solution.py`."
    )
    return _pack_task("jax_rmsnorm_stability", idx, prompt, buggy, test)


def _task_online_lse_ce(rng: random.Random, idx: int) -> dict[str, Any]:
    vocab = rng.choice([97, 131, 257, 389])
    chunk = rng.choice([16, 32, 64])
    buggy = (
        "import numpy as np\n\n"
        f"def chunked_masked_ce(h: np.ndarray, w: np.ndarray, labels: np.ndarray, chunk_size: int = {chunk}) -> float:\n"
        "    # BUG: ignores -100 mask and does not subtract max logit before exp\n"
        "    logits = h @ w\n"
        "    lse = np.log(np.sum(np.exp(logits), axis=-1))\n"
        "    tgt = logits[np.arange(len(labels)), np.clip(labels, 0, w.shape[1] - 1)]\n"
        "    return float(np.mean(lse - tgt))\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import chunked_masked_ce\n\n"
        "def test_chunked_masked_ce():\n"
        f"    rng = np.random.default_rng({idx + 7})\n"
        f"    h = rng.standard_normal((12, 16)).astype(np.float32) * 15.0\n"
        f"    w = rng.standard_normal((16, {vocab})).astype(np.float32) * 4.0\n"
        f"    labels = rng.integers(0, {vocab}, size=(12,))\n"
        "    labels[::3] = -100\n"
        f"    got = chunked_masked_ce(h, w, labels, chunk_size={chunk})\n"
        "    logits = h @ w\n"
        "    m = np.max(logits, axis=-1, keepdims=True)\n"
        "    lse = m.squeeze(-1) + np.log(np.sum(np.exp(logits - m), axis=-1))\n"
        "    valid = labels >= 0\n"
        "    ref = float(np.mean(lse[valid] - logits[np.arange(12)[valid], labels[valid]]))\n"
        "    assert np.isfinite(got)\n"
        "    assert abs(got - ref) < 1e-4\n"
    )
    prompt = (
        f"Fix `chunked_masked_ce` in `solution.py` (vocab={vocab}, chunk_size={chunk}) to compute numerically stable "
        "tiled log-sum-exp cross-entropy over `labels >= 0` while ignoring `-100` masked positions. "
        "Verify with `pytest -q test_solution.py`."
    )
    return _pack_task("chunked_masked_ce", idx, prompt, buggy, test)


def _task_kahan_low_lr(rng: random.Random, idx: int) -> dict[str, Any]:
    steps = rng.choice([200, 400, 600])
    lr = rng.choice([1e-6, 2e-6, 5e-6])
    buggy = (
        "import numpy as np\n\n"
        "def kahan_step_f16(w: np.ndarray, comp: np.ndarray, grad: np.ndarray, lr: float):\n"
        "    # BUG: direct low-precision update loses sub-ULP steps\n"
        "    w_new = (w.astype(np.float32) - lr * grad.astype(np.float32)).astype(np.float16)\n"
        "    return w_new, comp\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import kahan_step_f16\n\n"
        "def test_kahan_accumulates_small_updates():\n"
        "    w = np.ones((32,), dtype=np.float16)\n"
        "    comp = np.zeros((32,), dtype=np.float16)\n"
        "    grad = np.ones((32,), dtype=np.float32)\n"
        f"    for _ in range({steps}):\n"
        f"        w, comp = kahan_step_f16(w, comp, grad, lr={lr})\n"
        f"    expected = 1.0 - {steps} * {lr}\n"
        "    assert abs(float(w.mean()) - expected) < 5e-4\n"
    )
    prompt = (
        f"Fix `kahan_step_f16` in `solution.py` so {steps} consecutive gradient steps at `lr={lr}` do not stall "
        "under float16 ULP rounding. Track the rounding residual in `comp` via Kahan summation and verify with `pytest -q test_solution.py`."
    )
    return _pack_task("kahan_low_lr", idx, prompt, buggy, test)


def _task_grad_accum_weighted(rng: random.Random, idx: int) -> dict[str, Any]:
    n_mb = rng.choice([4, 6, 8])
    buggy = (
        "import numpy as np\n\n"
        "def combine_microbatch_grads(mb_grads: list[np.ndarray], active_counts: list[int]) -> np.ndarray:\n"
        "    # BUG: unweighted mean skews gradients when active token counts differ per microbatch\n"
        "    return np.mean(np.stack(mb_grads, axis=0), axis=0)\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import combine_microbatch_grads\n\n"
        "def test_token_weighted_grad_accum():\n"
        f"    rng = np.random.default_rng({idx + 13})\n"
        f"    counts = [int(c) for c in rng.integers(1, 500, size=({n_mb},))]\n"
        f"    grads = [rng.standard_normal((8, 8)).astype(np.float32) for _ in range({n_mb})]\n"
        "    got = combine_microbatch_grads(grads, counts)\n"
        "    ref = sum(g * c for g, c in zip(grads, counts)) / float(sum(counts))\n"
        "    assert np.allclose(got, ref, atol=1e-5)\n"
    )
    prompt = (
        f"Fix `combine_microbatch_grads` in `solution.py` so gradient accumulation across {n_mb} microbatches "
        "weights each microbatch by its `active_counts` rather than taking an unweighted average. Verify with `pytest -q test_solution.py`."
    )
    return _pack_task("grad_accum_weighted", idx, prompt, buggy, test)


def _task_segment_causal_mask(rng: random.Random, idx: int) -> dict[str, Any]:
    seq_len = rng.choice([12, 16, 24])
    buggy = (
        "import numpy as np\n\n"
        "def build_packed_attn_mask(segment_ids: np.ndarray) -> np.ndarray:\n"
        "    # BUG: causal mask ignores packed document boundaries and padding (segment_id == 0)\n"
        "    s = segment_ids.shape[0]\n"
        "    return np.tril(np.ones((s, s), dtype=bool))\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import build_packed_attn_mask\n\n"
        "def test_packed_mask_isolates_documents():\n"
        f"    s = {seq_len}\n"
        "    seg = np.array([1] * (s // 3) + [2] * (s // 3) + [0] * (s - 2 * (s // 3)), dtype=np.int32)\n"
        "    m = build_packed_attn_mask(seg)\n"
        "    assert m.shape == (s, s)\n"
        "    assert not np.any(m[s // 3 : 2 * (s // 3), : s // 3])\n"
        "    assert not np.any(m[2 * (s // 3) :, :])\n"
        "    assert np.all(np.diag(m)[: 2 * (s // 3)])\n"
    )
    prompt = (
        f"Fix `build_packed_attn_mask` in `solution.py` (seq_len={seq_len}) so packed sequences enforce causal ordering, "
        "prevent cross-document attention between distinct `segment_ids`, and mask out padding (`segment_ids == 0`). "
        "Verify with `pytest -q test_solution.py`."
    )
    return _pack_task("segment_causal_mask", idx, prompt, buggy, test)


def _task_gspo_advantage_guard(rng: random.Random, idx: int) -> dict[str, Any]:
    std_floor = rng.choice([0.2, 0.25, 0.3])
    buggy = (
        "import numpy as np\n\n"
        f"def safeguarded_advantages(rewards: np.ndarray, std_floor: float = {std_floor}) -> np.ndarray:\n"
        "    # BUG: missing std_floor and non-positive failure clamp\n"
        "    r = rewards.astype(np.float32)\n"
        "    return (r - r.mean()) / (r.std() + 1e-8)\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import safeguarded_advantages\n\n"
        "def test_advantage_safeguards():\n"
        "    r = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.15], dtype=np.float32)\n"
        f"    adv = safeguarded_advantages(r, std_floor={std_floor})\n"
        "    assert np.all(adv[:7] <= 0.0)\n"
        "    assert adv[7] < 0.0\n"
        "    zero_var = safeguarded_advantages(np.ones(8, dtype=np.float32))\n"
        "    assert np.all(zero_var == 0.0)\n"
    )
    prompt = (
        f"Fix `safeguarded_advantages` in `solution.py` (std_floor={std_floor}) to enforce a minimum denominator of `std_floor`, "
        "clamp advantages to `<= 0.0` whenever `reward <= 0.0`, and zero out zero-variance groups. Verify with `pytest -q test_solution.py`."
    )
    return _pack_task("gspo_advantage_guard", idx, prompt, buggy, test)


def _task_blockwise_int8_quant(rng: random.Random, idx: int) -> dict[str, Any]:
    block_size = rng.choice([16, 32, 64])
    length = block_size * rng.choice([3, 5]) + rng.choice([3, 7, 11])
    buggy = (
        "import numpy as np\n\n"
        f"def quant_dequant_int8(x: np.ndarray, block_size: int = {block_size}) -> np.ndarray:\n"
        "    # BUG: crashes when len(x) is not divisible by block_size and divides by zero on zero blocks\n"
        "    blocks = x.reshape(-1, block_size)\n"
        "    scales = np.max(np.abs(blocks), axis=-1, keepdims=True) / 127.0\n"
        "    q = np.round(blocks / scales).astype(np.int8)\n"
        "    return (q.astype(np.float32) * scales).reshape(x.shape)\n"
    )
    test = (
        "import numpy as np\n"
        "from solution import quant_dequant_int8\n\n"
        "def test_blockwise_int8_nondivisible_and_zeros():\n"
        f"    rng = np.random.default_rng({idx + 19})\n"
        f"    x = rng.standard_normal(({length},)).astype(np.float32)\n"
        f"    x[:{block_size}] = 0.0\n"
        f"    out = quant_dequant_int8(x, block_size={block_size})\n"
        "    assert out.shape == x.shape\n"
        "    assert np.all(np.isfinite(out))\n"
        "    assert np.max(np.abs(out - x)) < 0.05\n"
    )
    prompt = (
        f"Fix `quant_dequant_int8` in `solution.py` (block_size={block_size}, length={length}) to pad non-divisible inputs, "
        "guard all-zero blocks with a scale floor, and unpad back to the original shape. Verify with `pytest -q test_solution.py`."
    )
    return _pack_task("blockwise_int8_quant", idx, prompt, buggy, test)


def _task_cosine_warmup_lr(rng: random.Random, idx: int) -> dict[str, Any]:
    total = rng.choice([100, 250, 500])
    warmup = rng.choice([10, 20, 25])
    peak = rng.choice([5e-6, 7e-6, 1e-5])
    buggy = (
        "import math\n\n"
        "def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_ratio: float = 0.1) -> float:\n"
        "    # BUG: forgets min_ratio floor and overflows past total_steps\n"
        "    if step < warmup_steps:\n"
        "        return peak_lr * step / max(warmup_steps, 1)\n"
        "    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))\n"
    )
    test = (
        "from solution import cosine_warmup_lr\n\n"
        "def test_cosine_warmup_bounds():\n"
        f"    lr0 = cosine_warmup_lr(0, {total}, {warmup}, {peak})\n"
        f"    lr_peak = cosine_warmup_lr({warmup - 1}, {total}, {warmup}, {peak})\n"
        f"    lr_end = cosine_warmup_lr({total}, {total}, {warmup}, {peak})\n"
        f"    lr_over = cosine_warmup_lr({total + 50}, {total}, {warmup}, {peak})\n"
        "    assert lr0 > 0.0\n"
        f"    assert abs(lr_peak - {peak}) < 1e-12\n"
        f"    assert abs(lr_end - {peak} * 0.1) < 1e-12\n"
        f"    assert abs(lr_over - {peak} * 0.1) < 1e-12\n"
    )
    prompt = (
        f"Fix `cosine_warmup_lr` in `solution.py` (total_steps={total}, warmup_steps={warmup}, peak_lr={peak}) so `step=0` "
        "starts at `(step + 1) / warmup_steps`, `step=warmup_steps-1` hits `peak_lr`, and steps `>= total_steps` clamp cleanly "
        "at `peak_lr * min_ratio`. Verify with `pytest -q test_solution.py`."
    )
    return _pack_task("cosine_warmup_lr", idx, prompt, buggy, test)


_ARCHETYPES = (
    _task_rmsnorm_stability,
    _task_online_lse_ce,
    _task_kahan_low_lr,
    _task_grad_accum_weighted,
    _task_segment_causal_mask,
    _task_gspo_advantage_guard,
    _task_blockwise_int8_quant,
    _task_cosine_warmup_lr,
)


def _pack_task(
    archetype: str,
    idx: int,
    prompt: str,
    buggy_code: str,
    test_code: str,
) -> dict[str, Any]:
    instance_id = f"tpu-{archetype}-{idx:06d}"
    return {
        "task_id": f"rl-sysml:{instance_id}",
        "domain": "systems_ml",
        "source": "tpu_sysml_executable",
        "instance_id": instance_id,
        "prompt": prompt,
        "metadata": {
            "archetype": archetype,
            "base_env": "jax_cpu_tpu",
            "test_command": "pytest -q test_solution.py",
            "seed_files": {
                "solution.py": buggy_code,
                "test_solution.py": test_code,
            },
        },
    }


def generate_tpu_sysml_rl_tasks(count: int, *, seed: int = 42) -> list[dict[str, Any]]:
    """Generate `count` deterministic, TPU/CPU-executable Systems ML RL tasks."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for idx in range(count):
        fn = _ARCHETYPES[idx % len(_ARCHETYPES)]
        tasks.append(fn(rng, idx))
    return tasks
