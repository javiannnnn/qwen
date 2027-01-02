"""Build the 8,000-task Stage B RL prompt pool and locked held-out eval suite."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

from data_pipeline._io import ensure_dotenv_env
from data_pipeline.generate_sysml_rl import generate_tpu_sysml_rl_tasks
from data_pipeline.prepare_tasks import (
    collect_swe_smith_tasks,
    generate_gcloud_tasks,
    load_verified_blocklist,
)
from data_pipeline.schema import write_json_atomic


def _collect_nemotron_rl_swe(target: int, blocklist: set[str]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("nvidia/Nemotron-Cascade-RL-SWE", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(out) >= target:
            break
        instance_id = str(row.get("instance_id") or f"nemotron-swe-{idx:06d}").strip()
        if instance_id in blocklist:
            continue
        prompt = row.get("prompt") or row.get("original_prompt")
        if not prompt:
            continue
        out.append(
            {
                "task_id": f"rl-swe:{instance_id}",
                "domain": "swe",
                "source": "nvidia/Nemotron-Cascade-RL-SWE",
                "instance_id": instance_id,
                "prompt": prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False),
                "golden_patch": str(row.get("golden_patch") or ""),
            }
        )
        if len(out) % 1000 == 0:
            print(f"[rl-swe] collected {len(out)}/{target}", flush=True)
    return out


def _collect_drkernel_rl(target: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("hkust-nlp/drkernel-rl-data", split="train", streaming=True)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(out) >= target:
            break
        prompt = row.get("prompt")
        if not prompt:
            continue
        out.append(
            {
                "task_id": f"rl-sysml:drkernel-{idx:06d}",
                "domain": "systems_ml",
                "source": str(row.get("data_source") or "hkust-nlp/drkernel-rl-data"),
                "instance_id": f"drkernel-{idx:06d}",
                "prompt": prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False),
                "reward_model": row.get("reward_model"),
            }
        )
        if len(out) % 500 == 0:
            print(f"[rl-sysml] collected {len(out)}/{target}", flush=True)
    return out


def _extract_first_user_prompt(row: dict[str, Any]) -> str:
    convs = row.get("conversations") or row.get("messages") or []
    if isinstance(convs, str):
        try:
            convs = json.loads(convs)
        except json.JSONDecodeError:
            return convs.strip()
    for msg in convs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").lower()
        if role in ("user", "human"):
            text = str(msg.get("content") or msg.get("value") or "").strip()
            if text:
                return text
    return ""


def _build_locked_eval_suite(
    swe_eval_count: int = 150,
    gcloud_eval_count: int = 150,
    sysml_eval_count: int = 150,
    terminal_eval_count: int = 150,
    terminal_offset: int = 5000,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    eval_items: list[dict[str, Any]] = []
    for row in itertools.islice(ds, swe_eval_count):
        eval_items.append(
            {
                "eval_id": f"eval-swe:{row['instance_id']}",
                "domain": "swe",
                "source": "SWE-bench/SWE-bench_Verified",
                "instance_id": str(row["instance_id"]),
                "repo": str(row.get("repo") or ""),
                "problem_statement": str(row.get("problem_statement") or ""),
            }
        )

    # Generate disjoint held-out gcloud ops tasks (offset IDs past 10000)
    gcloud_all = generate_gcloud_tasks(1400 + gcloud_eval_count)
    for task in gcloud_all[-gcloud_eval_count:]:
        eval_items.append(
            {
                "eval_id": f"eval-gcloud:{task.task_id}",
                "domain": "gcloud",
                "source": "gcloud_eval_locked",
                "instance_id": task.instance_id,
                "repo": task.repo,
                "problem_statement": task.problem_statement,
                "reference_commands": task.gold_patch,
            }
        )

    # Held-out Systems ML GPU kernel tasks from ScalingIntelligence/KernelBench (L1/L2/L3)
    if sysml_eval_count > 0:
        per_level = [sysml_eval_count // 3, sysml_eval_count // 3, sysml_eval_count - 2 * (sysml_eval_count // 3)]
        for split_name, quota in zip(("level_1", "level_2", "level_3"), per_level):
            kb_ds = load_dataset("ScalingIntelligence/KernelBench", split=split_name)
            for row in itertools.islice(kb_ds, quota):
                pid = str(row.get("problem_id") or "")
                name = str(row.get("name") or f"{split_name}_{pid}")
                eval_items.append(
                    {
                        "eval_id": f"eval-sysml:kernelbench_{split_name}_{pid}",
                        "domain": "systems_ml",
                        "source": f"ScalingIntelligence/KernelBench/{split_name}",
                        "instance_id": f"kernelbench_{split_name}_{pid}",
                        "repo": name,
                        "problem_statement": str(row.get("code") or ""),
                        "level": int(row.get("level") or split_name[-1]),
                    }
                )

    # Disjoint Terminal/DevOps tasks sampled past the SFT training prefix (offset >= 5000)
    if terminal_eval_count > 0:
        term_ds = load_dataset("Lite-Coder/LiteCoder-Terminal-SFT", split="train", streaming=True)
        added = 0
        for idx, row in enumerate(term_ds):
            if idx < terminal_offset:
                continue
            prompt = _extract_first_user_prompt(row)
            if len(prompt) < 40:
                continue
            row_id = str(row.get("id") or f"litecoder-{idx:06d}")
            eval_items.append(
                {
                    "eval_id": f"eval-terminal:{row_id}",
                    "domain": "terminal",
                    "source": "Lite-Coder/LiteCoder-Terminal-SFT/heldout_offset_5000",
                    "instance_id": row_id,
                    "repo": "terminal",
                    "problem_statement": prompt,
                }
            )
            added += 1
            if added >= terminal_eval_count:
                break

    return eval_items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage B RL prompt pool and locked eval suite.")
    parser.add_argument("--rl-out", type=Path, default=Path("data/rl_prompts.jsonl"))
    parser.add_argument("--eval-out", type=Path, default=Path("data/eval_locked.jsonl"))
    parser.add_argument("--swe-count", type=int, default=4800)
    parser.add_argument("--sysml-count", type=int, default=2000)
    parser.add_argument("--gcloud-count", type=int, default=1200)
    parser.add_argument("--swe-eval-count", type=int, default=150)
    parser.add_argument("--gcloud-eval-count", type=int, default=150)
    parser.add_argument("--sysml-eval-count", type=int, default=150)
    parser.add_argument("--terminal-eval-count", type=int, default=150)
    parser.add_argument("--use-cuda-drkernel", action="store_true")
    args = parser.parse_args(argv)

    ensure_dotenv_env("HF_TOKEN")
    blocklist = load_verified_blocklist()

    rl_swe = _collect_nemotron_rl_swe(args.swe_count, blocklist)
    if len(rl_swe) < args.swe_count:
        extra = collect_swe_smith_tasks(
            args.swe_count - len(rl_swe), max_per_repo=80, blocklist=blocklist
        )
        for t in extra:
            rl_swe.append(
                {
                    "task_id": f"rl-swe:{t.instance_id}",
                    "domain": "swe",
                    "source": "SWE-bench/SWE-smith",
                    "instance_id": t.instance_id,
                    "prompt": t.problem_statement,
                    "golden_patch": t.gold_patch or "",
                }
            )

    rl_sysml = (
        _collect_drkernel_rl(args.sysml_count)
        if args.use_cuda_drkernel
        else generate_tpu_sysml_rl_tasks(args.sysml_count)
    )
    # Offset gcloud RL prompts past 1000 so they don't collide with distill_tasks_8k.jsonl
    gcloud_rl_raw = generate_gcloud_tasks(1000 + args.gcloud_count)[1000:]
    rl_gcloud = [
        {
            "task_id": f"rl-gcloud:{t.task_id}",
            "domain": "gcloud",
            "source": "gcloud_ops_rl",
            "instance_id": t.instance_id,
            "prompt": t.problem_statement,
            "reference_commands": t.gold_patch or "",
        }
        for t in gcloud_rl_raw
    ]

    rl_all = rl_swe + rl_sysml + rl_gcloud
    args.rl_out.parent.mkdir(parents=True, exist_ok=True)
    with args.rl_out.open("w", encoding="utf-8") as fh:
        for item in rl_all:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    eval_items = _build_locked_eval_suite(
        swe_eval_count=args.swe_eval_count,
        gcloud_eval_count=args.gcloud_eval_count,
        sysml_eval_count=args.sysml_eval_count,
        terminal_eval_count=args.terminal_eval_count,
    )
    with args.eval_out.open("w", encoding="utf-8") as fh:
        for item in eval_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "rl_out": str(args.rl_out),
        "rl_total": len(rl_all),
        "rl_swe": len(rl_swe),
        "rl_sysml": len(rl_sysml),
        "rl_gcloud": len(rl_gcloud),
        "eval_out": str(args.eval_out),
        "eval_total": len(eval_items),
        "verified_blocklist_size": len(blocklist),
    }
    write_json_atomic(summary, args.rl_out.with_suffix(".stats.json"))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
