"""Held-out evaluation runner for data/eval/eval_locked.jsonl (baseline, SFT, and GSPO)."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from data_pipeline._io import iter_jsonl
from data_pipeline.schema import write_json_atomic
from rl.graders import grade_swe_sandbox, grade_systems_ml_sandbox, validate_gcloud_commands
from rl.rollout_backend import parse_mimo_turn
from rl.sandbox import SandboxPool

_DIFF_MARKER_RE = re.compile(r"(?:^|\n)(?:diff --git|---\s+\S+|\+\+\+\s+\S+|@@\s+-\d+)")
_CODE_BLOCK_RE = re.compile(r"```(?:python|bash|sh|diff|triton|cuda)?\s*(.*?)```", re.DOTALL)


def _extract_candidate_commands(text: str, tool_calls: list[dict[str, Any]]) -> list[str]:
    cmds: list[str] = []
    for tc in tool_calls:
        cmd = str((tc.get("arguments") or {}).get("command") or "").strip()
        if cmd:
            cmds.append(cmd)
    if not cmds:
        for block in _CODE_BLOCK_RE.findall(text):
            for line in block.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    cmds.append(stripped)
    if not cmds:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("gcloud "):
                cmds.append(stripped)
    return cmds


def grade_eval_response(
    item: dict[str, Any],
    response_text: str,
    *,
    sandbox_pool: SandboxPool | None = None,
) -> dict[str, Any]:
    """Deterministically score one held-out eval response (sandbox-backed when test_command is present)."""
    domain = str(item.get("domain", "swe"))
    parsed = parse_mimo_turn(response_text)
    format_ok = (not parsed.malformed_thinking) and (not parsed.malformed_tool_json)

    if sandbox_pool is not None and item.get("test_command"):
        seed_files = dict(item.get("seed_files") or {})
        sb = sandbox_pool.acquire(str(item.get("eval_id", "eval")), seed_files=seed_files)
        try:
            blocks = _CODE_BLOCK_RE.findall(parsed.final_answer)
            target_file = str(item.get("target_file") or "solution.py")
            if blocks:
                out_file = sb.workdir / target_file
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(blocks[0], encoding="utf-8")
            if domain == "systems_ml":
                outcome = grade_systems_ml_sandbox(
                    sb, str(item["test_command"]), baseline_runtime_ms=item.get("baseline_runtime_ms")
                )
            else:
                outcome = grade_swe_sandbox(sb, str(item["test_command"]))
            return {
                "passed": outcome.tests_passed and format_ok,
                "format_ok": format_ok,
                "errors": [] if outcome.tests_passed else ["sandbox_test_failed"],
            }
        finally:
            sandbox_pool.release(sb)

    if domain == "gcloud":
        cmds = _extract_candidate_commands(parsed.final_answer, parsed.tool_calls)
        ok, errs = validate_gcloud_commands(
            cmds, reference_commands=str(item.get("reference_commands") or "")
        )
        return {"passed": ok and format_ok, "format_ok": format_ok, "errors": errs}

    if domain == "systems_ml":
        blocks = _CODE_BLOCK_RE.findall(parsed.final_answer)
        code = "\n".join(blocks) if blocks else parsed.final_answer
        has_kernel_or_module = any(
            kw in code for kw in ("def ", "class ", "torch", "jax", "triton")
        )
        return {
            "passed": has_kernel_or_module and format_ok and len(code.strip()) >= 40,
            "format_ok": format_ok,
            "errors": [] if has_kernel_or_module else ["missing_code_implementation"],
        }

    if domain == "terminal":
        cmds = _extract_candidate_commands(parsed.final_answer, parsed.tool_calls)
        ok = len(cmds) > 0 and format_ok
        return {"passed": ok, "format_ok": format_ok, "errors": [] if ok else ["no_terminal_command"]}

    # SWE: require a unified diff patch or structured code fix with valid format.
    has_patch = bool(_DIFF_MARKER_RE.search(parsed.final_answer)) or bool(
        _CODE_BLOCK_RE.search(parsed.final_answer)
    )
    return {
        "passed": has_patch and format_ok and len(parsed.final_answer.strip()) >= 30,
        "format_ok": format_ok,
        "errors": [] if has_patch else ["missing_patch_or_code"],
    }


def _query_openai_compatible(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"].get("content") or "")


def run_locked_eval(
    eval_path: str | Path,
    generate_fn: Callable[[dict[str, Any]], str],
    *,
    out_path: str | Path | None = None,
    limit: int | None = None,
    domains: set[str] | None = None,
    sandbox_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run held-out evaluation and return per-domain pass@1 + TRC dossier summary."""
    by_domain: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "format_ok": 0}
    )
    records: list[dict[str, Any]] = []
    pool = SandboxPool(sandbox_root) if sandbox_root else None
    t0 = time.perf_counter()

    for item in iter_jsonl(eval_path):
        dom = str(item.get("domain", "swe"))
        if domains and dom not in domains:
            continue
        if limit is not None and len(records) >= limit:
            break

        t_item = time.perf_counter()
        response = generate_fn(item)
        grade = grade_eval_response(item, response, sandbox_pool=pool)
        elapsed_ms = round((time.perf_counter() - t_item) * 1000.0, 2)

        stats = by_domain[dom]
        stats["total"] += 1
        stats["passed"] += int(bool(grade["passed"]))
        stats["format_ok"] += int(bool(grade["format_ok"]))
        records.append(
            {
                "eval_id": item.get("eval_id"),
                "domain": dom,
                "passed": grade["passed"],
                "format_ok": grade["format_ok"],
                "errors": grade["errors"],
                "latency_ms": elapsed_ms,
            }
        )

    domain_summary: dict[str, dict[str, Any]] = {}
    total_all = 0
    passed_all = 0
    for dom, st in sorted(by_domain.items()):
        total_all += st["total"]
        passed_all += st["passed"]
        domain_summary[dom] = {
            "total": st["total"],
            "passed": st["passed"],
            "pass_at_1": round(st["passed"] / max(st["total"], 1), 4),
            "format_ok_rate": round(st["format_ok"] / max(st["total"], 1), 4),
        }

    report = {
        "eval_path": str(eval_path),
        "total_tasks": total_all,
        "overall_pass_at_1": round(passed_all / max(total_all, 1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "domains": domain_summary,
        "records": records,
    }
    if out_path is not None:
        write_json_atomic(report, Path(out_path))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run locked 600-task evaluation suite.")
    parser.add_argument("--eval-path", type=Path, default=Path("data/eval/eval_locked.jsonl"))
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--model", type=str, default="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B")
    parser.add_argument("--domains", type=str, default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=Path("data/eval/eval_report.json"))
    args = parser.parse_args(argv)

    dom_filter = {d.strip() for d in args.domains.split(",") if d.strip()} or None
    report = run_locked_eval(
        args.eval_path,
        lambda item: _query_openai_compatible(
            args.base_url,
            args.model,
            str(item.get("problem_statement") or ""),
            max_tokens=args.max_tokens,
        ),
        out_path=args.out,
        limit=args.limit,
        domains=dom_filter,
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "records"}, indent=2, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
