"""Live vLLM-TPU rollout backend, MiMo parser, and turn-k CoW forked multi-turn loop."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rl.graders import (
    grade_gcloud_rollout,
    grade_swe_sandbox,
    grade_systems_ml_sandbox,
    is_cuda_only_task,
)
from rl.rewards import score_rollout
from rl.sandbox import SandboxInstance, SandboxPool
from rl.schema import GSPOConfig, RLTask, RolloutOutcome, RolloutRecord
from training.checkpoint import CheckpointManager

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_TAG_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class ParsedTurn:
    """Structured parse of one MiMo assistant turn."""

    thinking: str
    tool_calls: list[dict[str, Any]]
    final_answer: str
    malformed_thinking: bool
    malformed_tool_json: bool


def parse_mimo_turn(
    text: str,
    *,
    api_tool_calls: list[dict[str, Any]] | None = None,
) -> ParsedTurn:
    """Parse MiMo `<think>` blocks and tool-call JSON payloads deterministically."""
    has_open = "<think>" in text
    has_close = "</think>" in text
    malformed_thinking = has_open != has_close

    think_matches = _THINK_RE.findall(text)
    thinking = "\n".join(m.strip() for m in think_matches).strip()
    body = _THINK_RE.sub("", text).strip()

    parsed_calls: list[dict[str, Any]] = []
    malformed_json = False

    if api_tool_calls:
        for tc in api_tool_calls:
            fn = tc.get("function", tc)
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    malformed_json = True
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                malformed_json = True
                args = {}
            parsed_calls.append({"name": str(fn.get("name", "")), "arguments": args})

    for raw_tag in _TOOL_TAG_RE.findall(body):
        try:
            obj = json.loads(raw_tag.strip())
            if isinstance(obj, dict) and "name" in obj:
                parsed_calls.append(obj)
            else:
                malformed_json = True
        except json.JSONDecodeError:
            malformed_json = True

    final_answer = _TOOL_TAG_RE.sub("", body).strip()
    return ParsedTurn(
        thinking=thinking,
        tool_calls=parsed_calls,
        final_answer=final_answer,
        malformed_thinking=malformed_thinking,
        malformed_tool_json=malformed_json,
    )


def _http_post_json(url: str, payload: dict[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class VllmTpuRolloutBackend:
    """OpenAI-compatible vLLM-TPU rollout engine paired with SandboxPool and turn-k forking."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        config: GSPOConfig,
        sandbox_pool: SandboxPool,
        tokenizer: Callable[[str], list[int]] | None = None,
        weight_sync_dir: str | Path | None = None,
        reload_endpoint: str | None = None,
        max_turns: int = 12,
        temperature: float = 0.8,
        max_tokens_per_turn: int = 1024,
        request_timeout_sec: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.config = config
        self.sandbox_pool = sandbox_pool
        self.tokenizer = tokenizer or (lambda s: [ord(c) % 255 + 1 for c in s[:4096]])
        self.weight_sync_dir = Path(weight_sync_dir) if weight_sync_dir else None
        self.reload_endpoint = reload_endpoint
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_tokens_per_turn = max_tokens_per_turn
        self.request_timeout_sec = request_timeout_sec
        self.weight_sync_count = 0

    def sync_weights(self, params: Any) -> None:
        """Persist latest JAX weights and notify vLLM-TPU to reload if configured."""
        if self.weight_sync_dir is not None:
            mgr = CheckpointManager(self.weight_sync_dir, max_to_keep=1, prefer_orbax=False)
            ckpt_path = mgr.save(self.weight_sync_count, params, None, {"sync": self.weight_sync_count})
            if self.reload_endpoint:
                _http_post_json(
                    self.reload_endpoint,
                    {"checkpoint_path": ckpt_path, "sync_step": self.weight_sync_count},
                    timeout=self.request_timeout_sec,
                )
        self.weight_sync_count += 1

    def _call_chat(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, list[dict[str, Any]], list[int], list[float]]:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens_per_turn,
            "logprobs": True,
        }
        data = _http_post_json(
            f"{self.base_url}/v1/chat/completions",
            payload,
            timeout=self.request_timeout_sec,
        )
        choice = data["choices"][0]
        msg = choice.get("message", {})
        content = str(msg.get("content") or "")
        api_tool_calls = list(msg.get("tool_calls") or [])

        lp_content = (choice.get("logprobs") or {}).get("content") or []
        if lp_content:
            tok_ids = [
                int(item.get("token_id", (sum(ord(c) for c in str(item.get("token", "a"))) % 255) + 1))
                for item in lp_content
            ]
            tok_lps = [float(item.get("logprob", 0.0)) for item in lp_content]
        else:
            tok_ids = self.tokenizer(content)
            tok_lps = [0.0] * len(tok_ids)
        return content, api_tool_calls, tok_ids, tok_lps

    def _run_turns(
        self,
        sandbox: SandboxInstance,
        messages: list[dict[str, str]],
        token_ids: list[int],
        assistant_mask: list[int],
        old_logprobs: list[float],
        *,
        max_steps: int,
        task_domain: str,
    ) -> tuple[bool, bool, bool, list[str]]:
        malformed_json = False
        malformed_think = False
        hit_limit = True
        gcloud_cmds: list[str] = []

        for _ in range(max_steps):
            content, api_calls, gen_ids, gen_lps = self._call_chat(messages)
            token_ids.extend(gen_ids)
            assistant_mask.extend([1] * len(gen_ids))
            old_logprobs.extend(gen_lps)
            messages.append({"role": "assistant", "content": content})

            parsed = parse_mimo_turn(content, api_tool_calls=api_calls)
            malformed_json = malformed_json or parsed.malformed_tool_json
            malformed_think = malformed_think or parsed.malformed_thinking

            if not parsed.tool_calls:
                hit_limit = False
                break

            tool_outputs: list[str] = []
            for tc in parsed.tool_calls:
                cmd = str((tc.get("arguments") or {}).get("command") or "").strip()
                if not cmd:
                    malformed_json = True
                    tool_outputs.append("ERROR: missing command argument")
                    continue
                if task_domain == "gcloud" and "gcloud " in cmd:
                    gcloud_cmds.append(cmd)
                    tool_outputs.append(f"[recorded gcloud command] {cmd}")
                else:
                    res = sandbox.exec(cmd)
                    out = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
                    tool_outputs.append(f"[exit={res.exit_code}] {out[:2000]}")

            obs_text = "\n".join(tool_outputs)
            obs_ids = self.tokenizer(obs_text)
            token_ids.extend(obs_ids)
            assistant_mask.extend([0] * len(obs_ids))
            old_logprobs.extend([0.0] * len(obs_ids))
            messages.append({"role": "tool", "content": obs_text})

        return malformed_json, malformed_think, hit_limit, gcloud_cmds

    def _grade_task(
        self,
        task: RLTask,
        sandbox: SandboxInstance,
        *,
        gcloud_cmds: list[str],
        malformed_json: bool,
        malformed_think: bool,
        hit_limit: bool,
        response_tokens: int,
    ) -> RolloutOutcome:
        if task.domain == "gcloud":
            return grade_gcloud_rollout(
                gcloud_cmds or sandbox.command_history,
                reference_commands=task.reference_commands,
                malformed_tool_json=malformed_json,
                malformed_thinking_tags=malformed_think,
                hit_turn_limit=hit_limit,
                response_tokens=response_tokens,
            )

        test_cmd = str(task.metadata.get("test_command") or "pytest -q")
        if task.domain == "systems_ml":
            if is_cuda_only_task(task) and not task.metadata.get("allow_cuda_eval", False):
                return RolloutOutcome(
                    tests_passed=False,
                    malformed_tool_json=malformed_json,
                    malformed_thinking_tags=malformed_think,
                    command_history=list(sandbox.command_history),
                    edited_any_file=bool(sandbox.modified_files()),
                    hit_turn_limit=hit_limit,
                    response_tokens=response_tokens,
                )
            return grade_systems_ml_sandbox(
                sandbox,
                test_cmd,
                baseline_runtime_ms=task.metadata.get("baseline_runtime_ms"),
                malformed_tool_json=malformed_json,
                malformed_thinking_tags=malformed_think,
                hit_turn_limit=hit_limit,
                response_tokens=response_tokens,
            )

        return grade_swe_sandbox(
            sandbox,
            test_cmd,
            malformed_tool_json=malformed_json,
            malformed_thinking_tags=malformed_think,
            hit_turn_limit=hit_limit,
            response_tokens=response_tokens,
        )

    def generate_group(
        self, task: RLTask, group_size: int, step: int
    ) -> list[RolloutRecord]:
        """Generate `group_size` rollouts with optional turn-k CoW prefix forking."""
        seed_files = task.metadata.get("seed_files")
        base_env = str(task.metadata.get("base_env", "default"))
        prompt_ids = self.tokenizer(task.prompt)

        root_sb = self.sandbox_pool.acquire(
            task.task_id, base_env=base_env, seed_files=seed_files
        )
        root_msgs = [{"role": "user", "content": task.prompt}]
        root_toks = list(prompt_ids)
        root_mask = [0] * len(prompt_ids)
        root_lps = [0.0] * len(prompt_ids)

        fork_turns = (
            min(self.config.fork_after_exploration_turn_k, max(self.max_turns - 1, 0))
            if (self.config.use_prefix_dag_trainer and group_size > 1)
            else 0
        )

        root_mal_j = root_mal_t = False
        root_gcloud: list[str] = []
        if fork_turns > 0:
            root_mal_j, root_mal_t, _, root_gcloud = self._run_turns(
                root_sb,
                root_msgs,
                root_toks,
                root_mask,
                root_lps,
                max_steps=fork_turns,
                task_domain=task.domain,
            )
        shared_prefix_len = len(root_toks)
        rem_turns = max(self.max_turns - fork_turns, 1)

        records: list[RolloutRecord] = []
        try:
            for idx in range(group_size):
                branch_sb = self.sandbox_pool.fork(root_sb, idx)
                b_msgs = [dict(m) for m in root_msgs]
                b_toks = list(root_toks)
                b_mask = list(root_mask)
                b_lps = list(root_lps)
                try:
                    mal_j, mal_t, hit_lim, b_gcloud = self._run_turns(
                        branch_sb,
                        b_msgs,
                        b_toks,
                        b_mask,
                        b_lps,
                        max_steps=rem_turns,
                        task_domain=task.domain,
                    )
                    outcome = self._grade_task(
                        task,
                        branch_sb,
                        gcloud_cmds=root_gcloud + b_gcloud,
                        malformed_json=root_mal_j or mal_j,
                        malformed_think=root_mal_t or mal_t,
                        hit_limit=hit_lim,
                        response_tokens=sum(b_mask),
                    )
                    breakdown = score_rollout(outcome, self.config.rewards)
                    records.append(
                        RolloutRecord(
                            task_id=task.task_id,
                            rollout_id=f"{task.task_id}:s{step}:g{idx}",
                            token_ids=b_toks,
                            assistant_mask=b_mask,
                            old_logprobs=b_lps,
                            prefix_len=shared_prefix_len,
                            outcome=outcome,
                            reward_breakdown=breakdown,
                        )
                    )
                finally:
                    self.sandbox_pool.release(branch_sb)
        finally:
            self.sandbox_pool.release(root_sb)

        return records
