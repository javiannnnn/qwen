"""Tests for SandboxPool, domain graders, VllmTpuRolloutBackend, RFT, eval, and export."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from eval.run_eval import grade_eval_response, run_locked_eval
from export.export_model import estimate_rx6800xt_vram_gib
from rl.curriculum import ActiveFrontierCurriculum
from rl.graders import (
    LocalFakeGcpServer,
    grade_gcloud_rollout,
    grade_swe_sandbox,
    grade_systems_ml_sandbox,
    is_cuda_only_task,
    validate_gcloud_commands,
)
from rl.rft_generate import run_rft_collection
from rl.rollout_backend import VllmTpuRolloutBackend, parse_mimo_turn
from rl.sandbox import SandboxPool
from rl.schema import GSPOConfig, RLTask


def test_sandbox_pool_cow_fork_isolation_and_timeout(tmp_path: Path) -> None:
    pool = SandboxPool(tmp_path / "sb", command_timeout_sec=2.0, prefer_bwrap=False)
    parent = pool.acquire("task-1", seed_files={"app.py": "VALUE = 1\n"})
    try:
        b0 = pool.fork(parent, 0)
        b1 = pool.fork(parent, 1)
        try:
            (b0.workdir / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
            assert (b1.workdir / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
            assert (parent.workdir / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
            assert b0.modified_files() == ["app.py"]
            assert b1.modified_files() == []

            res_ok = b0.exec("python -c \"import app; assert app.VALUE == 42\"")
            assert res_ok.exit_code == 0
            assert not res_ok.timed_out
        finally:
            pool.release(b0)
            pool.release(b1)
    finally:
        pool.release(parent)


def test_graders_and_local_fake_gcp_server(tmp_path: Path) -> None:
    ok, errs = validate_gcloud_commands(
        ["gcloud compute tpus tpu-vm list --zone=us-central1-a --format=json"],
        reference_commands="gcloud compute tpus tpu-vm describe my-tpu --zone=us-central1-a",
    )
    assert ok and not errs

    bad_ok, bad_errs = validate_gcloud_commands(
        ["gcloud nonexistent-svc list --legacy-auth"],
        reference_commands="gcloud storage buckets list",
    )
    assert not bad_ok
    assert any("unknown_gcloud_group" in e for e in bad_errs)

    cuda_task = RLTask(
        task_id="t-cuda",
        domain="systems_ml",
        source="hkust-nlp/drkernel-rl-data",
        instance_id="drk-1",
        prompt="Write a @triton.jit kernel using tl.load",
    )
    assert is_cuda_only_task(cuda_task) is True

    gcp = LocalFakeGcpServer()
    base = gcp.start()
    try:
        req = urllib.request.Request(
            f"{base}/v2/projects/p1/locations/us-central1-a/nodes",
            data=json.dumps({"name": "tpu-1"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            created = json.loads(resp.read().decode("utf-8"))
        assert created["state"] == "READY"
        with urllib.request.urlopen(
            f"{base}/v2/projects/p1/locations/us-central1-a/nodes/tpu-1", timeout=5
        ) as resp:
            fetched = json.loads(resp.read().decode("utf-8"))
        assert fetched["name"] == "tpu-1"
    finally:
        gcp.stop()

    pool = SandboxPool(tmp_path / "grade_sb", prefer_bwrap=False)
    sb = pool.acquire("swe-1", seed_files={"calc.py": "def add(a, b): return a + b\n"})
    try:
        (sb.workdir / "calc.py").write_text("def add(a, b): return a + b\n# ok\n", encoding="utf-8")
        swe_out = grade_swe_sandbox(sb, 'python -c "import calc; assert calc.add(2, 3) == 5"')
        assert swe_out.tests_passed is True
        assert swe_out.clean_minimal_diff is True

        ml_out = grade_systems_ml_sandbox(
            sb, 'python -c "import calc; assert calc.add(1, 1) == 2"', baseline_runtime_ms=500.0, bench_runs=2
        )
        assert ml_out.tests_passed is True
        assert ml_out.candidate_runtime_ms is not None
    finally:
        pool.release(sb)

    gc_out = grade_gcloud_rollout(
        ["gcloud storage buckets list --format=json"], reference_commands="gcloud storage buckets list"
    )
    assert gc_out.tests_passed is True


def test_parse_mimo_turn_and_live_vllm_backend_with_mock_http(tmp_path: Path) -> None:
    parsed = parse_mimo_turn(
        '<think>Inspecting state</think><tool_call>{"name": "run_command", "arguments": {"command": "gcloud storage buckets list"}}</tool_call>'
    )
    assert parsed.thinking == "Inspecting state"
    assert not parsed.malformed_thinking
    assert not parsed.malformed_tool_json
    assert len(parsed.tool_calls) == 1

    bad = parse_mimo_turn("<think>unclosed <tool_call>{broken json</tool_call>")
    assert bad.malformed_thinking is True
    assert bad.malformed_tool_json is True

    turn_counter = {"n": 0}

    class _MockVllm(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            turn_counter["n"] += 1
            if len(req_body.get("messages", [])) == 1:
                content = '<think>check bucket</think><tool_call>{"name": "run_command", "arguments": {"command": "gcloud storage buckets list --format=json"}}</tool_call>'
            else:
                content = "<think>done</think>Verified buckets."
            resp = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "logprobs": {
                            "content": [
                                {"token": "ok", "token_id": 10, "logprob": -0.2},
                                {"token": "end", "token_id": 11, "logprob": -0.3},
                            ]
                        },
                    }
                ]
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVllm)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        cfg = GSPOConfig(fork_after_exploration_turn_k=1, use_prefix_dag_trainer=True)
        pool = SandboxPool(tmp_path / "vllm_sb", prefer_bwrap=False)
        backend = VllmTpuRolloutBackend(
            base_url=f"http://{host}:{port}",
            model_name="mimo-9b",
            config=cfg,
            sandbox_pool=pool,
            max_turns=3,
        )
        task = RLTask(
            task_id="gc-1",
            domain="gcloud",
            source="test",
            instance_id="gc-1",
            prompt="List GCS buckets",
            reference_commands="gcloud storage buckets list",
        )
        group = backend.generate_group(task, group_size=2, step=0)
        assert len(group) == 2
        assert group[0].prefix_len > 0
        assert group[0].token_ids[: group[0].prefix_len] == group[1].token_ids[: group[1].prefix_len]
        assert all(r.outcome.tests_passed for r in group)

        # Verify RFT runner produces valid warm-start JSONL for ActiveFrontierCurriculum
        tel_path = tmp_path / "rft_tel.jsonl"
        acc_path = tmp_path / "rft_acc.jsonl"
        summary = run_rft_collection(
            [task], backend, group_size=2, telemetry_out=tel_path, accepted_out=acc_path
        )
        assert summary["accepted_rollouts"] == 2
        curr = ActiveFrontierCurriculum([task])
        ws = curr.warm_start_from_jsonl(tel_path)
        assert ws["matched"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_locked_eval_runner_and_rx6800xt_vram_estimator(tmp_path: Path) -> None:
    eval_file = tmp_path / "mini_eval.jsonl"
    items = [
        {"eval_id": "e1", "domain": "gcloud", "problem_statement": "List TPUs", "reference_commands": "gcloud compute tpus tpu-vm list"},
        {"eval_id": "e2", "domain": "swe", "problem_statement": "Fix bug"},
        {"eval_id": "e3", "domain": "systems_ml", "problem_statement": "Optimize matmul"},
        {"eval_id": "e4", "domain": "terminal", "problem_statement": "Check disk"},
    ]
    eval_file.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    def _fake_gen(item: dict[str, Any]) -> str:
        dom = item["domain"]
        if dom == "gcloud":
            return "<think>ok</think>```bash\ngcloud compute tpus tpu-vm list --zone=us-central1-a\n```"
        if dom == "swe":
            return "<think>ok</think>```diff\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new\n```"
        if dom == "systems_ml":
            return "<think>ok</think>```python\nimport jax\ndef fused_op(x):\n    return jax.nn.silu(x) * x\n```"
        return "<think>ok</think>```bash\ndf -h /tmp\n```"

    report = run_locked_eval(eval_file, _fake_gen, out_path=tmp_path / "report.json")
    assert report["total_tasks"] == 4
    assert report["overall_pass_at_1"] == 1.0
    assert grade_eval_response(items[0], "<think>broken")["passed"] is False

    fp16_vram = estimate_rx6800xt_vram_gib("Q4_K_M", "fp16", 262144)
    q_vram = estimate_rx6800xt_vram_gib("Q4_K_M", "q8_0_q4_0", 262144)
    assert fp16_vram["fits_16gb_rx6800xt"] is False
    assert q_vram["fits_16gb_rx6800xt"] is True


def test_tpu_sysml_rl_tasks_are_non_cuda_and_buggy_starters_fail(tmp_path: Path) -> None:
    from data_pipeline.generate_sysml_rl import generate_tpu_sysml_rl_tasks

    tasks = generate_tpu_sysml_rl_tasks(16, seed=7)
    assert len(tasks) == 16
    pool = SandboxPool(tmp_path / "sysml_sb", prefer_bwrap=False)
    for row in tasks[:8]:
        rl_task = RLTask(**row)
        assert is_cuda_only_task(rl_task) is False
        sb = pool.acquire(rl_task.task_id, seed_files=rl_task.metadata["seed_files"])
        try:
            res = sb.exec(rl_task.metadata["test_command"])
            assert res.exit_code != 0, f"Buggy starter unexpectedly passed for {rl_task.task_id}"
        finally:
            pool.release(sb)
