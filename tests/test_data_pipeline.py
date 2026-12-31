"""Behavioral tests for ingestion, cleaning, tokenization, BFD packing, and idempotency."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.clean import (
    BenchmarkIndex,
    clean_corpus,
    decontaminate,
    deduplicate_exact,
    deduplicate_minhash,
    load_benchmark_reference,
    normalize_and_scrub,
    validate_quality,
)
from data_pipeline.cli import run_pipeline
from data_pipeline.ingest import SOURCE_ADAPTERS, ingest_source
from data_pipeline.pack import active_cap_for_bucket, pack_cross_bucket_bfd, split_train_val
from data_pipeline.schema import (
    CanonicalTrajectory,
    CleaningConfig,
    DecontamSpec,
    EscalationJudgeConfig,
    Message,
    PackingConfig,
    PipelineConfig,
    SourceSpec,
    StorageConfig,
    TokenizationConfig,
    TokenizedTrajectory,
    ToolCall,
    VerificationConfig,
    canonical_to_table,
    compute_content_hash,
    table_to_canonical,
    table_to_packed,
)
from data_pipeline.storage import GcsShardStore, LocalShardStore, parse_gcs_uri
from data_pipeline.tokenize_mask import tokenize_corpus, tokenize_trajectory
from data_pipeline.verify import (
    GeminiDecisionVerifier,
    MockEscalationJudge,
    MockVerifier,
    OpenAICompatibleJudge,
    verify_corpus,
)


class FakeChatMLTokenizer:
    """Deterministic word/marker tokenizer matching MiMo ChatML framing."""

    pad_token_id = 0
    eos_token_id = 2

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<|pad|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
        }
        self._next_id = 10
        self._pattern = re.compile(r"<\|im_start\|>|<\|im_end\|>|\S+|\s+")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for token in self._pattern.findall(text):
            if token not in self._vocab:
                self._vocab[token] = self._next_id
                self._next_id += 1
            ids.append(self._vocab[token])
        return ids

    def id_for(self, token: str) -> int:
        return self._vocab[token]


def _make_traj(
    trajectory_id: str,
    user_text: str,
    assistant_text: str,
    *,
    source: str = "test_src",
    repo: str | None = "org/repo",
    instance_id: str | None = None,
    system_text: str = "You are a helpful SWE agent.",
    tool_text: str | None = None,
    tool_calls: list[ToolCall] | None = None,
) -> CanonicalTrajectory:
    messages = [
        Message(role="system", content=system_text),
        Message(role="user", content=user_text),
        Message(role="assistant", content=assistant_text, tool_calls=tool_calls or []),
    ]
    if tool_text is not None:
        messages.append(Message(role="tool", content=tool_text, tool_call_id="call_1", name="bash"))
        messages.append(Message(role="assistant", content="Verified fix and all tests pass."))
    return CanonicalTrajectory(
        trajectory_id=trajectory_id,
        source=source,
        domain="swe",
        repo=repo,
        instance_id=instance_id,
        messages=messages,
        resolved=True,
        content_hash=compute_content_hash(messages),
    )


def test_source_adapters_and_boundary_filtering(tmp_path: Path) -> None:
    # 1. swe_smith: JSON-string messages + repo extraction from instance_id before first '.'
    smith_spec = SourceSpec(
        name="swe_smith_tool",
        repo_or_path="SWE-bench/SWE-smith-trajectories",
        split="tool",
        adapter="swe_smith",
    )
    smith_row = {
        "messages": json.dumps(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "fix bug"},
                {
                    "role": "assistant",
                    "content": "running test",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": {"cmd": "pytest"}},
                        }
                    ],
                },
                {"role": "tool", "content": "1 passed", "tool_call_id": "call_1", "name": "bash"},
            ]
        ),
        "instance_id": "pallets__flask.1234",
        "resolved": True,
        "model": "claude",
        "traj_id": "smith-1",
        "patch": "diff --git a/x b/x",
    }
    smith_traj = SOURCE_ADAPTERS["swe_smith"](smith_row, smith_spec)
    assert smith_traj is not None
    assert smith_traj.trajectory_id == "smith-1"
    assert smith_traj.repo == "pallets/flask"
    assert smith_traj.resolved is True
    assert smith_traj.messages[2].tool_calls[0].name == "bash"
    assert json.loads(smith_traj.messages[2].tool_calls[0].arguments) == {"cmd": "pytest"}

    # Malformed JSON messages rejected cleanly
    assert SOURCE_ADAPTERS["swe_smith"]({"messages": "{not-json", "resolved": True}, smith_spec) is None

    # 2. openhands_sft: list messages, resolved defaults True
    oh_spec = SourceSpec(
        name="openhands_sft",
        repo_or_path="SWE-Gym/OpenHands-SFT-Trajectories",
        split="train.success.oss",
        adapter="openhands_sft",
    )
    oh_traj = SOURCE_ADAPTERS["openhands_sft"](
        {
            "messages": [
                {"role": "user", "content": "fix issue"},
                {"role": "assistant", "content": "done"},
            ],
            "instance_id": "django__django-1111",
        },
        oh_spec,
    )
    assert oh_traj is not None
    assert oh_traj.resolved is True
    assert oh_traj.repo == "django/django"

    # 3. nebius_swe_agent: role normalization, text/system_prompt, target=False filtering
    neb_spec = SourceSpec(
        name="nebius_swe_agent",
        repo_or_path="nebius/SWE-agent-trajectories",
        split="train",
        adapter="nebius_swe_agent",
        only_resolved=True,
    )
    neb_unresolved = SOURCE_ADAPTERS["nebius_swe_agent"](
        {
            "instance_id": "AnalogJ__lexicon-336",
            "model_name": "qwen",
            "target": False,
            "exit_status": "submitted",
            "trajectory": [
                {"role": "system", "system_prompt": "sys prompt", "text": None},
                {"role": "human", "text": "solve it"},
                {"role": "ai", "text": "editing file"},
                {"role": "observation", "text": "ok"},
            ],
        },
        neb_spec,
    )
    assert neb_unresolved is not None
    assert neb_unresolved.resolved is False
    assert neb_unresolved.repo == "AnalogJ/lexicon"
    assert [m.role for m in neb_unresolved.messages] == ["system", "user", "assistant", "tool"]

    # 4. local_jsonl via ingest_source: ShareGPT + OpenAI + unresolved + malformed filtering
    jsonl_path = tmp_path / "fixture.jsonl"
    rows = [
        json.dumps(
            {
                "trajectory_id": "local-ok-1",
                "repo": "org/alpha",
                "resolved": True,
                "conversations": [
                    {"from": "system", "value": "sys"},
                    {"from": "human", "value": "question"},
                    {"from": "gpt", "value": "answer"},
                ],
            }
        ),
        json.dumps(
            {
                "trajectory_id": "local-unresolved",
                "resolved": False,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "failed"},
                ],
            }
        ),
        "{broken json line",
        json.dumps({"messages": []}),
    ]
    jsonl_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    local_spec = SourceSpec(
        name="local_fixture",
        repo_or_path=str(jsonl_path),
        adapter="local_jsonl",
        only_resolved=True,
    )
    kept, stats = ingest_source(local_spec, tmp_path / "out")
    assert [t.trajectory_id for t in kept] == ["local-ok-1"]
    assert stats["kept"] == 1
    assert stats["dropped_unresolved"] == 1
    assert stats["dropped_malformed"] == 2


def test_cleaning_scrubbing_dedup_and_decontamination(tmp_path: Path) -> None:
    # Secret redaction + Unicode NFC + control char stripping
    raw_secret_traj = _make_traj(
        "t-secret",
        "Check env\x00\x07 with key sk-proj-1234567890abcdefghij1234567890 and ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
        "Using cafe\u0301 and AWS AKIAIOSFODNN7EXAMPLE and hf_abcdefghijklmnopqrstuvwxyz123456 "
        "plus -----BEGIN RSA PRIVATE KEY-----\nABC\n-----END RSA PRIVATE KEY----- cleanly.",
    )
    scrubbed = normalize_and_scrub(raw_secret_traj)
    combined = " ".join(m.content for m in scrubbed.messages)
    assert "\x00" not in combined
    assert "\x07" not in combined
    assert "caf\u00e9" in combined
    assert "sk-proj-" not in combined
    assert "ghp_" not in combined
    assert "AKIAIOSFODNN7EXAMPLE" not in combined
    assert "hf_" not in combined
    assert "PRIVATE KEY" not in combined
    assert combined.count("[REDACTED_SECRET]") == 5

    # Quality validation
    cfg = CleaningConfig(min_messages=2, min_chars=80, min_assistant_chars=20)
    assert validate_quality(_make_traj("short", "hi", "ok"), cfg) == "too_short_chars"
    no_asst = CanonicalTrajectory(
        trajectory_id="no-asst",
        source="s",
        domain="swe",
        messages=[
            Message(role="system", content="You are an agent."),
            Message(role="user", content="x" * 120),
        ],
        content_hash="h",
    )
    assert validate_quality(normalize_and_scrub(no_asst), cfg) == "no_assistant_turn"

    looping = _make_traj(
        "loop",
        "Please fix the failing module in the repository.",
        " ".join(["retrying command failed again"] * 25),
    )
    assert validate_quality(looping, cfg) == "excessive_repetition"

    # Exact & MinHash LSH dedup
    base_user = (
        "Investigate failing test_query_parser in src/parser.py when handling nested "
        "boolean expressions with parentheses and escaped string literals across multiple lines "
        "in complex filter predicates inside the query planner module."
    )
    base_asst = (
        "I inspected src/parser.py lines 40 to 110 and noticed the tokenizer skips closing "
        "parentheses after escaped quotes in multi-line expressions. Updating _consume_string "
        "and adding a regression test in tests/test_parser.py resolves the failure cleanly."
    )
    t1 = _make_traj("t1", base_user, base_asst, repo="org/one")
    t1_exact = _make_traj("t1_exact", base_user, base_asst, repo="org/one")
    t1_near = _make_traj(
        "t1_near",
        base_user,
        base_asst + " Verified.",
        repo="org/one",
    )
    t_distinct = _make_traj(
        "t_distinct",
        "Add support for async connection pooling with configurable timeouts in db/pool.py and update tests.",
        "Added AsyncPool.acquire timeout handling using asyncio.wait_for and verified pool exhaustion tests.",
        repo="org/two",
    )

    exact_out = deduplicate_exact([t1, t1_exact, t1_near, t_distinct])
    assert [t.trajectory_id for t in exact_out] == ["t1", "t1_near", "t_distinct"]

    minhash_out = deduplicate_minhash(exact_out, threshold=0.80, num_perm=128, shingle_size=5)
    assert [t.trajectory_id for t in minhash_out] == ["t1", "t_distinct"]

    # Benchmark decontamination (both instance_id and 13-gram problem statement overlap)
    bench_file = tmp_path / "bench.jsonl"
    held_out_stmt = (
        "When calling serialize_graph with an empty node dictionary the function raises "
        "KeyError instead of returning an empty adjacency list."
    )
    bench_file.write_text(
        json.dumps({"instance_id": "sympy__sympy-9999", "problem_statement": held_out_stmt}) + "\n",
        encoding="utf-8",
    )
    bench_index = load_benchmark_reference(
        [DecontamSpec(name="test_bench", repo_or_path=str(bench_file))],
        cache_dir=tmp_path / "cache",
        ngram_size=13,
    )
    assert (tmp_path / "cache" / "decontam_test_bench.json").exists()

    t_id_leak = _make_traj(
        "id-leak",
        "Fix unrelated prompt text that is long enough to pass quality checks cleanly.",
        "Applied patch and verified all unit tests in the suite pass without errors.",
        instance_id="sympy__sympy-9999",
    )
    t_ngram_leak = _make_traj(
        "ngram-leak",
        f"Issue description: {held_out_stmt} Please fix it.",
        "Fixed serialize_graph to handle empty node dictionary and added a regression test.",
        instance_id="other__repo-1",
    )

    cleaned, clean_stats = clean_corpus(
        [t1, t1_exact, t1_near, t_distinct, t_id_leak, t_ngram_leak],
        cfg,
        bench_index=bench_index,
    )
    assert [t.trajectory_id for t in cleaned] == ["t1", "t_distinct"]
    assert clean_stats["exact_dedup_drops"] == 1
    assert clean_stats["minhash_dedup_drops"] == 1
    assert clean_stats["decontam_drops"] == {
        "decontam_instance_id": 1,
        "decontam_ngram_overlap": 1,
    }


def test_tokenization_and_assistant_only_loss_mask() -> None:
    tok = FakeChatMLTokenizer()
    traj = _make_traj(
        "tok-1",
        "Run tests on utils.py",
        "Running bash now.",
        system_text="System rules.",
        tool_text="2 passed",
        tool_calls=[ToolCall(id="c1", name="bash", arguments='{"cmd": "pytest"}')],
    )
    tokenized = tokenize_trajectory(traj, tok)
    assert tokenized.total_tokens == len(tokenized.input_ids)
    assert tokenized.active_tokens == sum(tokenized.loss_mask)
    assert tokenized.active_tokens > 0

    # Verify exact boundaries: `<|im_start|>assistant\n` is masked (0), while
    # assistant body + tool_call + `<|im_end|>` are unmasked (1); system/user/tool are 0.
    im_start_id = tok.id_for("<|im_start|>")
    im_end_id = tok.id_for("<|im_end|>")
    assistant_id = tok.id_for("assistant")

    assistant_header_positions = [
        i
        for i in range(len(tokenized.input_ids) - 1)
        if tokenized.input_ids[i] == im_start_id and tokenized.input_ids[i + 1] == assistant_id
    ]
    assert len(assistant_header_positions) == 2
    for pos in assistant_header_positions:
        # <|im_start|>, "assistant", "\n" -> all 0
        assert tokenized.loss_mask[pos : pos + 3] == [0, 0, 0]
        # Immediately following token is assistant body -> 1
        assert tokenized.loss_mask[pos + 3] == 1

    # Verify system/user/tool `<|im_end|>` tokens have mask 0, assistant `<|im_end|>` tokens have mask 1
    end_positions = [i for i, tid in enumerate(tokenized.input_ids) if tid == im_end_id]
    assert [tokenized.loss_mask[p] for p in end_positions] == [0, 0, 1, 0, 1]

    # Over-length and over-active-cap filtering in tokenize_corpus
    long_traj = _make_traj("too-long", "word " * 300, "reply " * 20)
    high_active_traj = _make_traj("high-active", "short prompt", "reply " * 150)
    kept, tok_stats = tokenize_corpus(
        [traj, long_traj, high_active_traj],
        tok,
        TokenizationConfig(max_length=512, active_cap_ratio=0.375, active_cap_align=64),
        length_buckets=[256, 512],
    )
    assert [t.trajectory_id for t in kept] == ["tok-1"]
    assert tok_stats["dropped_over_max_length"] == 1
    assert tok_stats["dropped_over_active_cap"] == 1


def test_cross_bucket_bfd_packing_and_group_split() -> None:
    # Bucket 1024 with ratio=0.375, align=128 -> active_cap = 384
    # Bucket 2048 with ratio=0.375, align=128 -> active_cap = 768
    assert active_cap_for_bucket(16384, 0.375, 256) == 6144
    assert active_cap_for_bucket(1024, 0.375, 128) == 384

    def fake_tok(tid: str, total: int, active: int, repo: str) -> TokenizedTrajectory:
        input_ids = [100 + (i % 50) for i in range(total)]
        loss_mask = [1] * active + [0] * (total - active)
        return TokenizedTrajectory(
            trajectory_id=tid,
            source="s",
            domain="swe",
            repo=repo,
            input_ids=input_ids,
            loss_mask=loss_mask,
            total_tokens=total,
            active_tokens=active,
        )

    # Doc D: total=1850, active=700 -> opens 2048 bucket (rem total=198, rem active=68)
    # Doc A: total=700, active=300  -> opens 1024 bucket (rem total=324, rem active=84)
    # Doc B: total=260, active=150  -> total fits Doc A's 1024 bin (700+260=960<=1024) BUT fails active_cap
    #                                  (300+150=450>384), and fails Doc D total, so opens new 1024 bin!
    # Doc C: total=250, active=50   -> fits Doc A's 1024 bin (slack 74 < Doc B's slack 514)
    # Doc E: total=150, active=40   -> cross-bucket hole-fills Doc D's 2048 bin (slack 48 < Doc B's slack 614)
    trajs = [
        fake_tok("docA", 700, 300, "org/r1"),
        fake_tok("docB", 260, 150, "org/r1"),
        fake_tok("docC", 250, 50, "org/r2"),
        fake_tok("docD", 1850, 700, "org/r3"),
        fake_tok("docE", 150, 40, "org/r4"),
    ]
    packs, metrics = pack_cross_bucket_bfd(
        trajs,
        split="train",
        length_buckets=[1024, 2048],
        active_cap_ratio=0.375,
        active_cap_align=128,
        pad_token_id=0,
        curriculum="short_to_long",
    )
    assert metrics["active_cap_overflows"] == 0
    assert len(packs) == 3
    # short_to_long curriculum: 1024 packs come before 2048 pack
    assert [p.bucket_size for p in packs] == [1024, 1024, 2048]
    assert packs[0].doc_ids == ["docA", "docC"]
    assert packs[1].doc_ids == ["docB"]
    assert packs[2].doc_ids == ["docD", "docE"]

    # Check segment_ids, position_ids reset, loss_mask, and labels on pack 0 (docA=700, docC=250, pad=74)
    p0 = packs[0]
    assert p0.segment_ids[:700] == [1] * 700
    assert p0.segment_ids[700:950] == [2] * 250
    assert p0.segment_ids[950:] == [0] * 74
    assert p0.position_ids[:700] == list(range(700))
    assert p0.position_ids[700:950] == list(range(250))
    assert p0.position_ids[950:] == [0] * 74
    for tok_id, mask, label in zip(p0.input_ids, p0.loss_mask, p0.labels):
        assert label == (tok_id if mask == 1 else -100)

    # Group-aware split: zero repo leakage between train and val
    split_trajs = [
        fake_tok(f"r{r}_d{d}", 100, 30, f"org/repo_{r}")
        for r in range(10)
        for d in range(2)
    ]
    train_s, val_s = split_train_val(split_trajs, val_fraction=0.2, seed=42)
    assert train_s and val_s
    train_repos = {t.repo for t in train_s}
    val_repos = {t.repo for t in val_s}
    assert train_repos.isdisjoint(val_repos)


def test_end_to_end_pipeline_idempotency(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "corpus.jsonl"
    bench_path = tmp_path / "bench.jsonl"
    out_dir = tmp_path / "processed"

    sample_rows = []
    for i in range(6):
        repo = f"org/repo_{i % 3}"
        diff_snippet = (
            f"diff --git a/module_{i}.py b/module_{i}.py\n+fixed case {i}"
            if i % 2 == 0
            else f"Updated module_{i}.py handler for case {i}."
        )
        sample_rows.append(
            json.dumps(
                {
                    "trajectory_id": f"traj-{i}",
                    "repo": repo,
                    "instance_id": f"org__repo_{i % 3}-{i}",
                    "resolved": True,
                    "messages": [
                        {"role": "system", "content": "You are a coding assistant."},
                        {
                            "role": "user",
                            "content": f"Fix unique bug number {i} in module_{i}.py where parser fails on token {i * 17}.",
                        },
                        {
                            "role": "assistant",
                            "content": diff_snippet,
                            "tool_calls": [
                                {
                                    "id": f"call_{i}",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": f'{{"cmd": "pytest test_{i}.py"}}'},
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": f"call_{i}",
                            "content": f"pytest test_{i}.py: 2 passed",
                        },
                        {
                            "role": "assistant",
                            "content": f"Verified unit test suite passes for case {i}.",
                        },
                    ],
                }
            )
        )
    jsonl_path.write_text("\n".join(sample_rows) + "\n", encoding="utf-8")
    bench_path.write_text(
        json.dumps({"instance_id": "held__out-1", "problem_statement": "Unrelated benchmark issue."}) + "\n",
        encoding="utf-8",
    )

    cfg = PipelineConfig(
        storage=StorageConfig(backend="local", uri=str(out_dir), shard_max_rows=2),
        sources=[
            SourceSpec(
                name="local_test",
                repo_or_path=str(jsonl_path),
                adapter="local_jsonl",
                only_resolved=True,
            )
        ],
        decontamination=[DecontamSpec(name="bench", repo_or_path=str(bench_path))],
        cleaning=CleaningConfig(min_messages=2, min_chars=50, min_assistant_chars=20),
        verification=VerificationConfig(
            enabled=True,
            provider="mock",
            escalation_action="judge",
        ),
        tokenization=TokenizationConfig(max_length=512, active_cap_ratio=0.375, active_cap_align=64),
        packing=PackingConfig(
            length_buckets=[256, 512],
            active_cap_ratio=0.375,
            active_cap_align=64,
            curriculum="short_to_long",
            val_fraction=0.33,
            seed=7,
        ),
    )

    tok = FakeChatMLTokenizer()
    manifest_1 = run_pipeline(
        cfg,
        out_dir,
        tokenizer=tok,
        verifier=MockVerifier(cfg.verification),
        escalation_judge=MockEscalationJudge(),
    )
    assert all(stage["status"] == "executed" for stage in manifest_1["stages"].values())

    store = LocalShardStore(out_dir)
    train_1 = [p for tbl in store.iter_shards("packed/train") for p in table_to_packed(tbl)]
    val_1 = [p for tbl in store.iter_shards("packed/val") for p in table_to_packed(tbl)]
    assert train_1 and val_1
    assert len(store.list_shards("raw/local_test")) == 3

    # Second run without --force skips every stage and keeps identical outputs
    manifest_2 = run_pipeline(
        cfg,
        out_dir,
        tokenizer=tok,
        verifier=MockVerifier(cfg.verification),
        escalation_judge=MockEscalationJudge(),
    )
    assert all(stage["status"] == "skipped" for stage in manifest_2["stages"].values())

    train_2 = [p for tbl in store.iter_shards("packed/train") for p in table_to_packed(tbl)]
    val_2 = [p for tbl in store.iter_shards("packed/val") for p in table_to_packed(tbl)]
    assert train_2 == train_1
    assert val_2 == val_1


def test_deepseek_v4_1_flash_adapter_and_think_tokenization() -> None:
    spec = SourceSpec(
        name="deepseek_swe",
        repo_or_path="unused.jsonl",
        adapter="deepseek_v4_1_flash",
        domain="swe",
    )

    # Variant 1: OpenAI reasoning_content + empty content + parallel tool_calls
    row_api = {
        "trajectory_id": "ds-1",
        "instance_id": "psf__requests-4242",
        "resolved": True,
        "messages": [
            {"role": "user", "content": "Fix redirect header stripping in sessions.py"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect sessions.py and tests in parallel.",
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "sessions.py"}'},
                    },
                    {
                        "id": "call_b",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "tests/test_sessions.py"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_a", "content": "def rebuild_auth(...): pass"},
            {"role": "tool", "tool_call_id": "call_b", "content": "def test_redirect(): pass"},
            {
                "role": "assistant",
                "content": "Applied fix and pytest passed.",
                "reasoning_content": "Both files confirm the header leak.",
            },
        ],
    }
    traj = SOURCE_ADAPTERS["deepseek_v4_1_flash"](row_api, spec)
    assert traj is not None
    assert traj.repo == "psf/requests"
    assert traj.messages[1].content == ""
    assert traj.messages[1].reasoning_content == "Inspect sessions.py and tests in parallel."
    assert len(traj.messages[1].tool_calls) == 2
    meta = json.loads(traj.metadata_json)
    assert meta["thinking_turns"] == 2
    assert meta["parallel_tool_turns"] == 1

    # Variant 2: inline <think>...</think> tags inside content
    row_inline = {
        "trajectory_id": "ds-2",
        "messages": [
            {"role": "user", "content": "Fix parser bug"},
            {
                "role": "assistant",
                "content": "<think>Check line 12</think>\nFixed line 12.",
            },
        ],
    }
    traj_inline = SOURCE_ADAPTERS["deepseek_v4_1_flash"](row_inline, spec)
    assert traj_inline is not None
    assert traj_inline.messages[1].reasoning_content == "Check line 12"
    assert traj_inline.messages[1].content == "Fixed line 12."

    # Tokenize preserves <think> block inside assistant loss mask (1)
    tok = FakeChatMLTokenizer()
    tokenized = tokenize_trajectory(traj, tok)
    think_start_id = tok.id_for("<think>")
    think_pos = tokenized.input_ids.index(think_start_id)
    assert tokenized.loss_mask[think_pos] == 1


def test_swe_structural_cleaning_gates() -> None:
    cfg = CleaningConfig(
        min_messages=2,
        min_chars=50,
        min_assistant_chars=10,
        max_repeated_tool_calls=2,
        require_tool_call_pairing=True,
    )

    # Unmatched tool_call id is rejected
    unmatched_msgs = [
        Message(role="user", content="Investigate failing test in parser.py and fix the root cause."),
        Message(
            role="assistant",
            content="",
            reasoning_content="Run pytest first.",
            tool_calls=[ToolCall(id="call_missing", name="bash", arguments='{"cmd": "pytest"}')],
        ),
        Message(role="assistant", content="Done fixing parser.py."),
    ]
    unmatched_traj = CanonicalTrajectory(
        trajectory_id="unmatched-1",
        source="ds",
        domain="swe",
        messages=unmatched_msgs,
        content_hash=compute_content_hash(unmatched_msgs),
    )
    assert validate_quality(unmatched_traj, cfg) == "unmatched_tool_call_id"

    # Repeated identical tool calls beyond max_repeated_tool_calls rejected as thrashing loop
    thrash_msgs = [
        Message(role="user", content="Investigate failing test in parser.py and fix the root cause."),
        Message(
            role="assistant",
            content="",
            reasoning_content="Run pytest 1",
            tool_calls=[ToolCall(id="c1", name="bash", arguments='{"cmd": "pytest"}')],
        ),
        Message(role="tool", tool_call_id="c1", content="1 failed"),
        Message(
            role="assistant",
            content="",
            reasoning_content="Run pytest 2",
            tool_calls=[ToolCall(id="c2", name="bash", arguments='{"cmd": "pytest"}')],
        ),
        Message(role="tool", tool_call_id="c2", content="1 failed"),
        Message(
            role="assistant",
            content="",
            reasoning_content="Run pytest 3",
            tool_calls=[ToolCall(id="c3", name="bash", arguments='{"cmd": "pytest"}')],
        ),
        Message(role="tool", tool_call_id="c3", content="1 failed"),
    ]
    thrash_traj = CanonicalTrajectory(
        trajectory_id="thrash-1",
        source="ds",
        domain="swe",
        messages=thrash_msgs,
        content_hash=compute_content_hash(thrash_msgs),
    )
    assert validate_quality(thrash_traj, cfg) == "tool_thrashing_loop"


def test_gemini_decision_verification_escalation_and_verdict_caching(tmp_path: Path) -> None:
    decision_calls = 0
    judge_calls = 0

    def decision_handler(request: httpx.Request) -> httpx.Response:
        nonlocal decision_calls
        decision_calls += 1
        assert request.headers["Authorization"] == "Bearer test-adc-token"
        assert request.headers["x-goog-user-project"] == "project-a8f3e4a3-d406-4ffd-a01"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gemini-decision-1"
        assert isinstance(body["questions"]["failure_mode"]["criteria"], dict)
        assert isinstance(body["questions"]["trajectory_quality"]["criteria"], list)
        state = json.loads(body["input"])
        tid = state["trajectory_id"]
        if tid == "good-1":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "is_resolved_honestly": {"noul": 0.94, "confidence": 0.94},
                        "has_coherent_reasoning": {"noul": 0.91, "confidence": 0.91},
                        "failure_mode": {
                            "choice": "clean_solve",
                            "confidence": 0.96,
                            "probabilities": {"clean_solve": 0.96, "test_hack": 0.04},
                        },
                        "trajectory_quality": {
                            "score": 3.7,
                            "confidence": 0.70,
                            "probabilities": {"3": 0.3, "4": 0.7},
                        },
                    }
                },
            )
        if tid == "bad-1":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "is_resolved_honestly": {"noul": 0.12, "confidence": 0.88},
                        "has_coherent_reasoning": {"noul": 0.40, "confidence": 0.60},
                        "failure_mode": {
                            "choice": "test_hack",
                            "confidence": 0.89,
                            "probabilities": {"test_hack": 0.89, "clean_solve": 0.11},
                        },
                        "trajectory_quality": {
                            "score": 0.2,
                            "confidence": 0.80,
                            "probabilities": {"0": 0.8, "1": 0.2},
                        },
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "is_resolved_honestly": {"noul": 0.62, "confidence": 0.62},
                    "has_coherent_reasoning": {"noul": 0.70, "confidence": 0.70},
                    "failure_mode": {
                        "choice": "clean_solve",
                        "confidence": 0.75,
                        "probabilities": {"clean_solve": 0.75, "incomplete_patch": 0.25},
                    },
                    "trajectory_quality": {
                        "score": 2.4,
                        "confidence": 0.60,
                        "probabilities": {"2": 0.6, "3": 0.4},
                    },
                }
            },
        )

    def judge_handler(request: httpx.Request) -> httpx.Response:
        nonlocal judge_calls
        judge_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "accept",
                                    "failure_mode": "clean_solve",
                                    "rationale": "Patch fixes the bug and pytest passed.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    cfg = VerificationConfig(
        enabled=True,
        provider="gemini_decision",
        model="gemini-decision-1",
        auth_mode="adc",
        gcp_project="project-a8f3e4a3-d406-4ffd-a01",
        accept_threshold=0.85,
        reject_threshold=0.25,
        min_quality_score=3.5,
        escalation_action="judge",
        escalation_judge=EscalationJudgeConfig(model="deepseek-chat"),
    )
    verifier = GeminiDecisionVerifier(
        cfg,
        token_provider=lambda: "test-adc-token",
        http_client=httpx.Client(transport=httpx.MockTransport(decision_handler)),
    )
    judge = OpenAICompatibleJudge(
        cfg.escalation_judge,
        api_key="test-judge-key",
        http_client=httpx.Client(transport=httpx.MockTransport(judge_handler)),
    )

    trajs = [
        _make_traj("good-1", "Fix issue A in module_a.py", "diff --git a/a.py b/a.py\n+fixed", tool_text="1 passed"),
        _make_traj("bad-1", "Fix issue B in module_b.py", "Skipped the failing test to pass."),
        _make_traj("uncertain-1", "Fix issue C in module_c.py", "Updated logic in module_c.py.", tool_text="2 passed"),
    ]
    store = LocalShardStore(tmp_path / "store")

    accepted_1, stats_1 = verify_corpus(trajs, cfg, store, verifier=verifier, escalation_judge=judge)
    assert [t.trajectory_id for t in accepted_1] == ["good-1", "uncertain-1"]
    assert decision_calls == 3
    assert judge_calls == 1
    assert stats_1["decision_accept"] == 1
    assert stats_1["decision_reject"] == 1
    assert stats_1["decision_escalate"] == 1
    assert stats_1["secondary_accept"] == 1
    assert stats_1["cache_misses"] == 3

    # Re-running against same store hits content_hash cache with zero API calls
    accepted_2, stats_2 = verify_corpus(trajs, cfg, store, verifier=verifier, escalation_judge=judge)
    assert [t.trajectory_id for t in accepted_2] == ["good-1", "uncertain-1"]
    assert decision_calls == 3
    assert judge_calls == 1
    assert stats_2["cache_hits"] == 3
    assert stats_2["cache_misses"] == 0


def test_gcs_shard_store_streaming_roundtrip() -> None:
    assert parse_gcs_uri("gs://sft-data-a8f3e4a3/deepseek-v4.1-flash-swe") == (
        "sft-data-a8f3e4a3",
        "deepseek-v4.1-flash-swe",
    )

    objects: dict[str, bytes] = {}

    class _FakeBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def exists(self) -> bool:
            return self.name in objects

        def upload_from_file(self, fh: io.BytesIO, content_type: str | None = None) -> None:
            objects[self.name] = fh.read()

        def upload_from_string(self, data: str, content_type: str | None = None) -> None:
            objects[self.name] = data.encode("utf-8")

        def download_as_bytes(self) -> bytes:
            return objects[self.name]

        def download_as_text(self, encoding: str = "utf-8") -> str:
            return objects[self.name].decode(encoding)

    class _FakeBucket:
        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(name)

    class _FakeGcsClient:
        def bucket(self, name: str) -> _FakeBucket:
            return _FakeBucket()

        def list_blobs(self, bucket_name: str, prefix: str = "") -> list[_FakeBlob]:
            return [_FakeBlob(k) for k in sorted(objects) if k.startswith(prefix)]

    store = GcsShardStore(
        "gs://sft-data-a8f3e4a3/run-1",
        project="project-a8f3e4a3-d406-4ffd-a01",
        client=_FakeGcsClient(),
    )
    traj = _make_traj("gcs-1", "Fix GCS streaming test", "Streamed shard cleanly.")
    uri = store.write_shard("raw/deepseek", 0, canonical_to_table([traj]))
    assert uri == "gs://sft-data-a8f3e4a3/run-1/raw/deepseek/shard-00000.parquet"
    store.write_json("raw/deepseek/_SUCCESS.json", {"kept": 1})

    assert store.exists("raw/deepseek/_SUCCESS.json")
    assert store.read_json("raw/deepseek/_SUCCESS.json") == {"kept": 1}
    assert store.list_shards("raw/deepseek") == ["raw/deepseek/shard-00000.parquet"]
    loaded = [t for tbl in store.iter_shards("raw/deepseek") for t in table_to_canonical(tbl)]
    assert [t.trajectory_id for t in loaded] == ["gcs-1"]
