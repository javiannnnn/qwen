"""Authoritative Pydantic v2 domain models, PyArrow schemas, and atomic I/O."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
import yaml
from pydantic import BaseModel, Field, model_validator

Role = Literal["system", "user", "assistant", "tool"]
VerdictDecision = Literal["accept", "reject", "escalate"]
FailureMode = Literal[
    "clean_solve",
    "test_hack",
    "thrashing_loop",
    "hallucinated_tool",
    "incomplete_patch",
    "unrelated_edit",
]


class ToolCall(BaseModel):
    """Structured tool invocation inside an assistant message."""

    id: str = ""
    name: str
    arguments: str


class Message(BaseModel):
    """Single conversational turn in canonical trajectory format."""

    role: Role
    content: str
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


def compute_content_hash(messages: list[Message]) -> str:
    """Compute xxh3_128 hex digest over normalized messages."""
    payload = json.dumps(
        [m.model_dump() for m in messages],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return xxhash.xxh3_128_hexdigest(payload.encode("utf-8"))


class CanonicalTrajectory(BaseModel):
    """Normalized multi-turn trajectory independent of upstream source schema."""

    trajectory_id: str
    source: str
    domain: str
    repo: str | None = None
    instance_id: str | None = None
    messages: list[Message]
    resolved: bool | None = None
    content_hash: str
    metadata_json: str = "{}"


class TrajectoryDigest(BaseModel):
    """Bounded structured summary extracted from a multi-turn SWE trace for verification."""

    trajectory_id: str
    content_hash: str
    domain: str
    problem_statement: str
    num_turns: int
    tool_sequence: list[str] = Field(default_factory=list)
    repeated_command_count: int = 0
    final_diff: str = ""
    last_test_output: str = ""
    assistant_summary: str = ""


class VerificationVerdict(BaseModel):
    """Typed quality verdict produced by Jev and optional secondary escalation judge."""

    trajectory_id: str
    content_hash: str
    decision: VerdictDecision
    final_decision: Literal["accept", "reject"]
    p_resolved_honestly: float
    p_coherent: float
    failure_mode: FailureMode
    quality_score: float
    verifier_model: str
    escalated: bool = False
    secondary_model: str | None = None
    secondary_rationale: str | None = None

    @model_validator(mode="after")
    def _validate_probabilities(self) -> VerificationVerdict:
        for field_name in ("p_resolved_honestly", "p_coherent"):
            val = getattr(self, field_name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} ({val}) must be in [0.0, 1.0]")
        return self


class TokenizedTrajectory(BaseModel):
    """Tokenized trajectory with exact assistant-only loss mask."""

    trajectory_id: str
    source: str
    domain: str
    repo: str | None = None
    instance_id: str | None = None
    input_ids: list[int]
    loss_mask: list[int]
    total_tokens: int
    active_tokens: int

    @model_validator(mode="after")
    def _validate_lengths_and_mask(self) -> TokenizedTrajectory:
        if len(self.input_ids) != len(self.loss_mask):
            raise ValueError(
                f"input_ids ({len(self.input_ids)}) and loss_mask ({len(self.loss_mask)}) length mismatch"
            )
        if self.total_tokens != len(self.input_ids):
            raise ValueError(
                f"total_tokens ({self.total_tokens}) != len(input_ids) ({len(self.input_ids)})"
            )
        if any(m not in (0, 1) for m in self.loss_mask):
            raise ValueError("loss_mask entries must be 0 or 1")
        expected_active = sum(self.loss_mask)
        if self.active_tokens != expected_active:
            raise ValueError(
                f"active_tokens ({self.active_tokens}) != sum(loss_mask) ({expected_active})"
            )
        return self


class PackedSequence(BaseModel):
    """Fixed-bucket packed sequence with segment_ids and reset position_ids."""

    pack_id: str
    split: Literal["train", "val"]
    bucket_size: int
    input_ids: list[int]
    labels: list[int]
    loss_mask: list[int]
    segment_ids: list[int]
    position_ids: list[int]
    total_real_tokens: int
    active_tokens: int
    num_docs: int
    doc_ids: list[str]

    @model_validator(mode="after")
    def _validate_pack_invariants(self) -> PackedSequence:
        for name in ("input_ids", "labels", "loss_mask", "segment_ids", "position_ids"):
            arr = getattr(self, name)
            if len(arr) != self.bucket_size:
                raise ValueError(f"{name} length ({len(arr)}) != bucket_size ({self.bucket_size})")
        if self.active_tokens != sum(self.loss_mask):
            raise ValueError("active_tokens != sum(loss_mask)")
        if self.num_docs != len(self.doc_ids):
            raise ValueError("num_docs != len(doc_ids)")
        return self


class SourceSpec(BaseModel):
    """Configuration for a single trajectory data source."""

    name: str
    repo_or_path: str
    split: str = "train"
    adapter: str
    domain: str = "swe"
    only_resolved: bool = True
    max_samples: int | None = None


class DecontamSpec(BaseModel):
    """Configuration for a held-out benchmark reference set."""

    name: str
    repo_or_path: str
    split: str = "test"
    id_column: str = "instance_id"
    text_column: str = "problem_statement"


class CleaningConfig(BaseModel):
    """Thresholds and parameters for cleaning, deduplication, and decontamination."""

    min_messages: int = 2
    min_chars: int = 100
    min_assistant_chars: int = 20
    repetition_ngram_size: int = 8
    repetition_max_ratio: float = 0.45
    minhash_threshold: float = 0.85
    minhash_num_perm: int = 128
    minhash_shingle_size: int = 5
    decontam_ngram_size: int = 13
    max_repeated_tool_calls: int = 4
    require_tool_call_pairing: bool = True


class StorageConfig(BaseModel):
    """Sharded storage backend configuration (local filesystem or GCS)."""

    backend: Literal["local", "gcs"] = "local"
    uri: str = "data/processed"
    gcp_project: str | None = "project-a8f3e4a3-d406-4ffd-a01"
    shard_max_rows: int = 1000
    shard_max_bytes: int = 134_217_728


class EscalationJudgeConfig(BaseModel):
    """Automatic secondary LLM judge configuration for uncertain decision verdicts."""

    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    timeout_seconds: float = 60.0
    max_tokens: int = 512


class VerificationConfig(BaseModel):
    """Google Gemini Decision model and secondary judge escalation settings."""

    enabled: bool = False
    provider: Literal["gemini_decision", "mock"] = "gemini_decision"
    model: str = "gemini-decision-1"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/decisions"
    auth_mode: Literal["adc", "api_key"] = "adc"
    gcp_project: str | None = "project-a8f3e4a3-d406-4ffd-a01"
    api_key_env: str = "GEMINI_API_KEY"
    accept_threshold: float = 0.85
    reject_threshold: float = 0.25
    min_quality_score: float = 3.5
    batch_size: int = 16
    timeout_seconds: float = 30.0
    escalation_action: Literal["judge", "quarantine", "drop"] = "judge"
    escalation_judge: EscalationJudgeConfig = Field(default_factory=EscalationJudgeConfig)


class TokenizationConfig(BaseModel):
    """Tokenizer and sequence-budget filtering configuration."""

    model_id: str = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
    max_length: int = 131072
    active_cap_ratio: float = 0.375
    active_cap_align: int = 256


class PackingConfig(BaseModel):
    """Cross-bucket active-capped BFD packing configuration."""

    length_buckets: list[int] = Field(default_factory=lambda: [16384, 32768, 65536, 131072])
    active_cap_ratio: float = 0.375
    active_cap_align: int = 256
    curriculum: Literal["short_to_long", "none"] = "short_to_long"
    val_fraction: float = 0.1
    seed: int = 42


class PipelineConfig(BaseModel):
    """Top-level configuration for the end-to-end data pipeline."""

    model_id: str = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
    storage: StorageConfig = Field(default_factory=StorageConfig)
    sources: list[SourceSpec]
    decontamination: list[DecontamSpec] = Field(default_factory=list)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    tokenization: TokenizationConfig = Field(default_factory=TokenizationConfig)
    packing: PackingConfig = Field(default_factory=PackingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """Load and validate pipeline configuration from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


CANONICAL_ARROW_SCHEMA = pa.schema(
    [
        ("trajectory_id", pa.string()),
        ("source", pa.string()),
        ("domain", pa.string()),
        ("repo", pa.string()),
        ("instance_id", pa.string()),
        ("messages_json", pa.large_string()),
        ("resolved", pa.bool_()),
        ("content_hash", pa.string()),
        ("metadata_json", pa.large_string()),
    ]
)

TOKENIZED_ARROW_SCHEMA = pa.schema(
    [
        ("trajectory_id", pa.string()),
        ("source", pa.string()),
        ("domain", pa.string()),
        ("repo", pa.string()),
        ("instance_id", pa.string()),
        ("input_ids", pa.large_list(pa.int32())),
        ("loss_mask", pa.large_list(pa.int8())),
        ("total_tokens", pa.int32()),
        ("active_tokens", pa.int32()),
    ]
)

PACKED_ARROW_SCHEMA = pa.schema(
    [
        ("pack_id", pa.string()),
        ("split", pa.string()),
        ("bucket_size", pa.int32()),
        ("input_ids", pa.large_list(pa.int32())),
        ("labels", pa.large_list(pa.int32())),
        ("loss_mask", pa.large_list(pa.int8())),
        ("segment_ids", pa.large_list(pa.int32())),
        ("position_ids", pa.large_list(pa.int32())),
        ("total_real_tokens", pa.int32()),
        ("active_tokens", pa.int32()),
        ("num_docs", pa.int32()),
        ("doc_ids", pa.list_(pa.string())),
    ]
)

VERDICT_ARROW_SCHEMA = pa.schema(
    [
        ("trajectory_id", pa.string()),
        ("content_hash", pa.string()),
        ("decision", pa.string()),
        ("final_decision", pa.string()),
        ("p_resolved_honestly", pa.float32()),
        ("p_coherent", pa.float32()),
        ("failure_mode", pa.string()),
        ("quality_score", pa.float32()),
        ("verifier_model", pa.string()),
        ("escalated", pa.bool_()),
        ("secondary_model", pa.string()),
        ("secondary_rationale", pa.large_string()),
    ]
)


def write_parquet_atomic(table: pa.Table, path: Path) -> None:
    """Write a PyArrow table to a pid-scoped temp file and atomically replace target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_json_atomic(data: dict[str, Any], path: Path) -> None:
    """Write JSON data to a pid-scoped temp file and atomically replace target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def canonical_to_table(trajs: list[CanonicalTrajectory]) -> pa.Table:
    """Serialize canonical trajectories to a PyArrow table."""
    rows = {
        "trajectory_id": [t.trajectory_id for t in trajs],
        "source": [t.source for t in trajs],
        "domain": [t.domain for t in trajs],
        "repo": [t.repo for t in trajs],
        "instance_id": [t.instance_id for t in trajs],
        "messages_json": [
            json.dumps([m.model_dump() for m in t.messages], ensure_ascii=False)
            for t in trajs
        ],
        "resolved": [t.resolved for t in trajs],
        "content_hash": [t.content_hash for t in trajs],
        "metadata_json": [t.metadata_json for t in trajs],
    }
    return pa.table(rows, schema=CANONICAL_ARROW_SCHEMA)


def table_to_canonical(table: pa.Table) -> list[CanonicalTrajectory]:
    """Deserialize a PyArrow table into CanonicalTrajectory models."""
    out: list[CanonicalTrajectory] = []
    for row in table.to_pylist():
        raw_msgs = json.loads(row["messages_json"])
        messages = [Message.model_validate(m) for m in raw_msgs]
        out.append(
            CanonicalTrajectory(
                trajectory_id=row["trajectory_id"],
                source=row["source"],
                domain=row["domain"],
                repo=row["repo"],
                instance_id=row["instance_id"],
                messages=messages,
                resolved=row["resolved"],
                content_hash=row["content_hash"],
                metadata_json=row["metadata_json"],
            )
        )
    return out


def tokenized_to_table(trajs: list[TokenizedTrajectory]) -> pa.Table:
    """Serialize tokenized trajectories to a PyArrow table."""
    rows = {
        "trajectory_id": [t.trajectory_id for t in trajs],
        "source": [t.source for t in trajs],
        "domain": [t.domain for t in trajs],
        "repo": [t.repo for t in trajs],
        "instance_id": [t.instance_id for t in trajs],
        "input_ids": [t.input_ids for t in trajs],
        "loss_mask": [t.loss_mask for t in trajs],
        "total_tokens": [t.total_tokens for t in trajs],
        "active_tokens": [t.active_tokens for t in trajs],
    }
    return pa.table(rows, schema=TOKENIZED_ARROW_SCHEMA)


def table_to_tokenized(table: pa.Table) -> list[TokenizedTrajectory]:
    """Deserialize a PyArrow table into TokenizedTrajectory models."""
    return [TokenizedTrajectory.model_validate(row) for row in table.to_pylist()]


def packed_to_table(packs: list[PackedSequence]) -> pa.Table:
    """Serialize packed sequences to a PyArrow table."""
    rows = {
        "pack_id": [p.pack_id for p in packs],
        "split": [p.split for p in packs],
        "bucket_size": [p.bucket_size for p in packs],
        "input_ids": [p.input_ids for p in packs],
        "labels": [p.labels for p in packs],
        "loss_mask": [p.loss_mask for p in packs],
        "segment_ids": [p.segment_ids for p in packs],
        "position_ids": [p.position_ids for p in packs],
        "total_real_tokens": [p.total_real_tokens for p in packs],
        "active_tokens": [p.active_tokens for p in packs],
        "num_docs": [p.num_docs for p in packs],
        "doc_ids": [p.doc_ids for p in packs],
    }
    return pa.table(rows, schema=PACKED_ARROW_SCHEMA)


def table_to_packed(table: pa.Table) -> list[PackedSequence]:
    """Deserialize a PyArrow table into PackedSequence models."""
    return [PackedSequence.model_validate(row) for row in table.to_pylist()]


def verdicts_to_table(verdicts: list[VerificationVerdict]) -> pa.Table:
    """Serialize verification verdicts to a PyArrow table."""
    rows = {
        "trajectory_id": [v.trajectory_id for v in verdicts],
        "content_hash": [v.content_hash for v in verdicts],
        "decision": [v.decision for v in verdicts],
        "final_decision": [v.final_decision for v in verdicts],
        "p_resolved_honestly": [v.p_resolved_honestly for v in verdicts],
        "p_coherent": [v.p_coherent for v in verdicts],
        "failure_mode": [v.failure_mode for v in verdicts],
        "quality_score": [v.quality_score for v in verdicts],
        "verifier_model": [v.verifier_model for v in verdicts],
        "escalated": [v.escalated for v in verdicts],
        "secondary_model": [v.secondary_model for v in verdicts],
        "secondary_rationale": [v.secondary_rationale for v in verdicts],
    }
    return pa.table(rows, schema=VERDICT_ARROW_SCHEMA)


def table_to_verdicts(table: pa.Table) -> list[VerificationVerdict]:
    """Deserialize a PyArrow table into VerificationVerdict models."""
    return [VerificationVerdict.model_validate(row) for row in table.to_pylist()]
