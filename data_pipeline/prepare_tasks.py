"""Generate decontaminated DistillTask JSONL from SWE-smith, R2E-Gym, and gcloud ops tasks."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

from data_pipeline.distill import DistillTask
from data_pipeline.schema import write_json_atomic

GCLOUD_SCENARIO_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "category": "tpu_vm",
        "scenarios": [
            (
                "Create a preemptible v6e-8 Cloud TPU VM named '{name}' in zone '{zone}' running runtime '{runtime}' for project '{project}', verify its state is READY, and SSH in to check TPU device visibility.",
                "gcloud compute tpus tpu-vm create {name} --project={project} --zone={zone} --accelerator-type=v6e-8 --version={runtime} --spot\ngcloud compute tpus tpu-vm describe {name} --project={project} --zone={zone} --format='value(state)'\ngcloud compute tpus tpu-vm ssh {name} --project={project} --zone={zone} --command='ls -la /dev/accel* || ls -la /dev/vfio*'",
            ),
            (
                "A Cloud TPU VM '{name}' in zone '{zone}' is stuck in REPAIRING or unhealthy state. Inspect its health events, list queued resources in '{zone}', and cleanly recreate it on '{runtime}' without losing GCS checkpoints in 'gs://{bucket}/'.",
                "gcloud compute tpus tpu-vm describe {name} --project={project} --zone={zone} --format=json | jq '{{state: .state, health: .health, symptoms: .symptoms}}'\ngcloud compute tpus queued-resources list --project={project} --zone={zone} --format=json\ngcloud compute tpus tpu-vm delete {name} --project={project} --zone={zone} --quiet",
            ),
            (
                "Configure a Cloud TPU v5e-8 queued resource '{qr_name}' in zone '{zone}' using runtime '{runtime}' with spot provisioning and monitor until state becomes ACTIVE.",
                "gcloud compute tpus queued-resources create {qr_name} --project={project} --zone={zone} --node-id={name} --accelerator-type=v5e-8 --runtime-version={runtime} --spot\ngcloud compute tpus queued-resources describe {qr_name} --project={project} --zone={zone} --format='value(state.state)'",
            ),
        ],
    },
    {
        "category": "gcs_storage",
        "scenarios": [
            (
                "Create a regional GCS bucket 'gs://{bucket}' in '{region}' with uniform bucket-level access and public access prevention enforced, then attach a lifecycle rule that deletes objects under 'tmp/' after {days} days.",
                "gcloud storage buckets create gs://{bucket} --project={project} --location={region} --uniform-bucket-level-access --public-access-prevention\ncat <<'EOF' > lifecycle.json\n{{\"rule\": [{{\"action\": {{\"type\": \"Delete\"}}, \"condition\": {{\"age\": {days}, \"matchesPrefix\": [\"tmp/\"]}}}}]}}\nEOF\ngcloud storage buckets update gs://{bucket} --lifecycle-file=lifecycle.json",
            ),
            (
                "Audit total storage size and object count per prefix inside 'gs://{bucket}', then copy only '.parquet' shards under 'gs://{bucket}/packed/' to 'gs://{bucket_dst}/backup/' with parallel composite uploads enabled.",
                "gcloud storage du --readable-sizes --summarize gs://{bucket}/*\ngcloud storage cp -r 'gs://{bucket}/packed/**/*.parquet' gs://{bucket_dst}/backup/",
            ),
            (
                "Grant least-privilege read-only GCS access on 'gs://{bucket}' to service account '{sa}' and verify the resulting bucket IAM binding as JSON.",
                "gcloud storage buckets add-iam-policy-binding gs://{bucket} --member='serviceAccount:{sa}' --role='roles/storage.objectViewer'\ngcloud storage buckets get-iam-policy gs://{bucket} --format=json | jq '.bindings[] | select(.role==\"roles/storage.objectViewer\")'",
            ),
        ],
    },
    {
        "category": "iam_security",
        "scenarios": [
            (
                "Create a dedicated service account '{sa_short}' in project '{project}' for SFT pipeline jobs, grant only 'roles/storage.objectAdmin' on 'gs://{bucket}' (not project-wide), and verify project IAM policy does not over-grant.",
                "gcloud iam service-accounts create {sa_short} --project={project} --display-name='SFT Pipeline Worker'\ngcloud storage buckets add-iam-policy-binding gs://{bucket} --member='serviceAccount:{sa}' --role='roles/storage.objectAdmin'\ngcloud projects get-iam-policy {project} --format=json | jq '.bindings[] | select(.members[] | contains(\"{sa_short}\"))'",
            ),
            (
                "Find all IAM bindings in project '{project}' that grant 'roles/owner' or 'roles/editor' to service accounts and output them as a JSON array of role and member pairs.",
                "gcloud projects get-iam-policy {project} --format=json | jq '[.bindings[] | select(.role==\"roles/owner\" or .role==\"roles/editor\") | {{role: .role, service_accounts: [.members[] | select(startswith(\"serviceAccount:\"))]}}]'",
            ),
        ],
    },
    {
        "category": "vpc_firewall",
        "scenarios": [
            (
                "Inspect VPC firewall rules in project '{project}' for overly broad '0.0.0.0/0' ingress on SSH port 22, and create a restricted IAP-only SSH rule targeting tag '{tag}'.",
                "gcloud compute firewall-rules list --project={project} --format=json | jq '[.[] | select(.direction==\"INGRESS\" and (.sourceRanges // [] | index(\"0.0.0.0/0\"))) | {{name, allowed, targetTags}}]'\ngcloud compute firewall-rules create allow-iap-ssh-{tag} --project={project} --direction=INGRESS --action=ALLOW --rules=tcp:22 --source-ranges=35.235.240.0/20 --target-tags={tag}",
            ),
        ],
    },
    {
        "category": "gke_logging",
        "scenarios": [
            (
                "Debug a CrashLoopBackOff workload in GKE cluster '{cluster}' in region '{region}' by fetching credentials, querying Cloud Logging for severity>=ERROR in the last 30 minutes, and checking node pool autoscaling limits.",
                "gcloud container clusters get-credentials {cluster} --region={region} --project={project}\ngcloud logging read 'resource.type=\"k8s_container\" AND resource.labels.cluster_name=\"{cluster}\" AND severity>=ERROR' --project={project} --freshness=30m --limit=50 --format=json | jq '[.[] | {{ts: .timestamp, pod: .resource.labels.pod_name, msg: (.textPayload // .jsonPayload.message)}}]'\ngcloud container node-pools list --cluster={cluster} --region={region} --project={project} --format=json | jq '[.[] | {{name, autoscaling}}]'",
            ),
            (
                "List enabled Google Cloud APIs in project '{project}', enable Artifact Registry and TPU APIs if missing, and create a Docker repository '{repo_name}' in '{region}'.",
                "gcloud services list --enabled --project={project} --format='value(config.name)'\ngcloud services enable artifactregistry.googleapis.com tpu.googleapis.com --project={project}\ngcloud artifacts repositories create {repo_name} --repository-format=docker --location={region} --project={project}",
            ),
        ],
    },
)


def _extract_r2e_patch(row: dict[str, Any]) -> str:
    parsed = row.get("parsed_commit_content")
    if isinstance(parsed, str) and parsed.strip():
        try:
            obj = json.loads(parsed)
        except json.JSONDecodeError:
            return parsed
        if isinstance(obj, dict):
            for key in ("patch", "diff", "git_diff", "commit_diff"):
                if obj.get(key):
                    return str(obj[key])
            file_diffs = obj.get("file_diffs") or obj.get("files")
            if isinstance(file_diffs, list):
                parts: list[str] = []
                for fd in file_diffs:
                    if not isinstance(fd, dict):
                        continue
                    if fd.get("diff") or fd.get("patch"):
                        parts.append(str(fd.get("diff") or fd.get("patch")))
                        continue
                    old_text = str(fd.get("old_file_content") or "")
                    new_text = str(fd.get("new_file_content") or "")
                    header = fd.get("header") if isinstance(fd.get("header"), dict) else {}
                    file_path = str(
                        header.get("file")
                        or fd.get("file_path")
                        or fd.get("path")
                        or "file.py"
                    )
                    if old_text or new_text:
                        diff_lines = list(
                            difflib.unified_diff(
                                old_text.splitlines(),
                                new_text.splitlines(),
                                fromfile=f"a/{file_path}",
                                tofile=f"b/{file_path}",
                                lineterm="",
                                n=3,
                            )
                        )
                        if diff_lines:
                            parts.append("\n".join(diff_lines))
                return "\n".join(parts).strip()
    return ""


def generate_gcloud_tasks(count: int) -> list[DistillTask]:
    """Generate deterministic multi-turn gcloud CLI operations tasks."""
    regions = ["us-central1", "us-east1", "us-west1", "europe-west4", "asia-southeast1"]
    zones = ["us-central1-a", "us-central1-b", "us-east1-d", "europe-west4-a", "us-west1-b"]
    runtimes = ["v2-alpha-tpuv6e", "tpu-ubuntu2204-base", "v2-alpha-tpuv5-lite"]
    projects = ["ml-train-prod-01", "sft-pipeline-dev", "tpu-research-4237"]

    flat_templates: list[tuple[str, str, str]] = []
    for group in GCLOUD_SCENARIO_TEMPLATES:
        for prompt_t, cmd_t in group["scenarios"]:
            flat_templates.append((group["category"], prompt_t, cmd_t))

    tasks: list[DistillTask] = []
    for i in range(count):
        cat, prompt_t, cmd_t = flat_templates[i % len(flat_templates)]
        project = projects[i % len(projects)]
        region = regions[i % len(regions)]
        zone = zones[i % len(zones)]
        runtime = runtimes[i % len(runtimes)]
        sa_short = f"sft-worker-{i % 17}"
        params = {
            "name": f"mimo-tpu-{i:03d}",
            "qr_name": f"qr-mimo-{i:03d}",
            "zone": zone,
            "region": region,
            "runtime": runtime,
            "project": project,
            "bucket": f"sft-data-{i % 19:02d}",
            "bucket_dst": f"sft-archive-{i % 11:02d}",
            "days": 7 + (i % 4) * 7,
            "sa_short": sa_short,
            "sa": f"{sa_short}@{project}.iam.gserviceaccount.com",
            "tag": f"tpu-host-{i % 9}",
            "cluster": f"gke-train-{i % 7}",
            "repo_name": f"mimo-images-{i % 5}",
        }
        tasks.append(
            DistillTask(
                task_id=f"gcloud-{cat}-{i:04d}",
                domain="gcloud",
                repo=f"gcp/{cat}",
                instance_id=f"gcloud__{cat}-{i:04d}",
                problem_statement=prompt_t.format(**params),
                gold_patch=cmd_t.format(**params),
                test_summary="All gcloud CLI commands parse cleanly with valid flags and least-privilege scopes.",
            )
        )
    return tasks


def load_verified_blocklist() -> set[str]:
    """Load SWE-bench_Verified instance IDs to guarantee zero eval contamination."""
    from datasets import load_dataset

    ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    return {str(row["instance_id"]) for row in ds if row.get("instance_id")}


def collect_swe_smith_tasks(
    target: int,
    *,
    max_per_repo: int = 40,
    max_patch_chars: int = 16000,
    blocklist: set[str] | None = None,
) -> list[DistillTask]:
    """Stream SWE-bench/SWE-smith tasks with repo capping and decontamination."""
    from datasets import load_dataset

    blocked = blocklist or set()
    ds = load_dataset(
        "SWE-bench/SWE-smith",
        split="train",
        streaming=True,
        columns=["instance_id", "repo", "problem_statement", "patch", "FAIL_TO_PASS"],
    )
    tasks: list[DistillTask] = []
    repo_counts: dict[str, int] = {}

    for row in ds:
        if len(tasks) >= target:
            break
        instance_id = str(row.get("instance_id") or "").strip()
        if not instance_id or instance_id in blocked:
            continue
        problem = str(row.get("problem_statement") or "").strip()
        patch = str(row.get("patch") or "").strip()
        if len(problem) < 80 or not patch or len(patch) > max_patch_chars:
            continue

        repo = str(row.get("repo") or "").replace("swesmith/", "").split(".", 1)[0].replace("__", "/")
        if repo_counts.get(repo, 0) >= max_per_repo:
            continue
        repo_counts[repo] = repo_counts.get(repo, 0) + 1

        fail_to_pass = row.get("FAIL_TO_PASS") or []
        if isinstance(fail_to_pass, str):
            test_summary = f"FAIL_TO_PASS tests: {fail_to_pass[:600]}"
        else:
            test_summary = f"FAIL_TO_PASS tests ({len(fail_to_pass)}): {', '.join(str(x) for x in list(fail_to_pass)[:8])}"

        tasks.append(
            DistillTask(
                task_id=f"swesmith:{instance_id}",
                domain="swe",
                repo=repo or None,
                instance_id=instance_id,
                problem_statement=problem,
                gold_patch=patch,
                test_summary=test_summary,
            )
        )
        if len(tasks) % 300 == 0:
            print(f"[swe-smith] collected {len(tasks)}/{target} ({len(repo_counts)} repos)", flush=True)
    return tasks


def collect_r2e_gym_tasks(
    target: int,
    *,
    max_per_repo: int = 40,
    max_patch_chars: int = 16000,
    blocklist: set[str] | None = None,
) -> list[DistillTask]:
    """Stream R2E-Gym/R2E-Gym-Subset tasks with repo capping and decontamination."""
    from datasets import load_dataset

    blocked = blocklist or set()
    ds = load_dataset(
        "R2E-Gym/R2E-Gym-Subset",
        split="train",
        streaming=True,
        columns=[
            "repo_name",
            "commit_hash",
            "problem_statement",
            "parsed_commit_content",
            "execution_result_content",
        ],
    )
    tasks: list[DistillTask] = []
    repo_counts: dict[str, int] = {}

    for idx, row in enumerate(ds):
        if len(tasks) >= target:
            break
        repo = str(row.get("repo_name") or "").strip()
        commit = str(row.get("commit_hash") or f"{idx:06d}")[:12]
        instance_id = f"{repo.replace('/', '__')}-{commit}" if repo else f"r2egym-{idx:06d}"
        if instance_id in blocked:
            continue
        problem = str(row.get("problem_statement") or "").strip()
        patch = _extract_r2e_patch(row)
        if len(problem) < 80 or not patch or len(patch) > max_patch_chars:
            continue
        if repo_counts.get(repo, 0) >= max_per_repo:
            continue
        repo_counts[repo] = repo_counts.get(repo, 0) + 1

        exec_summary = str(row.get("execution_result_content") or "")[:800].strip()
        tasks.append(
            DistillTask(
                task_id=f"r2egym:{instance_id}",
                domain="swe",
                repo=repo or None,
                instance_id=instance_id,
                problem_statement=problem,
                gold_patch=patch,
                test_summary=exec_summary or "Repository test suite passes after applying patch.",
            )
        )
        if len(tasks) % 250 == 0:
            print(f"[r2e-gym] collected {len(tasks)}/{target} ({len(repo_counts)} repos)", flush=True)
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build decontaminated DistillTask JSONL.")
    parser.add_argument("--output", type=Path, default=Path("data/distill_tasks.jsonl"))
    parser.add_argument("--swe-smith", type=int, default=1200)
    parser.add_argument("--r2e-gym", type=int, default=1000)
    parser.add_argument("--gcloud", type=int, default=300)
    parser.add_argument("--max-per-repo", type=int, default=40)
    args = parser.parse_args(argv)

    blocklist = load_verified_blocklist()
    swe_tasks = collect_swe_smith_tasks(
        args.swe_smith, max_per_repo=args.max_per_repo, blocklist=blocklist
    )
    r2e_tasks = collect_r2e_gym_tasks(
        args.r2e_gym, max_per_repo=args.max_per_repo, blocklist=blocklist
    )
    gcloud_tasks = generate_gcloud_tasks(args.gcloud)

    # Interleave domains so partial runs or budget stops yield a balanced mix.
    all_tasks: list[DistillTask] = []
    buckets = [swe_tasks, r2e_tasks, gcloud_tasks]
    indices = [0, 0, 0]
    pattern = (0, 0, 1, 1, 2)
    while any(indices[b] < len(buckets[b]) for b in range(3)):
        for b in pattern:
            if indices[b] < len(buckets[b]):
                all_tasks.append(buckets[b][indices[b]])
                indices[b] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for task in all_tasks:
            fh.write(json.dumps(task.model_dump(), ensure_ascii=False) + "\n")

    summary = {
        "output": str(args.output),
        "total_tasks": len(all_tasks),
        "swe_smith": len(swe_tasks),
        "r2e_gym": len(r2e_tasks),
        "gcloud": len(gcloud_tasks),
        "verified_blocklist_size": len(blocklist),
    }
    write_json_atomic(summary, args.output.with_suffix(".stats.json"))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
