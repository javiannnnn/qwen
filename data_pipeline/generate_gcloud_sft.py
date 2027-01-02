"""Deterministic multi-turn gcloud CLI operations trajectory generator ($0, no external LLM API)."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from data_pipeline.schema import (
    CanonicalTrajectory,
    Message,
    ToolCall,
    canonical_to_table,
    compute_content_hash,
    write_json_atomic,
)
from data_pipeline.storage import LocalShardStore, write_sharded_tables

SYSTEM_PROMPT = (
    "You are an expert Google Cloud Platform SRE and CLI engineer. "
    "Use `run_command` to inspect live GCP state with `gcloud --format=json` and `jq`, "
    "diagnose root causes before mutating resources, apply least-privilege changes, "
    "and verify the final state."
)

ScenarioResult = tuple[str, str, list[tuple[str, str, str]], str]

_REGIONS_ZONES = (
    ("us-central1", "us-central1-a", "us-central1-b"),
    ("us-east1", "us-east1-d", "us-east1-c"),
    ("us-west1", "us-west1-b", "us-west1-a"),
    ("europe-west4", "europe-west4-a", "europe-west4-b"),
    ("asia-northeast1", "asia-northeast1-b", "asia-northeast1-c"),
    ("asia-southeast1", "asia-southeast1-b", "asia-southeast1-a"),
)
_ACCELS = ("v6e-8", "v6e-1", "v5e-8", "v5litepod-8", "v4-8")
_RUNTIMES = ("v2-alpha-tpuv6e", "v2-alpha-tpuv5-lite", "tpu-ubuntu2204-base")
_PROJECTS = (
    "ml-ops-train-prod",
    "research-tpu-fleet",
    "infra-staging-902",
    "platform-data-eng",
    "cloud-ml-sandbox-44",
)
_NAMESPACES = ("ml-serving", "data-ingest", "training-ctrl", "prod-api", "batch-jobs")


def _tc(call_id: str, cmd: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        name="run_command",
        arguments=json.dumps({"command": cmd}, ensure_ascii=False),
    )


def _sa(p: dict[str, Any]) -> str:
    return f"{p['sa_short']}@{p['project']}.iam.gserviceaccount.com"


def _scenario_tpu_queued_resources(p: dict[str, Any]) -> ScenarioResult:
    proj, zone, alt_zone = p["project"], p["zone"], p["alt_zone"]
    tpu, qr, accel, runtime = p["tpu"], p["qr"], p["accel"], p["runtime"]
    return (
        "tpu_queued_resources",
        (
            f"Provision a Spot `{accel}` Cloud TPU VM `{tpu}` in `{zone}` (project `{proj}`, runtime `{runtime}`). "
            f"If `{zone}` lacks capacity, inspect queued resources and provision via a queued resource `{qr}` in `{alt_zone}`, "
            f"then verify the node reaches `READY` and `/dev/accel*` or `/dev/vfio*` devices are visible."
        ),
        [
            (
                f"First check whether `{tpu}` already exists in `{zone}` and inspect active TPU nodes and queued resources so we do not collide on names.",
                f"gcloud compute tpus tpu-vm list --project={proj} --zone={zone} --format=json && gcloud compute tpus queued-resources list --project={proj} --zone={zone} --format=json",
                "[]\n[]",
            ),
            (
                f"No conflicting resources exist. Attempt direct Spot creation in `{zone}` with runtime `{runtime}`.",
                f"gcloud compute tpus tpu-vm create {tpu} --project={proj} --zone={zone} --accelerator-type={accel} --version={runtime} --spot --format=json",
                f'ERROR: (gcloud.compute.tpus.tpu-vm.create) RESOURCE_EXHAUSTED: There is no more capacity in the zone "{zone}" for accelerator "{accel}" (spot). Try another zone or use Queued Resources.',
            ),
            (
                f"`{zone}` returned `RESOURCE_EXHAUSTED` for Spot `{accel}`. Per the fallback requirement, submit a Spot queued resource `{qr}` in `{alt_zone}` targeting node `{tpu}`.",
                f"gcloud compute tpus queued-resources create {qr} --project={proj} --zone={alt_zone} --node-id={tpu} --accelerator-type={accel} --runtime-version={runtime} --spot --format=json",
                json.dumps(
                    {
                        "name": f"projects/{proj}/locations/{alt_zone}/queuedResources/{qr}",
                        "state": {"state": "ACTIVE"},
                        "tpu": {"nodeSpec": [{"nodeId": tpu, "node": {"acceleratorType": accel, "runtimeVersion": runtime}}]},
                    },
                    indent=2,
                ),
            ),
            (
                f"Queued resource `{qr}` is ACTIVE. Verify the underlying TPU VM state is `READY` and confirm accelerator devices are attached over SSH.",
                f"gcloud compute tpus tpu-vm describe {tpu} --project={proj} --zone={alt_zone} --format='value(state,health)' && gcloud compute tpus tpu-vm ssh {tpu} --project={proj} --zone={alt_zone} --command='ls -1 /dev/vfio /dev/accel* 2>/dev/null | head -n 10'",
                "READY\tHEALTHY\n/dev/vfio/0\n/dev/vfio/1\n/dev/vfio/2\n/dev/vfio/3",
            ),
        ],
        f"Direct Spot creation in `{zone}` hit `RESOURCE_EXHAUSTED`. Provisioned `{tpu}` via Spot queued resource `{qr}` in `{alt_zone}` and confirmed `READY/HEALTHY` with `/dev/vfio/*` devices visible.",
    )


def _scenario_tpu_health_recovery(p: dict[str, Any]) -> ScenarioResult:
    proj, zone, tpu, bucket = p["project"], p["zone"], p["tpu"], p["bucket"]
    accel, runtime = p["accel"], p["runtime"]
    return (
        "tpu_health_recovery",
        (
            f"Cloud TPU VM `{tpu}` in `{zone}` (project `{proj}`) stopped responding during training. "
            f"Inspect its health, symptoms, and recent serial/TPU events, verify our checkpoints exist in `gs://{bucket}/checkpoints/`, "
            f"and delete + recreate the TPU VM cleanly on `{runtime}`."
        ),
        [
            (
                "Inspect the TPU VM state, health, and symptoms JSON before taking any destructive action.",
                f"gcloud compute tpus tpu-vm describe {tpu} --project={proj} --zone={zone} --format=json | jq '{{state, health, symptoms, acceleratorType, runtimeVersion}}'",
                json.dumps(
                    {
                        "state": "PREEMPTED",
                        "health": "UNHEALTHY_MAINTENANCE",
                        "symptoms": [{"symptomType": "HBM_OUT_OF_MEMORY_OR_HOST_PREEMPT", "details": "Spot VM reclaimed by GCE maintenance"}],
                        "acceleratorType": accel,
                        "runtimeVersion": runtime,
                    },
                    indent=2,
                ),
            ),
            (
                f"Before deleting `{tpu}`, verify checkpoints are safely persisted in `gs://{bucket}/checkpoints/` so no training progress is lost.",
                f"gcloud storage ls -l gs://{bucket}/checkpoints/ | tail -n 5",
                f"  4294967296  2026-12-30T14:20:11Z  gs://{bucket}/checkpoints/step_001200/params.zarr\n  4294967296  2026-12-30T14:45:03Z  gs://{bucket}/checkpoints/step_001400/params.zarr\nTOTAL: 2 objects, 8589934592 bytes (8.00 GiB)",
            ),
            (
                "Checkpoints are intact on GCS. Delete the preempted TPU VM and recreate it cleanly with Spot provisioning.",
                f"gcloud compute tpus tpu-vm delete {tpu} --project={proj} --zone={zone} --quiet && gcloud compute tpus tpu-vm create {tpu} --project={proj} --zone={zone} --accelerator-type={accel} --version={runtime} --spot --format='value(name,state)'",
                f"Deleted tpu [{tpu}].\nprojects/{proj}/locations/{zone}/nodes/{tpu}\tREADY",
            ),
        ],
        f"Confirmed `{tpu}` was `PREEMPTED` (`UNHEALTHY_MAINTENANCE`), verified latest checkpoint `step_001400` in `gs://{bucket}/checkpoints/`, and recreated `{tpu}` in `{zone}` (`READY`).",
    )


def _scenario_gcs_lifecycle_iam(p: dict[str, Any]) -> ScenarioResult:
    proj, region, bucket, days, sa = p["project"], p["region"], p["bucket"], p["days"], _sa(p)
    return (
        "gcs_lifecycle_iam",
        (
            f"Create or harden regional GCS bucket `gs://{bucket}` in `{region}` (project `{proj}`) with Uniform Bucket-Level Access and Public Access Prevention enforced. "
            f"Attach a lifecycle rule deleting objects under `tmp/` after {days} days, and grant `{sa}` least-privilege `roles/storage.objectViewer` on that bucket only."
        ),
        [
            (
                f"Check if `gs://{bucket}` already exists and inspect its current IAM configuration and lifecycle rules.",
                f"gcloud storage buckets describe gs://{bucket} --project={proj} --format=json | jq '{{location, uniform_bucket_level_access, public_access_prevention, lifecycle_config}}'",
                "ERROR: (gcloud.storage.buckets.describe) HTTPError 404: The specified bucket does not exist.",
            ),
            (
                f"Bucket does not exist yet. Create `gs://{bucket}` in `{region}` with `--uniform-bucket-level-access` and `--public-access-prevention`, then apply the `tmp/` {days}-day Delete lifecycle rule.",
                f"gcloud storage buckets create gs://{bucket} --project={proj} --location={region} --uniform-bucket-level-access --public-access-prevention && cat <<'EOF' > /tmp/lifecycle_{bucket}.json\n{{\"rule\": [{{\"action\": {{\"type\": \"Delete\"}}, \"condition\": {{\"age\": {days}, \"matchesPrefix\": [\"tmp/\"]}}}}]}}\nEOF\ngcloud storage buckets update gs://{bucket} --lifecycle-file=/tmp/lifecycle_{bucket}.json",
                f"Creating gs://{bucket}/...\nUpdating gs://{bucket}/...",
            ),
            (
                f"Grant `{sa}` `roles/storage.objectViewer` scoped strictly to `gs://{bucket}` and verify both the bucket security settings and the IAM binding.",
                f"gcloud storage buckets add-iam-policy-binding gs://{bucket} --member='serviceAccount:{sa}' --role='roles/storage.objectViewer' --format=json | jq '.bindings[] | select(.role==\"roles/storage.objectViewer\")' && gcloud storage buckets describe gs://{bucket} --format=json | jq '{{location, public_access_prevention, uniform_bucket_level_access, lifecycle_config}}'",
                json.dumps(
                    {
                        "role": "roles/storage.objectViewer",
                        "members": [f"serviceAccount:{sa}"],
                        "location": region.upper(),
                        "public_access_prevention": "enforced",
                        "uniform_bucket_level_access": True,
                        "lifecycle_config": {"rule": [{"action": {"type": "Delete"}, "condition": {"age": days, "matchesPrefix": ["tmp/"]}}]},
                    },
                    indent=2,
                ),
            ),
        ],
        f"Created `gs://{bucket}` in `{region}` with UBLA + enforced PAP, attached the {days}-day `tmp/` deletion rule, and granted `roles/storage.objectViewer` to `{sa}`.",
    )


def _scenario_gcs_storage_audit(p: dict[str, Any]) -> ScenarioResult:
    proj, bucket, bucket_dst = p["project"], p["bucket"], p["bucket_dst"]
    return (
        "gcs_storage_audit",
        (
            f"Audit storage usage per top-level prefix inside `gs://{bucket}` (project `{proj}`), "
            f"copy only `.parquet` shards under `gs://{bucket}/packed/` to `gs://{bucket_dst}/archive/`, "
            f"and delete leftover scratch files under `gs://{bucket}/tmp/`."
        ),
        [
            (
                f"Summarize disk usage per top-level prefix in `gs://{bucket}` using `gcloud storage du`.",
                f"gcloud storage du --readable-sizes --summarize gs://{bucket}/*",
                f"1.24GiB  gs://{bucket}/packed/\n3.85GiB  gs://{bucket}/tmp/\n412.00MiB  gs://{bucket}/raw/",
            ),
            (
                f"Copy only `.parquet` shards from `gs://{bucket}/packed/` to `gs://{bucket_dst}/archive/` and verify destination object count.",
                f"gcloud storage cp -r 'gs://{bucket}/packed/**/*.parquet' gs://{bucket_dst}/archive/ && gcloud storage ls -r gs://{bucket_dst}/archive/ | wc -l",
                "Copying 20 parquet shards...\n20",
            ),
            (
                f"Remove the 3.85 GiB `tmp/` scratch prefix and re-check bucket usage to confirm storage dropped.",
                f"gcloud storage rm -r gs://{bucket}/tmp/ && gcloud storage du --readable-sizes --summarize gs://{bucket}/*",
                f"Removing objects under gs://{bucket}/tmp/...\n1.24GiB  gs://{bucket}/packed/\n412.00MiB  gs://{bucket}/raw/",
            ),
        ],
        f"Archived 20 `.parquet` shards from `gs://{bucket}/packed/` to `gs://{bucket_dst}/archive/` and reclaimed `3.85 GiB` by removing `gs://{bucket}/tmp/`.",
    )


def _scenario_iam_least_privilege(p: dict[str, Any]) -> ScenarioResult:
    proj, bucket, sa = p["project"], p["bucket"], _sa(p)
    return (
        "iam_least_privilege",
        (
            f"Audit project `{proj}` for service accounts holding `roles/owner` or `roles/editor`. "
            f"If `{sa}` holds `roles/editor`, replace it with bucket-scoped `roles/storage.objectAdmin` on `gs://{bucket}` "
            f"and verify project-level IAM no longer grants editor/owner to `{sa}`."
        ),
        [
            (
                f"Query project IAM policy for `{proj}` and filter bindings for `roles/owner` and `roles/editor` assigned to service accounts.",
                f"gcloud projects get-iam-policy {proj} --format=json | jq '[.bindings[] | select(.role==\"roles/owner\" or .role==\"roles/editor\") | {{role, service_accounts: [.members[] | select(startswith(\"serviceAccount:\"))]}}]'",
                json.dumps([{"role": "roles/editor", "service_accounts": [f"serviceAccount:{sa}"]}], indent=2),
            ),
            (
                f"Grant the scoped replacement role `roles/storage.objectAdmin` on `gs://{bucket}` first so running jobs do not lose access before revoking `roles/editor`.",
                f"gcloud storage buckets add-iam-policy-binding gs://{bucket} --member='serviceAccount:{sa}' --role='roles/storage.objectAdmin' --format='value(bindings.role)'",
                "roles/storage.objectAdmin",
            ),
            (
                f"Now remove `roles/editor` from `{sa}` at the project level and re-run the IAM audit query to verify zero broad roles remain.",
                f"gcloud projects remove-iam-policy-binding {proj} --member='serviceAccount:{sa}' --role='roles/editor' --quiet && gcloud projects get-iam-policy {proj} --format=json | jq '[.bindings[] | select(.role==\"roles/owner\" or .role==\"roles/editor\") | {{role, service_accounts: [.members[] | select(startswith(\"serviceAccount:\"))]}}]'",
                "[]",
            ),
        ],
        f"Scoped `{sa}` to `roles/storage.objectAdmin` on `gs://{bucket}` first, then removed project-wide `roles/editor` from `{proj}` and verified no service accounts hold `owner`/`editor`.",
    )


def _scenario_vpc_firewall_iap(p: dict[str, Any]) -> ScenarioResult:
    proj, tag = p["project"], p["tag"]
    return (
        "vpc_firewall_iap",
        (
            f"Check VPC firewall rules in project `{proj}` for any ingress rule exposing TCP port 22 to `0.0.0.0/0`. "
            f"Create an IAP-only SSH rule (`35.235.240.0/20`) targeting tag `{tag}`, then delete the open rule and verify."
        ),
        [
            (
                "List ingress firewall rules in JSON and filter for `0.0.0.0/0` source ranges allowing TCP 22.",
                f"gcloud compute firewall-rules list --project={proj} --format=json | jq '[.[] | select(.direction==\"INGRESS\" and (.sourceRanges // [] | index(\"0.0.0.0/0\"))) | {{name, network, allowed, targetTags}}]'",
                json.dumps([{"name": "default-allow-ssh-open", "network": "default", "allowed": [{"IPProtocol": "tcp", "ports": ["22"]}], "targetTags": []}], indent=2),
            ),
            (
                f"Create the restricted IAP SSH rule `allow-iap-ssh-{tag}` before deleting `default-allow-ssh-open` so IAP access stays uninterrupted.",
                f"gcloud compute firewall-rules create allow-iap-ssh-{tag} --project={proj} --direction=INGRESS --action=ALLOW --rules=tcp:22 --source-ranges=35.235.240.0/20 --target-tags={tag} --format='value(name,sourceRanges,targetTags)'",
                f"allow-iap-ssh-{tag}\t35.235.240.0/20\t{tag}",
            ),
            (
                "Delete the broad `default-allow-ssh-open` rule and re-verify that no `0.0.0.0/0` SSH ingress rules remain.",
                f"gcloud compute firewall-rules delete default-allow-ssh-open --project={proj} --quiet && gcloud compute firewall-rules list --project={proj} --filter='direction=INGRESS AND sourceRanges:0.0.0.0/0' --format='table(name,allowed,sourceRanges)'",
                "Listed 0 items.",
            ),
        ],
        f"Created IAP-only SSH rule `allow-iap-ssh-{tag}` (`35.235.240.0/20`) and removed `default-allow-ssh-open` from `{proj}`.",
    )


def _scenario_gke_logging_triage(p: dict[str, Any]) -> ScenarioResult:
    proj, region, cluster, ns, deploy = p["project"], p["region"], p["cluster"], p["ns"], p["deploy"]
    return (
        "gke_logging_triage",
        (
            f"Workload `{deploy}` in GKE cluster `{cluster}` (`{region}`, namespace `{ns}`, project `{proj}`) is failing. "
            f"Fetch cluster credentials, read `severity>=ERROR` Cloud Logging entries from the last 30 minutes, "
            f"and inspect node pool autoscaling limits."
        ),
        [
            (
                f"Fetch kubeconfig credentials for `{cluster}` and query Cloud Logging for recent container errors in namespace `{ns}`.",
                f"gcloud container clusters get-credentials {cluster} --region={region} --project={proj} && gcloud logging read 'resource.type=\"k8s_container\" AND resource.labels.cluster_name=\"{cluster}\" AND resource.labels.namespace_name=\"{ns}\" AND severity>=ERROR' --project={proj} --freshness=30m --limit=10 --format=json | jq '[.[] | {{ts: .timestamp, pod: .resource.labels.pod_name, msg: (.textPayload // .jsonPayload.message)}}]'",
                json.dumps(
                    [
                        {"ts": "2026-12-30T15:01:12Z", "pod": f"{deploy}-7d9f8c-xk2m9", "msg": "OOMKilled: container exceeded memory limit 2Gi"},
                        {"ts": "2026-12-30T15:03:44Z", "pod": f"{deploy}-7d9f8c-xk2m9", "msg": "Back-off restarting failed container"},
                    ],
                    indent=2,
                ),
            ),
            (
                "Logs show `OOMKilled` at 2Gi memory limit. Check the cluster node pools' machine types and autoscaling bounds to confirm headroom before raising memory requests.",
                f"gcloud container node-pools list --cluster={cluster} --region={region} --project={proj} --format=json | jq '[.[] | {{name, machineType: .config.machineType, autoscaling}}]'",
                json.dumps([{"name": "default-pool", "machineType": "e2-standard-8", "autoscaling": {"enabled": True, "minNodeCount": 1, "maxNodeCount": 6}}], indent=2),
            ),
            (
                "Patch the deployment memory limit to 4Gi via kubectl and verify rollout status.",
                f"kubectl -n {ns} set resources deployment/{deploy} --limits=memory=4Gi --requests=memory=2Gi && kubectl -n {ns} rollout status deployment/{deploy} --timeout=120s",
                f'deployment.apps/{deploy} resource requirements updated\ndeployment "{deploy}" successfully rolled out',
            ),
        ],
        f"Diagnosed `OOMKilled` (2Gi limit) via Cloud Logging, confirmed `e2-standard-8` autoscaling capacity (1–6 nodes) on `{cluster}`, and rolled out a 4Gi memory limit on `{deploy}`.",
    )


def _scenario_artifact_registry_setup(p: dict[str, Any]) -> ScenarioResult:
    proj, region, repo, sa = p["project"], p["region"], p["repo"], _sa(p)
    return (
        "artifact_registry_setup",
        (
            f"In project `{proj}`, ensure `artifactregistry.googleapis.com` is enabled, create a Docker repository `{repo}` in `{region}`, "
            f"grant `{sa}` `roles/artifactregistry.writer` on that repository, and configure local Docker auth."
        ),
        [
            (
                f"Check whether `artifactregistry.googleapis.com` is currently enabled in `{proj}`.",
                f"gcloud services list --enabled --project={proj} --filter='config.name:artifactregistry.googleapis.com' --format='value(config.name)'",
                "",
            ),
            (
                f"API is not enabled yet. Enable `artifactregistry.googleapis.com` and create the regional Docker repository `{repo}`.",
                f"gcloud services enable artifactregistry.googleapis.com --project={proj} && gcloud artifacts repositories create {repo} --project={proj} --repository-format=docker --location={region} --description='ML training images' --format='value(name,format)'",
                f"Operation finished successfully.\nprojects/{proj}/locations/{region}/repositories/{repo}\tDOCKER",
            ),
            (
                f"Grant `{sa}` repository-scoped `roles/artifactregistry.writer` and configure Docker credential helper for `{region}-docker.pkg.dev`.",
                f"gcloud artifacts repositories add-iam-policy-binding {repo} --project={proj} --location={region} --member='serviceAccount:{sa}' --role='roles/artifactregistry.writer' --quiet && gcloud auth configure-docker {region}-docker.pkg.dev --quiet",
                f"Updated IAM policy for repository [{repo}].\nDocker configuration file updated for {region}-docker.pkg.dev.",
            ),
        ],
        f"Enabled `artifactregistry.googleapis.com`, created Docker repo `{repo}` in `{region}`, bound `roles/artifactregistry.writer` to `{sa}`, and configured Docker auth.",
    )


def _scenario_cloud_run_canary(p: dict[str, Any]) -> ScenarioResult:
    proj, region, svc, secret, sa = p["project"], p["region"], p["svc"], p["secret"], _sa(p)
    return (
        "cloud_run_canary",
        (
            f"Inspect Cloud Run service `{svc}` in `{region}` (project `{proj}`), bind Secret Manager secret `{secret}:latest` as env var `API_KEY`, "
            f"route 10% canary traffic to the new revision while keeping 90% on the current stable revision, and verify the traffic split."
        ),
        [
            (
                f"Describe `{svc}` to identify the current stable revision name and service account.",
                f"gcloud run services describe {svc} --region={region} --project={proj} --format=json | jq '{{latestReadyRevisionName: .status.latestReadyRevisionName, serviceAccount: .spec.template.spec.serviceAccountName, traffic: .status.traffic}}'",
                json.dumps(
                    {
                        "latestReadyRevisionName": f"{svc}-00012-abc",
                        "serviceAccount": sa,
                        "traffic": [{"revisionName": f"{svc}-00012-abc", "percent": 100}],
                    },
                    indent=2,
                ),
            ),
            (
                f"Grant `{sa}` `roles/secretmanager.secretAccessor` on `{secret}` and deploy a new no-traffic revision with `--set-secrets=API_KEY={secret}:latest`.",
                f"gcloud secrets add-iam-policy-binding {secret} --project={proj} --member='serviceAccount:{sa}' --role='roles/secretmanager.secretAccessor' --quiet && gcloud run services update {svc} --region={region} --project={proj} --set-secrets=API_KEY={secret}:latest --no-traffic --format='value(status.latestCreatedRevisionName)'",
                f"{svc}-00013-def",
            ),
            (
                f"Split traffic 90/10 between stable `{svc}-00012-abc` and canary `{svc}-00013-def`, then verify.",
                f"gcloud run services update-traffic {svc} --region={region} --project={proj} --to-revisions={svc}-00012-abc=90,{svc}-00013-def=10 --format=json | jq '.status.traffic'",
                json.dumps([{"revisionName": f"{svc}-00012-abc", "percent": 90}, {"revisionName": f"{svc}-00013-def", "percent": 10}], indent=2),
            ),
        ],
        f"Granted `{sa}` access to `{secret}`, deployed revision `{svc}-00013-def` with `--set-secrets`, and verified the 90/10 canary traffic split on `{svc}`.",
    )


def _scenario_gce_serial_debug(p: dict[str, Any]) -> ScenarioResult:
    proj, zone, vm = p["project"], p["zone"], p["vm"]
    return (
        "gce_serial_debug",
        (
            f"Spot GCE VM `{vm}` in `{zone}` (project `{proj}`) booted but its startup script failed to mount the local NVMe scratch disk. "
            f"Inspect instance metadata and serial port output, fix the startup script, and verify the VM status."
        ),
        [
            (
                "Check VM status, attached local SSDs, and the last 40 lines of serial port 1 output.",
                f"gcloud compute instances describe {vm} --zone={zone} --project={proj} --format=json | jq '{{status, disks: [.disks[] | {{deviceName, type, interface}}]}}' && gcloud compute instances get-serial-port-output {vm} --zone={zone} --project={proj} --port=1 | tail -n 10",
                json.dumps({"status": "RUNNING", "disks": [{"deviceName": vm, "type": "PERSISTENT", "interface": "SCSI"}, {"deviceName": "local-ssd-0", "type": "SCRATCH", "interface": "NVME"}]}, indent=2)
                + "\nstartup-script: mount: /mnt/disks/nvme0: wrong fs type, bad option, bad superblock on /dev/nvme0n1.",
            ),
            (
                "The NVMe scratch disk was mounted without formatting it first (`mkfs.ext4`). Run `mkfs.ext4 -F` if unformatted and mount with `discard,defaults` over IAP SSH.",
                f"gcloud compute ssh {vm} --zone={zone} --project={proj} --tunnel-through-iap --command='sudo mkfs.ext4 -F /dev/nvme0n1 && sudo mkdir -p /mnt/disks/nvme0 && sudo mount -o discard,defaults /dev/nvme0n1 /mnt/disks/nvme0 && df -h /mnt/disks/nvme0'",
                "Filesystem      Size  Used Avail Use% Mounted on\n/dev/nvme0n1    369G   28K  350G   1% /mnt/disks/nvme0",
            ),
        ],
        f"Found unformatted `/dev/nvme0n1` in `{vm}` serial logs, formatted it with `ext4`, and mounted `/mnt/disks/nvme0` (`369G` available) via IAP SSH.",
    )


def _scenario_secret_rotation(p: dict[str, Any]) -> ScenarioResult:
    proj, secret = p["project"], p["secret"]
    return (
        "secret_rotation",
        (
            f"Rotate Secret Manager secret `{secret}` in project `{proj}` by listing enabled versions, "
            f"adding a new version from stdin, verifying the new version is `ENABLED`, and disabling the previous version."
        ),
        [
            (
                f"List existing versions of `{secret}` to identify the currently enabled version number.",
                f"gcloud secrets versions list {secret} --project={proj} --filter='state=ENABLED' --format='table(name,state,createTime)'",
                "NAME  STATE    CREATE_TIME\n2     ENABLED  2026-11-15T09:10:00Z",
            ),
            (
                "Add a new rotated secret version from a generated token without echoing it into shell history, then verify version 3 is ENABLED.",
                f"openssl rand -hex 32 | gcloud secrets versions add {secret} --project={proj} --data-file=- --format='value(name,state)'",
                f"projects/{proj}/secrets/{secret}/versions/3\tENABLED",
            ),
            (
                "Disable superseded version 2 and confirm only version 3 remains ENABLED.",
                f"gcloud secrets versions disable 2 --secret={secret} --project={proj} --quiet && gcloud secrets versions list {secret} --project={proj} --format='table(name,state)'",
                "NAME  STATE\n3     ENABLED\n2     DISABLED\n1     DESTROYED",
            ),
        ],
        f"Rotated `{secret}` in `{proj}` to version `3` (`ENABLED`) and disabled version `2`.",
    )


def _scenario_logging_gcs_sink(p: dict[str, Any]) -> ScenarioResult:
    proj, bucket, sink = p["project"], p["bucket"], p["sink"]
    writer_sa = "service-123456789012@gcp-sa-logging.iam.gserviceaccount.com"
    return (
        "logging_gcs_sink",
        (
            f"Create a Cloud Logging sink `{sink}` in project `{proj}` that exports `severity>=WARNING` logs to `gs://{bucket}`, "
            f"retrieve the sink's `writerIdentity`, and grant it `roles/storage.objectCreator` on `gs://{bucket}`."
        ),
        [
            (
                f"Create the logging sink `{sink}` targeting `storage.googleapis.com/{bucket}` and capture its auto-generated `writerIdentity`.",
                f"gcloud logging sinks create {sink} storage.googleapis.com/{bucket} --project={proj} --log-filter='severity>=WARNING' --format=json | jq '{{name, destination, writerIdentity}}'",
                json.dumps(
                    {
                        "name": sink,
                        "destination": f"storage.googleapis.com/{bucket}",
                        "writerIdentity": f"serviceAccount:{writer_sa}",
                    },
                    indent=2,
                ),
            ),
            (
                f"Grant the sink's `writerIdentity` minimal `roles/storage.objectCreator` permission on `gs://{bucket}` so Cloud Logging can write hourly log objects.",
                f"gcloud storage buckets add-iam-policy-binding gs://{bucket} --member='serviceAccount:{writer_sa}' --role='roles/storage.objectCreator' --format=json | jq '.bindings[] | select(.role==\"roles/storage.objectCreator\")'",
                json.dumps(
                    {
                        "role": "roles/storage.objectCreator",
                        "members": [f"serviceAccount:{writer_sa}"],
                    },
                    indent=2,
                ),
            ),
            (
                "Verify the sink configuration and filter cleanly.",
                f"gcloud logging sinks describe {sink} --project={proj} --format='value(name,destination,filter)'",
                f"{sink}\tstorage.googleapis.com/{bucket}\tseverity>=WARNING",
            ),
        ],
        f"Created logging sink `{sink}` exporting `severity>=WARNING` logs to `gs://{bucket}` and granted its `writerIdentity` `roles/storage.objectCreator`.",
    )


_SCENARIO_BUILDERS: tuple[Callable[[dict[str, Any]], ScenarioResult], ...] = (
    _scenario_tpu_queued_resources,
    _scenario_tpu_health_recovery,
    _scenario_gcs_lifecycle_iam,
    _scenario_gcs_storage_audit,
    _scenario_iam_least_privilege,
    _scenario_vpc_firewall_iap,
    _scenario_gke_logging_triage,
    _scenario_artifact_registry_setup,
    _scenario_cloud_run_canary,
    _scenario_gce_serial_debug,
    _scenario_secret_rotation,
    _scenario_logging_gcs_sink,
)


def _sample_params(i: int, rng: random.Random) -> dict[str, Any]:
    region, zone, alt_zone = _REGIONS_ZONES[i % len(_REGIONS_ZONES)]
    return {
        "project": f"{_PROJECTS[i % len(_PROJECTS)]}-{i % 29:02d}",
        "region": region,
        "zone": zone,
        "alt_zone": alt_zone,
        "tpu": f"tpu-node-{i:04d}",
        "qr": f"qr-node-{i:04d}",
        "accel": _ACCELS[i % len(_ACCELS)],
        "runtime": _RUNTIMES[i % len(_RUNTIMES)],
        "bucket": f"ml-artifacts-{i % 97:02d}-{i % 13}",
        "bucket_dst": f"ml-archive-{i % 53:02d}-{i % 7}",
        "sa_short": f"ops-worker-{i % 41:02d}",
        "cluster": f"gke-cluster-{i % 19:02d}",
        "ns": _NAMESPACES[i % len(_NAMESPACES)],
        "deploy": f"worker-svc-{i % 23:02d}",
        "repo": f"containers-{i % 17:02d}",
        "svc": f"inference-api-{i % 31:02d}",
        "secret": f"service-token-{i % 37:02d}",
        "tag": f"iap-ssh-{i % 19:02d}",
        "vm": f"spot-runner-{i:04d}",
        "days": rng.choice([7, 14, 30, 45, 60, 90]),
        "sink": f"warn-export-{i % 29:02d}",
    }


def _trajectory_from_scenario(i: int, scenario: ScenarioResult) -> CanonicalTrajectory:
    cat, user_prompt, steps, summary = scenario
    messages: list[Message] = [
        Message(role="system", content=SYSTEM_PROMPT),
        Message(role="user", content=user_prompt),
    ]
    for step_idx, (thought, cmd, output) in enumerate(steps, start=1):
        call_id = f"call_{i:04d}_{step_idx}"
        messages.append(
            Message(
                role="assistant",
                content="",
                reasoning_content=thought,
                tool_calls=[_tc(call_id, cmd)],
            )
        )
        messages.append(
            Message(role="tool", content=output, tool_call_id=call_id, name="run_command")
        )
    messages.append(
        Message(
            role="assistant",
            content=summary,
            reasoning_content="All commands succeeded and final state is verified. Provide a concise summary.",
        )
    )
    return CanonicalTrajectory(
        trajectory_id=f"gcloud_mt:{cat}:{i:04d}",
        source="gcloud_multiturn_sft",
        domain="gcloud",
        repo=f"gcp/{cat}",
        instance_id=f"gcloud_mt__{cat}-{i:04d}",
        messages=messages,
        resolved=True,
        content_hash=compute_content_hash(messages),
        metadata_json=json.dumps({"category": cat, "turns": len(steps)}, sort_keys=True),
    )


def generate_trajectories(count: int, seed: int = 2027) -> list[CanonicalTrajectory]:
    rng = random.Random(seed)
    return [
        _trajectory_from_scenario(
            i, _SCENARIO_BUILDERS[i % len(_SCENARIO_BUILDERS)](_sample_params(i, rng))
        )
        for i in range(count)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic multi-turn gcloud SFT Parquet shards.")
    parser.add_argument("--count", type=int, default=2400)
    parser.add_argument("--output-dir", default="data/sft/gcloud_multiturn_sft")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    store = LocalShardStore(args.output_dir)
    trajs = generate_trajectories(args.count, seed=args.seed)
    num_shards = write_sharded_tables(store, "", trajs, canonical_to_table, shard_max_rows=1000)

    stats = {"count": len(trajs), "num_shards": num_shards, "seed": args.seed}
    write_json_atomic(stats, Path(args.output_dir) / "_SUCCESS.json")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
