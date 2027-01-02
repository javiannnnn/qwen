"""Localhost D3.js live monitoring server for SFT and GSPO metrics.

Supports either local JSONL files or live polling from a Cloud TPU VM via gcloud SSH.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from training.monitor import load_jsonl_rows, summarize_metrics

HTML_PATH = Path(__file__).with_name("live_monitor.html")


def _parse_jsonl_text(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _pull_remote_metrics(
    *,
    tpu_name: str,
    zone: str,
    account: str,
    project: str,
    remote_sft_path: str,
    remote_gspo_path: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    remote_cmd = (
        f"echo '__SFT__'; cat {remote_sft_path} 2>/dev/null || true; "
        f"echo '__GSPO__'; cat {remote_gspo_path} 2>/dev/null || true"
    )
    cmd = [
        shutil.which("gcloud") or "gcloud",
        "compute",
        "tpus",
        "tpu-vm",
        "ssh",
        tpu_name,
        f"--zone={zone}",
        f"--account={account}",
        f"--project={project}",
        f"--command={remote_cmd}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return [], [], err[-1] if err else f"gcloud exit {proc.returncode}"

    raw = proc.stdout or ""
    if "__SFT__" not in raw:
        return [], [], None
    _, rest = raw.split("__SFT__", 1)
    if "__GSPO__" in rest:
        sft_raw, gspo_raw = rest.split("__GSPO__", 1)
    else:
        sft_raw, gspo_raw = rest, ""
    return _parse_jsonl_text(sft_raw), _parse_jsonl_text(gspo_raw), None


class MetricsStore:
    """Thread-safe snapshot of the latest SFT and GSPO metric series."""

    def __init__(self, source: str) -> None:
        self._lock = threading.Lock()
        self._source = source
        self._sft_rows: list[dict[str, Any]] = []
        self._gspo_rows: list[dict[str, Any]] = []
        self._error: str | None = None
        self._last_updated: str = ""

    def update(
        self,
        sft_rows: list[dict[str, Any]],
        gspo_rows: list[dict[str, Any]],
        error: str | None = None,
    ) -> None:
        with self._lock:
            if sft_rows or not error:
                self._sft_rows = sft_rows
            if gspo_rows or not error:
                self._gspo_rows = gspo_rows
            self._error = error
            self._last_updated = datetime.now().strftime("%H:%M:%S")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            sft = list(self._sft_rows)
            gspo = list(self._gspo_rows)
            return {
                "source": self._source,
                "sft_rows": sft,
                "gspo_rows": gspo,
                "summary": summarize_metrics(sft, gspo),
                "error": self._error,
                "last_updated": self._last_updated,
            }


def _make_handler(store: MetricsStore, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/metrics":
                body = json.dumps(store.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live D3.js training monitor on localhost.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--sft-metrics", type=Path, default=None)
    parser.add_argument("--gspo-metrics", type=Path, default=None)
    parser.add_argument("--tpu-name", default=None)
    parser.add_argument("--zone", default="asia-northeast1-b")
    parser.add_argument("--account", default="javiancloud2@gmail.com")
    parser.add_argument("--project", default="project-5c69ada8-d962-4a34-bbe")
    parser.add_argument("--remote-sft", default="~/llm-project/runs/sft_v6e_8_sft/sft_metrics.jsonl")
    parser.add_argument("--remote-gspo", default="~/llm-project/runs/gspo/gspo_metrics.jsonl")
    args = parser.parse_args(argv)

    source = f"TPU {args.tpu_name} ({args.zone})" if args.tpu_name else "Local JSONL"
    store = MetricsStore(source=source)
    html_bytes = HTML_PATH.read_bytes()

    def _poll_loop() -> None:
        while True:
            try:
                if args.tpu_name:
                    sft, gspo, err = _pull_remote_metrics(
                        tpu_name=args.tpu_name,
                        zone=args.zone,
                        account=args.account,
                        project=args.project,
                        remote_sft_path=args.remote_sft,
                        remote_gspo_path=args.remote_gspo,
                    )
                    store.update(sft, gspo, err)
                else:
                    sft = load_jsonl_rows(args.sft_metrics)
                    gspo = load_jsonl_rows(args.gspo_metrics)
                    store.update(sft, gspo, None)
            except Exception as exc:
                store.update([], [], str(exc))
            time.sleep(max(args.poll_interval, 2.0))

    thread = threading.Thread(target=_poll_loop, daemon=True)
    thread.start()

    server = ThreadingHTTPServer((args.host, args.port), _make_handler(store, html_bytes))
    print(f"Live monitor running at http://{args.host}:{args.port} ({source})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
