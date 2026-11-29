"""Identify resource waits before a worker changes training state."""

import json
from pathlib import Path


GPU_WAIT_EXIT = 75


class GPUUnavailable(RuntimeError):
    pass


def training_signature(folder):
    paths = [Path(folder) / name for name in ("report.json", "updates.jsonl", "health.json", "last.pt")]
    return [(path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None for path in paths]


def worker_exit(log, offset, attempt_id):
    with Path(log).open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(offset, stream.tell() - 65536))
        lines = stream.read().decode("utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("attempt_id") == attempt_id and record.get("event") == "worker_exit":
            return record
    return {}


def resource_wait(code, record, before, after):
    return (code == GPU_WAIT_EXIT and record.get("status") == "waiting_for_gpu"
            and record.get("phase") == "gpu_preflight" and record.get("training_started") is False
            and before == after)
