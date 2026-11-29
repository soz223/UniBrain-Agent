"""Train full architecture comparators from a pinned source and fold directory."""

import json
import faulthandler
import os
import signal
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unibrain_agent.replacement_training import parser, train
from unibrain_agent.worker_lifecycle import GPUUnavailable, GPU_WAIT_EXIT


if __name__ == "__main__":
    args = parser().parse_args()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    trace_seconds = int(os.environ.get("UNIBRAIN_TRACE_SECONDS", "0"))
    if trace_seconds > 0:
        faulthandler.dump_traceback_later(trace_seconds, repeat=True)
    try:
        result = train(args)
        print(json.dumps({"status": result["status"], "steps": result.get("steps"), "report": str(args.output / "report.json")}))
    except GPUUnavailable as error:
        print(json.dumps({"event": "worker_exit", "pid": os.getpid(), "attempt_id": os.environ.get("UNIBRAIN_WORKER_ATTEMPT"), "status": "waiting_for_gpu",
                          "phase": "gpu_preflight", "training_started": False, "error": str(error)}), flush=True)
        raise SystemExit(GPU_WAIT_EXIT)
    except Exception as error:
        traceback.print_exc()
        print(json.dumps({"event": "worker_exit", "pid": os.getpid(), "attempt_id": os.environ.get("UNIBRAIN_WORKER_ATTEMPT"),
                          "status": "failed", "error": str(error)}), flush=True)
        raise SystemExit(1)
    finally:
        if trace_seconds > 0:
            faulthandler.cancel_dump_traceback_later()
