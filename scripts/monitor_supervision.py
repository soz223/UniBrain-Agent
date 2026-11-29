"""Continuously review saved validation metrics with deterministic advisory rules."""

import argparse
import json
from pathlib import Path
import signal
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unibrain_agent.supervision_monitor import boundaries, observe, output_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 30 or args.window < 2:
        parser.error('Interval must be at least 30 seconds and window at least two epochs')
    campaign, output, root = boundaries(args.campaign, args.output, args.root)
    stopping = threading.Event()
    for name in ('SIGTERM', 'SIGINT'):
        signal.signal(getattr(signal, name), lambda *unused: stopping.set())
    with output_lock(output):
        while not stopping.is_set():
            result = observe(campaign, output, root, args.window)
            print(json.dumps(result, allow_nan=False), flush=True)
            if args.once:
                break
            stopping.wait(args.interval)


if __name__ == '__main__':
    main()
