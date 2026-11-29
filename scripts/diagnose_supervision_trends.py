"""Screen saved validation aggregates without evaluating a model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unibrain_agent.supervision_trends import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    paths = [path for path in (args.report, args.reference) if path]
    if args.output and (args.output.exists() or any(path.resolve().parent in args.output.resolve().parents for path in paths)):
        parser.error('Use a new diagnostic output outside the source run directories')
    raw = [path.read_bytes() for path in paths]
    records = [json.loads(value) for value in raw]
    result = analyze(records[0], records[1] if len(records) == 2 else None, args.window)
    result['supervision_trends']['input_report_sha256'] = [hashlib.sha256(value).hexdigest() for value in raw]
    output = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
