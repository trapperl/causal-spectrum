"""Rebuild the first world's 013 replay for any published block, using only NumPy.

From the project root run
    python binary/record_diagnosis.py --block 0 --out runs/diagnosis.html

Open that file in a browser. Block indices are zero-based in the CLI.
"""
import argparse
import json
from pathlib import Path
import re

import diagnose_experiment as ex
import diagnose_verify as verify


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results' / '013-diagnosis'
MARKER = '<script type="application/json" id="tape">'


def compare(report, record, index):
    sizes = verify.denominators(record)
    if (ex.fingerprint(record['core']) != report['block_digests'][index]
            or sizes != report['block_denominators'][index]
            or any(100*abs(x-y) > d for x, y, d in
                   zip(record['scores'], report['block_scores'][index], sizes))):
        raise ValueError('CPU reconstruction outside the published tolerances')
    if index == 0:
        saved = verify._read(RESULTS / 'model.json')
        if ex.fingerprint(saved) != report['model_digest']:
            raise ValueError('Saved model digest mismatch')
        verify.model_difference(saved, record['model'])


def player(tape, index):
    page = (HERE / 'diagnosis-lab.html').read_text(encoding='utf-8')
    head, script = page.split(MARKER)
    badge = f'013 · CPU replay · Block {index + 1} of 32'
    head = re.sub(r'(<span class="badge">)013 · [^<]+', r'\g<1>' + badge, head, count=1)
    data = json.dumps(tape, separators=(',', ':'), allow_nan=False)
    return head + MARKER + data + '</script>' + script.split('</script>', 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block', type=int, choices=range(32), default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output file')
    report = verify._read(RESULTS / 'summary.json')
    count, n, base = verify._validate(report)
    if count != 32:
        parser.error('Expected a complete 4090 run')
    tape = {}
    record, _ = ex.block(base+args.block*verify.STRIDE, n, trace=tape)
    compare(report, record, args.block)
    content = player(tape, args.block)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        stream.write(content)
    print(args.out)


if __name__ == '__main__':
    main()
