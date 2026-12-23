"""Rebuild the 012 player from the first world of a selected block on CPU.

    python binary/record_glider.py --block 0 --out runs/flight.html
    python binary/record_glider.py --development --out runs/discovery.html

Open the output directly in a browser. The tape is recorded after training
and evaluation. Quantization to 8-bit pixels is only for display.
"""
import argparse
import base64
import json
from pathlib import Path
import re

import numpy as np

import glide_experiment as experiment
import glide_verify as verify


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results' / '012-visual-glider'
MARKER = '<script type="application/json" id="tape">'


def record(index):
    if index is None:
        model = verify._read(HERE / 'glide-results' / 'model.json')
        base, n = 1398100, 64
    else:
        report = verify._read(RESULTS / 'summary.json')
        count, n, start = verify._validate(report)
        if count != 32 or index not in range(count):
            raise ValueError('Expected a 4090 block from 0 to 31')
        base = start + verify.STRIDE * index
        model = verify._read(RESULTS / 'model.json')
        if experiment.fingerprint(model) != report['model_digest']:
            raise ValueError('Exported model digest mismatch')

    tape = {}
    result, _ = experiment.block(base, n, trace=tape)
    if index in (None, 0):
        verify.model_difference(model, result['model'])
    if index is not None:
        sizes = verify.denominators(result)
        if (experiment.fingerprint(result['core']) != report['block_digests'][index]
                or sizes != report['block_denominators'][index]
                or any(100 * abs(x-y) > d for x, y, d in
                       zip(result['scores'], report['block_scores'][index], sizes))):
            raise ValueError('CPU reconstruction outside the published tolerances')
    return tape


def picture(image):
    pixels = np.rint(image * 255).astype(np.uint8)
    return base64.b64encode(pixels.tobytes()).decode('ascii')


def player(tape, index):
    data = dict(actions=tape['actions'].tolist(), goal=tape['goal'].tolist(),
                change=tape['change'], discovery=list(map(picture, tape['discovery'])),
                runs={k: [dict(row, image=picture(row['image'])) for row in rows]
                      for k, rows in tape['runs'].items()})
    page = (HERE / 'glide-lab.html').read_text(encoding='utf-8')
    head, script = page.split(MARKER)
    label = ('CPU development replay' if index is None else
             f'CPU replay · 4090 block {index + 1} of 32')
    head = re.sub(r'(<span class="badge">012 · )[^<]+', r'\g<1>' + label, head, count=1)
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    return head + MARKER + payload + '</script>' + script.split('</script>', 1)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--block', type=int, choices=range(32), help='Zero-based index')
    source.add_argument('--development', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output file')
    page = player(record(args.block), args.block)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        stream.write(page)
    print(args.out)


if __name__ == '__main__':
    main()
