"""Package the recorded stereo trials in one portable HTML file."""
from argparse import ArgumentParser
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent/'results/spectrum/listen'


def validate(book):
    """Catch mismatched recordings instead of presenting a false comparison."""
    real, decoy, copy = book['runs']
    if [r['kind'] for r in book['runs']] != ['real', 'decoy', 'copy']:
        raise ValueError('Expected the recorded shove, decoy and exact copy')
    for run in book['runs']:
        if any(run[k] != real[k] for k in ('mass', 'mics', 'speaker', 'striker', 'start', 'hit')):
            raise ValueError('The three recordings must use the same setup and timing')
        if not (160 <= run['start'] <= run['hit'] < run['start']+20 <= 360):
            raise ValueError('Knock outside the blackout')
        if len(run['pcm']) != 2 or any(len(channel) != 160 or
                                       any(not isinstance(s, int) or not -128 <= s <= 127
                                           for s in channel) for channel in run['pcm']):
            raise ValueError('Expected 20 ms of signed 8-bit stereo')
        for arm in ('adaptive', 'frozen'):
            trial = run[arm]
            if not (run['hit'] < len(trial['trace']) <= 361 and
                    all(len(row) == 5 for row in trial['trace']) and
                    (not trial['held'] or len(trial['trace']) == 361)):
                raise ValueError('Unexpected trace length or columns')
    if copy['pcm'] != real['pcm'] or decoy['pcm'] == real['pcm']:
        raise ValueError('The copy alone must match the original knock')


def build(source=OUT):
    book = json.loads((source/'replay.json').read_bytes())
    validate(book)
    scores = json.loads((source/'scores.json').read_bytes())
    if (book['scores'] != {k: row['summary'] for k, row in scores['rows'].items()} or
            book['retained'] != scores['original']['probe']['summary']['hits'] or
            book['n'] != len(scores['rigs'])*scores['per']):
        raise ValueError('Scores and recordings disagree')
    book['carry'] = scores['original']['carry']['summary']['hits']
    book['original_n'] = len(scores['original']['probe']['reason'])
    book['setups'] = len(scores['rigs'])
    data = json.dumps(book, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    page = (HERE/'listen_lab.html.in').read_text(encoding='utf-8')
    before, panel = page.split('<!-- PANEL -->')
    panel, after = panel.split('<!-- END PANEL -->')
    pair = ''.join(panel.replace('@id', key).replace('@name', name)
                   for key, name in [('adaptive', 'Adaptive'), ('frozen', 'Frozen ear')])
    return (before + pair + after).replace('/* DATA */', data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--source', type=Path, default=OUT)
    args = parser.parse_args()
    args.html.write_text(build(args.source), encoding='utf-8')
