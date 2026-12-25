"""Bundle the frozen two-link model, viewer and live simulation into one file."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent/'results/spectrum/av/model.json'


def results(model):
    """Include aggregate test counts only for the exact checkpoint evaluated."""
    path = model.with_name('scores.json')
    if not path.is_file():
        return ''
    book = json.loads(path.read_bytes())
    if book.get('sha256') != sha256(model.read_bytes()).hexdigest():
        return ''
    n, rows = int(book['n']), book['rows']
    gaps = sorted(int(k.split('_')[1]) for k in rows if k.startswith('stereo_'))
    body = []
    for g in gaps:
        title = f'{g/50:g} s' if g else 'On'
        cells = []
        for mode in ('stereo', 'muted', 'quiet'):
            count = int(rows[f'{mode}_{g}']['hits'])
            cells.append(f'<td style="--rate:{count*100/n:.2f}%">{count}</td>')
        body.append(f'<tr><th scope="row">{title}</th>{"".join(cells)}</tr>')
    return f"""<details class="scores" open><summary>How long can the camera stay off?</summary>
<p>Each number counts successful holds out of {n} simulated starts.
The first two columns of results use the same shoves. The last uses background sound with no hit.
These are saved test results, independent of the run above.</p>
<table aria-label="Successful balances by camera setting"><thead>
<tr><th>Camera</th><th>Stereo</th><th>Muted</th><th>No shove</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
<p>A brief knock tells the model about one impact. After that it has to predict the
motion until a new image arrives. Small errors grow quickly near upright.</p></details>"""


def build(model=MODEL):
    data = json.dumps(json.loads(model.read_bytes()), separators=(',', ':'), allow_nan=False)
    template = (HERE/'av_lab.html.in').read_text()
    engine = '\n'.join((HERE/name).read_text() for name in
                       ('bridge_rig.js', 'av_camera.js', 'av_engine.js'))
    page = template.replace('<!-- RESULTS -->', results(model)).replace('/* ENGINE */', engine)
    return page.replace('/* DATA */', data.replace('<', r'\u003c'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--model', type=Path, default=MODEL)
    args = parser.parse_args()
    args.html.write_text(build(args.model))
