"""Prepare the third player sample. Produces the rig's private reference tape."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import subprocess
from board_data import records, split
from echo_fresh import players


def reserve(source):
    with source.open(encoding='utf-8-sig') as stream:
        old = list(records(islice(stream, 123000)))
        later = list(records(islice(stream, 34000)))
    excluded = set().union(*(players(t) for t, _ in old))
    ids = {t['Site'].split('/')[-1] for t, _ in old}
    sequences = {' '.join(m[:-1]) for _, m in old}
    eligible = ((t, m) for t, m in later if players(t).isdisjoint(excluded)
                and t['Site'].split('/')[-1] not in ids and ' '.join(m[:-1]) not in sequences)
    groups, counts = split(eligible)
    assert len(groups['test']) == 256 and counts['players']['test'] == 512, counts
    return groups['test']


def prepare(games, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    # Only the external recording stage has access to the human record.
    proc = subprocess.run(['node', '-e', """
      const R=require('./board_rules.js'), read=require('node:fs').readFileSync;
      const records=JSON.parse(read(0,'utf8')).map(({id,san},index)=>{
        let p=R.start();
        const moves=san.split(' ').map(s=>{
          const m=R.parse(p,s);
          p=R.play(p,m);
          return m;
        });
        // At least four visible actions before and after the missing eight.
        const gap=4+((37*index+11)%Math.min(32,moves.length-15));
        if(gap<4 || gap+12>moves.length) throw Error('invalid gap');
        return {id,gap,moves};
      });
      process.stdout.write(JSON.stringify(records)+'\\n');
    """], cwd=Path(__file__).resolve().parent, input=json.dumps(games).encode(),
        check=True, stdout=subprocess.PIPE)
    target.write_bytes(proc.stdout)
    print(len(games), 'games,', sum(len(g['san'].split()) for g in games),
          'actions, reference SHA256', sha256(proc.stdout).hexdigest())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--development', action='store_true', help='take prepared dev JSON')
    args = parser.parse_args()
    prepare(json.loads(args.source.read_bytes()) if args.development else reserve(args.source),
            args.target)
