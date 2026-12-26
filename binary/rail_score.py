"""External scorer. Combine already-committed tracking decisions with the answer key."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from echo_summary import signs

HERE = Path(__file__).resolve().parent
MODES = ['sound','muted','stereo','decoy','moved','quiet','swapped','flat','grouped','groupmute']


@dataclass
class Guess:
    move: int
    grid: str
    rights: int
    ep: int
    reset: int
    margin: int
    proposed: int
    path: list


def read_trace(file):
    trace = {}
    for line in file.open():
        g, p, mode, *rest = line.split()
        key = int(g), int(p), mode
        assert key not in trace
        if mode == 'taps':
            trace[key] = list(map(int,rest))
        elif mode == 'pixels':
            trace[key] = rest[1]
        else:
            assert len(rest) == 15 and len(rest[1]) == 64
            trace[key] = Guess(int(rest[0]), rest[1], *map(int,rest[2:7]), list(map(int,rest[7:])))
    return trace


def ground(games):
    # After each action record the visible grid and the rule state needed
    # for the next legal decision. Never supply this stream to the observer.
    script = """
    const fs=require('node:fs'),R=require('./board_rules.js');
    const key=JSON.parse(fs.readFileSync(0,'utf8'));
    process.stdout.write(JSON.stringify(key.map(({gap,moves})=>{
      let p=R.start();
      return moves.map((m,j)=>{
        p=R.play(p,m);
        const b=Array.from(p.b,x=>String.fromCharCode(71+x)).join('');
        return [b,p.rights,p.ep,j===gap+7?R.legal(p):null];
      });
    })));
    """
    return json.loads(subprocess.check_output(['node','-e',script],cwd=HERE,input=json.dumps(games).encode()))


def match(x, ref):
    return x.grid == ref[0] and x.rights == ref[1] and x.ep == ref[2]


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1 << 20),b''):
            h.update(block)
    return h.hexdigest()


def evaluate(folder, out):
    games = json.loads((out/'games.json').read_bytes())
    answers = ground(games)
    full, gap = (read_trace(folder/(x+'.trace')) for x in ['full','gap'])
    n = len(games)
    totals = {m:Counter() for m in ['seen','vision','pixels']}
    stages = {m:[Counter() for _ in range(12)] for m in MODES}
    entries = []
    baseline = Counter()
    expected = [0,0]
    for i,(g,ref) in enumerate(zip(games,answers,strict=True)):
        actions, start = g['moves'],g['gap']
        record = {'id':g['id'],'full':{},'gap':{}}
        expected[0] += len(actions)*3
        expected[1] += start + 12*len(MODES) + 8
        for mode, c in totals.items():
            exact = correct = 0
            for ply,(m,r) in enumerate(zip(actions,ref,strict=True),1):
                x = full[i,ply,mode]
                b = x if mode=='pixels' else x.grid
                covered = (ply-1+i)%4==0
                c['n'] += 1
                c['obscured'] += covered
                c['boards'] += b==r[0]
                c['obscuredBoards'] += covered and b==r[0]
                exact += b==r[0]
                if mode!='pixels':
                    correct += x.move==m
                    c['moves'] += x.move==m
                    c['obscuredMoves'] += covered and x.move==m
                    c['resets'] += x.reset
            record['full'][mode] = [exact,correct]
            c['perfectBoards'] += exact==len(actions)
            if mode!='pixels':
                c['perfectMoves'] += correct==len(actions)
        before = gap[i,start,'seen']
        baseline['prefixGrid'] += before.grid==ref[start-1][0]
        baseline['prefixState'] += match(before,ref[start-1])
        truth = actions[start:start+8]
        for j in range(8):
            src,dst,src2,dst2 = gap[i,start+j+1,'taps']
            a,b = truth[j]&63,(truth[j]>>6)&63
            for name,u,v in [('spatial',src,dst),('stereo',src2,dst2)]:
                baseline[name+'Lift'] += u==a
                baseline[name+'Land'] += v==b
                baseline[name+'Both'] += (u,v)==(a,b)
        for mode in MODES:
            bits = [0]*7
            online = []
            for j in range(12):
                ply = start+j+1
                x = gap[i,ply,mode]
                r = ref[ply-1]
                c = stages[mode][j]
                width = min(8,j+1)
                assert all(m==0 for m in x.path[width:])
                if j<8:
                    assert x.path[j]==x.move and not x.reset
                    online.append(x.move)
                flags = [x.move==actions[ply-1],x.grid==r[0],match(x,r),
                         x.path[:width]==truth[:width],online==truth[:width],bool(x.reset),
                         x.path[:width]!=online]
                for idx,(label,flag) in enumerate(zip(
                        ['move','grid','state','path','online','reset','revised'],flags,strict=True)):
                    c[label] += flag
                    bits[idx] |= int(flag)<<j
                if j==7:
                    c['legalNext'] += x.proposed in r[3]
                    c['proposed'] += x.proposed!=0
                    c['tiedFirst'] += x.margin==0
            record['gap'][mode] = bits
        entries.append(record)
    assert [len(full), len(gap)] == expected
    def diff(a,b):
        return signs(((r['gap'][a][3]>>7)&1)-((r['gap'][b][3]>>7)&1) for r in entries)
    summary = dict(games=n, whole=totals, localization=baseline, stages=stages,
                   paired={k:diff('sound',k) for k in MODES if k!='sound'},
                   sightVsBoth=signs(x['full']['seen'][1]-x['full']['vision'][1] for x in entries),
                   hashes={p.name:digest(p) for p in [out/'games.json',out/'sensors.txt',out/'choice.txt',
                          HERE.parent/'results/spectrum/echo/model.json',folder/'full.trace',folder/'gap.trace',
                          folder/'full.bin',folder/'gap.bin']})
    (out/'scores.json').write_text(json.dumps(summary,separators=(',',':'))+'\n')
    (out/'trials.json').write_text(json.dumps(entries,separators=(',',':'))+'\n')
    print('Whole games',totals,'contact estimates',baseline)
    for name, stages in stages.items():
        print(name,'each prefix',[c['path'] for c in stages], '8th step',dict(stages[7]))
    print('Paired by game',summary['paired'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    evaluate(args.folder,args.out)
