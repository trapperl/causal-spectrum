"""Audit the frozen observations, turn-by-turn evidence and an ambiguous promotion."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from rail_score import MODES, digest
from rail_rig import audio, camera, grids
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent/'results/spectrum/rail'


def evidence(out, games, scores):
    items = json.loads((out/'trials.json').read_bytes())
    assert len(games) == len(items) == scores['games'] == 256
    for f in ['choice.txt','games.json','sensors.txt','../echo/model.json']:
        assert digest(out/f) == scores['hashes'][Path(f).name]
    for g,t in zip(games,items,strict=True):
        assert g['id']==t['id']
        assert 4<=g['gap']<=len(g['moves'])-12
        assert set(t['gap'])==set(MODES)
    for name,stat in scores['whole'].items():
        assert stat['boards']==sum(t['full'][name][0] for t in items)
        if name!='pixels':
            assert stat['moves']==sum(t['full'][name][1] for t in items)
            assert stat['perfectMoves']==sum(t['full'][name][1]==len(g['moves'])
                                             for g,t in zip(games,items,strict=True))
    for mode in MODES:
        for step in range(12):
            for k,field in enumerate(['move','grid','state','path','online','reset','revised']):
                assert scores['stages'][mode][step][field]==sum((t['gap'][mode][k]>>step)&1 for t in items)
        if mode!='sound':
            pairs=Counter(((t['gap']['sound'][3]>>7)&1)-((t['gap'][mode][3]>>7)&1) for t in items)
            record=scores['paired'][mode]
            assert [record['better'],record['worse'],record['ties']]==[pairs[1],pairs[-1],pairs[0]]
    print('Recounted all sequences, turn estimates and paired outcomes.')


def ambiguity(games):
    # A rook and queen promotion on d8 have exactly the same source and
    # destination. Test that the next capture erases the sole visible cue.
    k=151
    g=games[k]
    seq=g['moves']
    alt=seq.copy()
    i=g['gap']+2
    assert seq[i]>>12==5 and (seq[i]>>6)&63==59
    alt[i]=seq[i]-4096
    # grids() independently checks every action, including the alternative.
    a,b=grids([g,dict(moves=alt)]).reshape(2,len(seq),64)
    assert np.flatnonzero((a!=b).any(axis=1)).tolist()==[i]
    assert a[i,59]==5 and b[i,59]==4
    def recording(m,boards):
        frames=camera.render(boards,71641+2*k)
        pulse=audio.render(m,71642+2*k)
        return b''.join((b'' if 0<=j-g['gap']<8 else image.tobytes())+tap.tobytes()
                        for j,(image,tap) in enumerate(zip(frames,pulse,strict=True)))
    original=recording(seq,a)
    assert original==recording(alt,b)
    print('Verified two legal promotion histories with identical visible pixels and PCM, SHA256',
          sha256(original).hexdigest())


def isolate(exe, out, folder, scores):
    # Stream every game again, physically ending at the eighth hidden sound.
    # Replace the four intervention banks with zeros. The sound arm should
    # still have exactly the same outputs before any returning frame existed.
    for name in ['gap.trace','gap.bin']:
        assert digest(folder/name)==scores['hashes'][name]
    size=camera.SIDE**2
    pcm=audio.SAMPLES*3*2
    with (folder/'gap.bin').open('rb') as source, tempfile.TemporaryFile() as cut:
        n=hidden=0
        while True:
            key=source.read(1)
            if key==b'N':
                assert not n or hidden==8
                hidden=0
                n+=1
                cut.write(key)
            elif key==b'V':
                payload=source.read(size+pcm)
                assert len(payload)==size+pcm
                if not hidden:
                    cut.write(key+payload)
            elif key==b'H':
                assert hidden<8
                packet=source.read(pcm*5)
                assert len(packet)==pcm*5
                cut.write(key+packet[:pcm]+bytes(4*pcm))
                hidden+=1
            else:
                assert key==b'Q' and n==256 and hidden==8 and source.read()==b''
                cut.write(key)
                break
        cut.seek(0)
        result=subprocess.check_output([exe.resolve(),'gap',out.resolve()],stdin=cut,cwd=HERE.parent)
    def answers(lines):
        return [row for row in lines if row.split()[2]==b'sound']
    expected=answers((folder/'gap.trace').read_bytes().splitlines())
    expected=[row for i,row in enumerate(expected) if i%12<8]
    assert len(expected)==2048 and answers(result.splitlines())==expected
    print('All 2,048 hidden decisions matched without returning frames or other audio banks.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--isolate',type=Path,nargs=2,metavar=('EXE','TRACE_FOLDER'))
    args=parser.parse_args()
    games=json.loads((args.out/'games.json').read_bytes())
    scores=json.loads((args.out/'scores.json').read_bytes())
    evidence(args.out,games,scores)
    ambiguity(games)
    if args.isolate:
        isolate(args.isolate[0],args.out,args.isolate[1],scores)
