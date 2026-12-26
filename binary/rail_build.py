"""Assemble recordings and actual inference snapshots into an offline replay."""
from argparse import ArgumentParser
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image

from rail_rig import grids, camera, audio
from rail_score import digest, read_trace

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent/'results/spectrum/rail'
EXCERPTS = [
    (9, '01 · A second thought', 'Watch the fourth hidden move. A later sound changes the model’s mind while the camera is still off.'),
    (0, '02 · Eight in a row', 'Try three microphones, then switch to muted at the same step. Only the blackout changes.'),
    (21, '03 · The camera returns', 'Pause after the eighth hidden move. Step forward once and watch the model reconsider the last piece it heard.'),
    (26, '04 · A crowded square', 'Three pieces land on the same square in succession. Compare the two- and three-microphone estimates.'),
    (151, '05 · An impossible call', 'The third hidden move is a promotion. Compare the two selectors, then reveal what the camera missed.'),
]
SETUPS = dict(sound='Three mics', stereo='Two mics', muted='Muted', quiet='Silent lift',
              decoy='Extra knock', moved='Moved mics', grouped='Three · grouped')


def uci(m):
    def square(j):
        return 'abcdefgh'[j&7] + '12345678'[(j>>3)&7]
    if not m:
        return '?'
    return square(m)+square(m>>6)+('', '', 'n', 'b', 'r', 'q')[m>>12]


def snapshot(folder,out):
    scores = json.loads((out/'scores.json').read_bytes())
    source = folder/'gap.trace'
    assert digest(source)==scores['hashes'][source.name]
    table = read_trace(source)
    games = json.loads((out/'games.json').read_bytes())
    clips = []
    for k,_,_ in EXCERPTS:
        g=games[k]
        start=g['gap']
        frames=[]
        for ply in range(start-1,start+11):
            count=max(0,min(8,ply-start))
            traces={}
            for mode in SETUPS:
                x=table[k,ply,mode if count else 'seen']
                traces[mode]=dict(move=uci(x.move),grid=x.grid,path=list(map(uci,x.path[:count])))
            frames.append(traces)
        clips.append(dict(index=k,id=g['id'],frames=frames))
    (out/'clips.json').write_text(json.dumps(clips,separators=(',',':'))+'\n')


def png(image):
    f=BytesIO()
    Image.fromarray(image).save(f,format='PNG')
    return 'data:image/png;base64,'+b64encode(f.getvalue()).decode('ascii')


def wav(pcm,stereo):
    # Send a stereo monitor mix to the listener. Model inputs are unmixed.
    if stereo:
        pair=pcm[:2]
    else:
        pair=(pcm[:2].astype(np.int32)*2+pcm[2])//3
    f=BytesIO()
    with wave.open(f,'wb') as stream:
        stream.setparams((2,2,audio.RATE,audio.SAMPLES,'NONE','NONE'))
        stream.writeframes(pair.T.astype('<i2').tobytes())
    return 'data:audio/wav;base64,'+b64encode(f.getvalue()).decode('ascii')


def build(out):
    scores=json.loads((out/'scores.json').read_bytes())
    games=json.loads((out/'games.json').read_bytes())
    clips=json.loads((out/'clips.json').read_bytes())
    assert digest(out/'games.json')==scores['hashes']['games.json']
    trials=[]
    for clip,(k,title,note) in zip(clips,EXCERPTS,strict=True):
        g=games[k]
        assert clip['index']==k and g['id']==clip['id']
        seq=g['moves']
        positions=grids([g])
        images=camera.render(positions,71641+2*k)
        fx={kind:audio.render(seq,71642+2*k,**({} if kind=='sound' else
            {('shifted' if kind=='moved' else kind):True})) for kind in ('sound','quiet','decoy','moved')}
        frames=[]
        for j,traces in enumerate(clip['frames']):
            n=g['gap']+j-2
            hidden=2<=j<10
            for mode,t in traces.items():
                t['board']=[ord(ch)-71 for ch in t.pop('grid')]
                bank=mode if hidden and mode in fx else 'sound'
                t['audio']=None if hidden and mode=='muted' else wav(fx[bank][n],hidden and mode=='stereo')
            frames.append(dict(ply=n+1,hidden=hidden,truth=positions[n].tolist(),image=png(images[n]),
                               move=uci(seq[n]),traces=traces))
        trials.append(dict(title=title,note=note,frames=frames))
    rows=[dict(key=m,label=label,correct=scores['stages'][m][7]['path'],total=scores['games'])
          for m,label in SETUPS.items()]
    book=json.dumps(dict(trials=trials,modes=rows,gap=8),separators=(',',':'),ensure_ascii=False)
    template=(HERE/'rail_lab.html.in').read_text()
    assert template.count('/* DATA */')==1
    return template.replace('/* DATA */',book.replace('<',r'\u003c'))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('html',type=Path)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('--save-clips',type=Path,help='extract replay paths from a verified gap.trace')
    args=parser.parse_args()
    if args.save_clips:
        snapshot(args.save_clips,args.out)
    args.html.write_text(build(args.out),encoding='utf8')
