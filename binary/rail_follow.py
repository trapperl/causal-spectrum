"""Run the frozen observer on one sequence of numbered grayscale PNGs and PCM WAVs.

Use 'example' once to export a session. 'watch' receives only the sensor
directory and learned memories. It also works on a prefix cut during a gap.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import wave
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT/'results/spectrum/rail'


def example(path, index):
    from rail_rig import grids, camera, audio
    path.mkdir(parents=True,exist_ok=False)
    game = json.loads((SAVED/'games.json').read_bytes())[index]
    gap = game['gap']
    frames = camera.render(grids([game]), 71641+2*index)
    sounds = audio.render(game['moves'],71642+2*index)
    for i in range(gap+12):
        base = path/f'{i+1:04d}'
        if not gap<=i<gap+8:
            Image.fromarray(frames[i]).save(base.with_suffix('.png'))
        with wave.open(str(base.with_suffix('.wav')),'wb') as stream:
            stream.setparams((3,2,24000,4096,'NONE','NONE'))
            stream.writeframes(sounds[i].T.tobytes())
    print('Wrote',gap+12,'observations. Camera off for turns',gap+1,'through',gap+8)


def packets(path):
    batch = bytearray(b'N')
    hidden = returned = 0
    files = sorted(path.glob('*.wav'))
    if not files:
        raise ValueError('Expected numbered WAVs')
    for i,source in enumerate(files,1):
        if source.stem!=f'{i:04d}':
            raise ValueError('Use consecutive files from 0001.wav')
        with wave.open(str(source),'rb') as stream:
            if stream.getparams()[:4]!=(3,2,24000,4096):
                raise ValueError('Use three-channel 24 kHz 16-bit PCM with 4096 samples per move')
            raw=stream.readframes(4096)
            pcm=np.frombuffer(raw,dtype='<i2').reshape(4096,3).T.tobytes()
        image=source.with_suffix('.png')
        if image.exists():
            if hidden:
                returned+=1
                if hidden!=8 or returned>4:
                    raise ValueError('Use a single eight-turn gap with up to four return frames')
            with Image.open(image) as frame:
                if frame.size!=(192,192) or frame.mode!='L':
                    raise ValueError('Use 192 by 192 grayscale PNG')
                batch.extend(b'V'+frame.tobytes()+pcm)
        else:
            hidden+=1
            if hidden>8 or returned:
                raise ValueError('Use one gap of at most eight missing images')
            # The additional comparison banks carry no information.
            batch.extend(b'H'+pcm+bytes(len(pcm)*4))
    batch.extend(b'Q')
    return batch


def watch(exe,path,mode):
    data=packets(path)
    result=subprocess.check_output([exe.resolve(),'gap',SAVED],cwd=ROOT,input=data)
    def name(m):
        def sq(i):
            return 'abcdefgh'[i&7]+'12345678'[(i>>3)&7]
        return sq(m)+sq(m>>6)+('','','n','b','r','q')[m>>12] if m else '?'
    for line in result.decode('ascii').splitlines():
        _,ply,arm,move,grid,*fields=line.split()
        if arm in ('seen',mode):
            path=[name(int(v)) for v in fields[5:] if int(v)]
            yield dict(turn=int(ply),move=name(int(move)),hiddenSequence=path,
                       board=[ord(v)-71 for v in grid],visualReset=bool(int(fields[2])))


if __name__=='__main__':
    parser=ArgumentParser()
    commands=parser.add_subparsers(dest='task',required=True)
    export=commands.add_parser('example')
    export.add_argument('directory',type=Path)
    export.add_argument('--index',type=int,choices=range(256),metavar='0..255',default=9)
    run=commands.add_parser('watch')
    run.add_argument('exe',type=Path)
    run.add_argument('directory',type=Path)
    run.add_argument('--mode',choices=['sound','grouped','muted','stereo','flat'],default='sound')
    args=parser.parse_args()
    if args.task=='example':
        example(args.directory,args.index)
    else:
        for observation in watch(args.exe,args.directory,args.mode):
            print(json.dumps(observation,separators=(',',':')))
