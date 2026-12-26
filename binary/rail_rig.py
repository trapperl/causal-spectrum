"""External film studio. No call to the chess rules from the observer."""
from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import numpy as np
import rail_camera as camera
import rail_sound as audio

CAL = 512
PAIRS = 8192
LENGTH = 8


def fitfile(rows, target):
    # Start with a calibration card and its mirror. All other training
    # examples are unlabeled pairs of camera images and a short sound.
    initial = np.array([4,2,3,5,6,3,2,4]+[1]*8+[0]*32+[-1]*8+[-4,-2,-3,-5,-6,-3,-2,-4], np.int8)
    cards = np.stack((initial,initial.reshape(8,8)[:,::-1].reshape(64)))
    with rows.open() as source, target.open('wb') as file:
        camera.render(cards[np.arange(CAL)%2], 1711).tofile(file)
        for chunk in range(PAIRS//128):
            items = [next(source).split() for _ in range(128)]
            boards = np.array([r[4:132] for r in items],np.int8).reshape(-1,64)
            moves = [int(r[3]) for r in items]
            frames = camera.render(boards, 1800+chunk)
            sounds = audio.render(moves, 2010+chunk)
            for i, sound in enumerate(sounds):
                file.write(frames[2*i:2*i+2].tobytes())
                file.write(sound.tobytes())


def grids(key):
    raw = subprocess.run(['node', '-e', """
        const R=require('./board_rules.js'), fs=require('node:fs');
        for(const {moves} of JSON.parse(fs.readFileSync(0,'utf8'))){
          let p=R.start();
          for(const m of moves) {
            if(!R.legal(p).includes(m)) throw Error('bad recording');
            p=R.play(p,m);
            process.stdout.write(Buffer.from(p.b.buffer));
          }
        }
        """], cwd=Path(__file__).resolve().parent, input=json.dumps(key).encode(),
        stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.int8).reshape(-1,64)


def film(key, target, seed):
    target.mkdir(parents=True, exist_ok=True)
    truth = grids(key)
    start = 0
    for k, game in enumerate(key):
        moves, gap = game['moves'], game['gap']
        n = len(moves)
        boards = truth[start:start+n]
        start += n
        clear = camera.render(boards, seed+2*k)
        occluded = (np.arange(n)+k)%4 == 0
        partial = camera.render(boards, seed+2*k, obstruct=occluded)
        sound = audio.render(moves, seed+2*k+1)
        blocked = slice(gap, gap+LENGTH)
        # Decoy and shifted arrays replay the same impulses and variations.
        decoy = audio.render(moves, seed+2*k+1, decoy=True)[blocked]
        moved = audio.render(moves, seed+2*k+1, shifted=True)[blocked]
        quiet = audio.render(moves, seed+2*k+1, quiet=True)[blocked]
        np.savez(target/f'{k}.npz', clear=clear, partial=partial, sound=sound,
                 decoy=decoy, moved=moved, quiet=quiet, gap=gap)
    assert start == len(truth)


def stream(folder, target, full):
    paths = sorted(folder.glob('*.npz'), key=lambda f: int(f.stem))
    with target.open('wb') as out:
        for i, path in enumerate(paths):
            out.write(b'N')
            with np.load(path) as tape:
                gap, sound = int(tape['gap']), tape['sound']
                if full:
                    for img, pulse in zip(tape['partial'], sound, strict=True):
                        out.write(b'V'+img.tobytes()+pulse.tobytes())
                    continue
                frames, fake, moved, quiet = (tape[k] for k in ['clear','decoy','moved','quiet'])
                with np.load(paths[(i+1)%len(paths)]) as other:
                    t = int(other['gap'])
                    donor = other['sound'][t:t+LENGTH]
                for j in range(gap+LENGTH+4):
                    x = j-gap
                    if 0 <= x < LENGTH:
                        # A hidden packet contains real, decoy, shifted, quiet-lift
                        # and swapped PCM. No image, action list, move or board.
                        out.write(b'H')
                        for bank in [sound[gap:], fake, moved, quiet, donor]:
                            out.write(bank[x].tobytes())
                    else:
                        out.write(b'V'+frames[j].tobytes()+sound[j].tobytes())
        out.write(b'Q')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('mode',choices=['fit','film','full','gap'])
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    parser.add_argument('--seed',type=int,default=71641)
    args = parser.parse_args()
    if args.mode == 'fit':
        fitfile(args.source,args.target)
    elif args.mode == 'film':
        film(json.loads(args.source.read_bytes()),args.target,args.seed)
    else:
        stream(args.source,args.target,args.mode=='full')
