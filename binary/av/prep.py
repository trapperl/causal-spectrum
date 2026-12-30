"""169 intake: decode AVCaps clips into fixed integer sensor packets (outside the learner).

For each clip: 8 RGB frames of 48x48 at the centres of 8 equal time bins
(ffmpeg area scaling), and 8 one-second mono 8 kHz signed 16-bit PCM windows
centred on the same times (zero padded at the edges). Missing audio is flagged,
never replaced by silence. Captions are kept as UTF-8 up to 512 bytes, ending
at a whole character. The GPT caption field is never read.

    python3 -B binary/av/prep.py INPUT_DIR TAPE_DIR FFMPEG [SPLIT ...]

Writes TAPE_DIR/{train,val,test}.bin plus a private index per split. Each clip
record is: 1 byte audio flag, 55,296 image bytes, 128,000 PCM bytes.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor

FR, W, SR, BINS = 48, 48, 8000, 8
IMG = BINS * FR * W * 3
PCM = BINS * SR * 2
REC = 1 + IMG + PCM


def duration_ms(ffmpeg, path):
    r = subprocess.run([ffmpeg, '-hide_banner', '-i', path], capture_output=True, text=True)
    m = re.search(r'Duration: (\d+):(\d+):(\d+)\.(\d+)', r.stderr)
    if not m:
        return None, False
    h, mi, s, frac = m.groups()
    ms = ((int(h) * 60 + int(mi)) * 60 + int(s)) * 1000 + int(frac.ljust(3, '0')[:3])
    return ms, ('Audio:' in r.stderr)


def decode(ffmpeg, path):
    ms, has_audio = duration_ms(ffmpeg, path)
    if not ms or ms < 1000:
        return None
    frames = b''
    for k in range(BINS):  # bin centres
        t = (2 * k + 1) * ms // (2 * BINS)
        r = subprocess.run([ffmpeg, '-v', 'error', '-ss', f'{t / 1000:.3f}', '-i', path, '-frames:v', '1',
                            '-vf', f'scale={W}:{FR}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                           capture_output=True)
        f = r.stdout
        if len(f) != FR * W * 3:
            return None
        frames += f
    pcm = b''
    if has_audio:
        r = subprocess.run([ffmpeg, '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(SR),
                            '-f', 's16le', '-acodec', 'pcm_s16le', '-'], capture_output=True)
        a = r.stdout
        has_audio = len(a) >= 2 * SR
    if has_audio:
        for k in range(BINS):
            c = (2 * k + 1) * (len(a) // 2) // (2 * BINS)
            lo, hi = c - SR // 2, c + SR // 2
            seg = a[max(lo, 0) * 2:min(hi, len(a) // 2) * 2]
            seg = b'\0' * (2 * max(0, -lo)) + seg
            seg += b'\0' * (2 * SR - len(seg))
            pcm += seg
    else:
        pcm = b'\0' * PCM
    return bytes([1 if has_audio else 0]) + frames + pcm


def cut(text):
    b = text.encode('utf-8')[:512]
    return b.decode('utf-8', 'ignore')


def main():
    inp, out, ffmpeg = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    tmp_root = os.path.join(out, 'tmp')
    os.makedirs(tmp_root, exist_ok=True)
    for split in (sys.argv[4:] or ['test', 'val', 'train']):
        caps = json.load(open(os.path.join(inp, f'{split}_captions.json')))
        z = zipfile.ZipFile(os.path.join(inp, f'{split}_videos.zip'))
        members = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if n.endswith('.mp4')}
        ids = sorted(set(members) & set(caps))

        import threading
        zl = threading.Lock()

        def guarded(cid):
            with tempfile.TemporaryDirectory(dir=tmp_root) as d:
                p = os.path.join(d, 'c.mp4')
                with zl:
                    data = z.read(members[cid])
                with open(p, 'wb') as dst:
                    dst.write(data)
                return cid, decode(ffmpeg, p)

        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(guarded, ids))
        index, excluded = [], []
        with open(os.path.join(out, f'{split}.bin.part'), 'wb') as f:
            for cid, rec in results:
                if rec is None:
                    excluded.append(cid)
                    continue
                assert len(rec) == REC
                f.write(rec)
                c = caps[cid]
                index.append(dict(id=cid,
                                  av=[cut(t) for t in c.get('audio_visual_captions', [])],
                                  v=[cut(t) for t in c.get('visual_captions', [])],
                                  a=[cut(t) for t in c.get('audio_captions', [])]))
        os.replace(os.path.join(out, f'{split}.bin.part'), os.path.join(out, f'{split}.bin'))
        json.dump(dict(clips=index, excluded=excluded), open(os.path.join(out, f'{split}.json'), 'w'))
        print(split, len(index), 'decoded', len(excluded), 'excluded',
              sum(r[1] is not None and r[1][0] == 1 for r in results), 'with audio', flush=True)


if __name__ == '__main__':
    main()
