"""Pipe real observations into the byte model. All payloads stay binary.

    stream.py pack --text-file notes.txt --image scene.ppm --sound scene.wav
    stream.py pack --open --text 'The next byte'
    stream.py pack --continue --raw -
    stream.py av TAPE_DIR --start 0 --stop 100
    stream.py ppm 48 48 < pixels.rgb > frame.ppm
    stream.py wav 8000 1 8000 < samples.s16le > sound.wav

Wire format: B starts a source, E ends one. T/I/S/R precede two uint32
little-endian values (stride, byte count) and that many literal bytes.
Physical EOF adds no event. No filenames, IDs or clip counts are emitted.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import struct
import sys
import wave


CHUNK = 1 << 20
U32 = (1 << 32) - 1
HEADER = struct.Struct('<cII')
FRAME = 48 * 48 * 3
AUDIO = 8000 * 2
WINDOWS = 8
RECORD = 1 + WINDOWS * (FRAME + AUDIO)
ROTATION = ('IST', 'TSI', 'TIS')  # caption, image, sound last in turn


def check(ok, message):
    if not ok:
        raise ValueError(message)


def header(out, kind, stride, length):
    check(0 < stride <= U32 and 0 < length <= U32 and length % stride == 0,
          'invalid record size or stride')
    out.write(HEADER.pack(kind, stride, length))


def packet(out, kind, stride, data):
    header(out, kind, stride, len(data))
    out.write(data)


def copy_exact(src, out, size):
    while size:
        data = src.read(min(size, CHUNK))
        check(data, 'truncated payload')
        out.write(data)
        size -= len(data)
    check(not src.read(1), 'unexpected bytes after payload')


def ppm_token(src):
    # Consume only the delimiter terminating the token. Pixel zero may itself
    # be whitespace or '#'. Accept comments between header fields.
    while True:
        c = src.read(1)
        check(c, 'missing PPM header field')
        if c == b'#':
            while c not in (b'\n', b'\r', b''):
                c = src.read(1)
        elif not c.isspace():
            break
    token = bytearray()
    while not c.isspace():
        check(c and len(token) < 12, 'invalid PPM header')
        token.extend(c)
        c = src.read(1)
    return bytes(token)


def pack_ppm(src, out):
    check(ppm_token(src) == b'P6', 'expected a P6 PPM')
    w, h, maximum = [ppm_token(src) for _ in range(3)]
    check(w.isdigit() and h.isdigit() and maximum == b'255', 'expected 8-bit PPM RGB')
    stride = int(w) * 3
    size = stride * int(h)
    header(out, b'I', stride, size)
    copy_exact(src, out, size)


def pack_wav(src, out):
    with wave.open(src, 'rb') as audio:
        check(audio.getcomptype() == 'NONE' and audio.getsampwidth() == 2
              and audio.getframerate() > 0, 'expected signed 16-bit PCM WAV')
        stride = 2 * audio.getnchannels()
        left = audio.getnframes()
        header(out, b'S', stride, left * stride)
        while left:
            n = min(left, CHUNK // stride)
            data = audio.readframes(n)
            check(len(data) == n * stride, 'truncated PCM data')
            out.write(data)
            left -= n
        check(not audio.readframes(1), 'partial PCM frame')


class Input(argparse.Action):
    def __call__(self, parser, args, value, option_string=None):
        if args.items is None:
            args.items = []
        args.items.append((option_string, value))


def pack(args, stdin, out):
    items = args.items or []
    check(items, 'pack needs at least one input')
    check(sum(flag != '--text' and v == '-' for flag, v in items) <= 1,
          'stdin may appear only once')
    if not args.continued:
        out.write(b'B')
    for flag, value in items:
        if flag == '--text':
            packet(out, b'T', 1, value.encode('utf-8'))
            continue
        with (nullcontext(stdin) if value == '-' else open(value, 'rb')) as src:
            if flag == '--image':
                pack_ppm(src, out)
            elif flag == '--sound':
                pack_wav(src, out)
            else:
                kind = b'T' if flag == '--text-file' else b'R'
                while data := src.read(CHUNK):
                    packet(out, kind, 1, data)
    if not args.open:
        out.write(b'E')


def av(args, out):
    # binary/av/prep.py layout. Ranges address the original training index.
    index = args.directory / 'train.json'
    tape = args.directory / 'train.bin'
    check(not index.is_symlink() and not tape.is_symlink(), 'expected ordinary training files')
    with index.open(encoding='utf-8') as f:
        clips = json.load(f)['clips']
    stop = len(clips) if args.stop is None else args.stop
    check(0 <= args.start < stop <= len(clips), 'invalid training range')
    check(tape.stat().st_size == len(clips) * RECORD, 'training tape and index sizes disagree')
    with tape.open('rb') as f:
        f.seek(args.start * RECORD)
        for i in range(args.start, stop):
            rec = f.read(RECORD)
            check(len(rec) == RECORD and rec[0] in (0, 1), 'invalid training record')
            captions = clips[i]['av']
            check(isinstance(captions, list), 'invalid joint caption field')
            caption = captions[0].encode('utf-8') if captions else b''
            order = ROTATION[i % len(ROTATION)] if args.order == 'rotate' else args.order
            out.write(b'B')
            if caption and order[0] == 'T':
                packet(out, b'T', 1, caption)
            for j in range(WINDOWS):
                image = 1 + FRAME * j
                sound = 1 + FRAME * WINDOWS + AUDIO * j
                for channel in order.replace('T', ''):
                    if channel == 'I':
                        packet(out, b'I', 48 * 3, rec[image:image + FRAME])
                    elif rec[0]:
                        packet(out, b'S', 2, rec[sound:sound + AUDIO])
            if caption and order[-1] == 'T':
                packet(out, b'T', 1, caption)
            out.write(b'E')


def main(argv=None, stdin=None, out=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='op', required=True)
    create = sub.add_parser('pack', allow_abbrev=False, help='one source in command-line order')
    for flag, desc in [('--text', 'literal UTF-8 text'), ('--text-file', 'verbatim text file'),
                       ('--image', 'P6 RGB image'), ('--sound', '16-bit PCM WAV'),
                       ('--raw', 'arbitrary binary file')]:
        create.add_argument(flag, action=Input, dest='items',
                            metavar='TEXT' if flag == '--text' else 'FILE',
                            help=desc + ('' if flag == '--text' else ' or - for stdin'))
    create.add_argument('--open', action='store_true', help='omit the final E to keep context live')
    create.add_argument('--continue', dest='continued', action='store_true', help='omit the initial B')
    train = sub.add_parser('av', help='stream the prepared train.bin and train.json once')
    train.add_argument('directory', type=Path)
    train.add_argument('--start', type=int, default=0, help='zero-based first record')
    train.add_argument('--stop', type=int, help='exclusive end, default end of training tape')
    train.add_argument('--order', choices=('rotate', 'IST', 'SIT', 'TIS', 'TSI'), default='rotate',
                       help='T is caption, I and S interleave by time. Default cycles IST, TSI, TIS')
    pic = sub.add_parser('ppm', help='wrap raw RGB24 on stdin as a P6 image')
    pic.add_argument('width', type=int)
    pic.add_argument('height', type=int)
    snd = sub.add_parser('wav', help='wrap raw s16le on stdin as a PCM WAV')
    snd.add_argument('rate', type=int)
    snd.add_argument('channels', type=int)
    snd.add_argument('frames', type=int, help='number of samples per channel')
    args = p.parse_args(argv)
    if stdin is None:
        stdin = sys.stdin.buffer
    if out is None:
        out = sys.stdout.buffer
    try:
        if args.op == 'pack':
            pack(args, stdin, out)
        elif args.op == 'av':
            av(args, out)
        elif args.op == 'ppm':
            size = args.width * args.height * 3
            check(args.width > 0 and args.height > 0 and size <= U32, 'invalid image size')
            out.write(f'P6\n{args.width} {args.height}\n255\n'.encode('ascii'))
            copy_exact(stdin, out, size)
        else:
            stride = args.channels * 2
            size = stride * args.frames
            check(0 < stride <= 65535 and 0 < args.rate * stride <= U32 and 0 < size <= U32 - 36,
                  'invalid WAV parameters')
            out.write(struct.pack('<4sI4s4sIHHIIHH4sI', b'RIFF', size + 36, b'WAVE', b'fmt ',
                                  16, 1, args.channels, args.rate, args.rate * stride,
                                  stride, 16, b'data', size))
            copy_exact(stdin, out, size)
        out.flush()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, wave.Error, struct.error) as exc:
        p.error(str(exc) or 'invalid input')


if __name__ == '__main__':
    main()
