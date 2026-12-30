"""Frame the same allowed observations as CSWORLD8 for the JEPA reader.

For each record write B, a little-endian uint32 caption byte count, the
selected caption, a little-endian uint32 frame count, alternating RGB and
PCM payloads, then E. Counts are framing only. The caller chooses the split.
"""
import argparse
from pathlib import Path
import struct
import sys

if __package__ and '.' in __package__:
    from ..grow import continuous
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from grow import continuous


U32 = struct.Struct('<I')
CAPTION_CUTS = (512, 1200)


def emit(tape, start, stop, out):
    """Stream complete recordings in [start, stop), using the original order."""
    continuous.check(type(start) is int and type(stop) is int and
                     0 <= start < stop <= len(tape.captions) <= continuous.COUNT,
                     'invalid recording range')
    ends = tape.ends
    continuous.check(len(ends) == len(tape.captions) + 1 and ends[0] == 0 and
                     all(type(n) is int for n in ends) and
                     all(a < b for a, b in zip(ends, ends[1:])) and
                     ends[-1] <= continuous.FRAMES, 'invalid frame boundaries')
    with continuous.ordinary(tape.rgb) as rgb, continuous.ordinary(tape.pcm) as pcm:
        continuous.check(tape._identity(rgb, pcm) == tape._media, 'media changed')
        for i in range(start, stop):
            text = tape.captions[i]
            continuous.check(len(text) <= 512, 'oversized caption')
            continuous.write(out, b'B' + U32.pack(len(text)) + text +
                             U32.pack(ends[i + 1] - ends[i]))
            for j in range(ends[i], ends[i + 1]):
                continuous.write(out, continuous.frame(rgb, j, continuous.RGB))
                continuous.write(out, continuous.frame(pcm, j, continuous.PCM))
            continuous.write(out, b'E')
        continuous.check(tape._identity(rgb, pcm) == tape._media, 'media changed')


def main(argv=None, out=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ('--tape', '--index', '--captions'):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument('--start', type=int, required=True, help='first recording')
    parser.add_argument('--stop', type=int, required=True, help='exclusive recording end')
    args = parser.parse_args(argv)
    if not 0 <= args.start < args.stop <= continuous.COUNT:
        parser.error('invalid recording range')
    if out is None:
        out = sys.stdout.buffer
    try:
        tape = continuous.Tape(args.tape, args.index, args.captions, caption_cuts=CAPTION_CUTS)
        emit(tape, args.start, args.stop, out)
        out.flush()
    except (OSError, ValueError, OverflowError, struct.error):
        parser.error('invalid or incomplete tape or output stream')


if __name__ == '__main__':
    main()
