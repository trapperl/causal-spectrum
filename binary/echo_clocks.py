"""Align elapsed whole seconds to the original games. No clocks enter match play."""
import argparse
import itertools
import json
import re
from pathlib import Path
from board_data import LINES


def readings(source):
    with source.open(encoding="utf-8-sig") as raw:
        for line in itertools.islice(raw, LINES):
            if line.startswith('[Site '):
                key = line.split('"')[1].split('/')[-1]
                control = None
            if line.startswith('[TimeControl '):
                control = line.split('"')[1]
            if line.startswith("1. "):
                yield key, (control, [
                    int(h)*3600 + int(m)*60 + int(s)
                    for h, m, s in re.findall(r'\[%clk (\d+):(\d+):(\d+)\]', line)
                ])


def align(source, split, target):
    records = dict(readings(source))
    missing = 0
    with target.open('w') as out:
        for game in json.loads(split.read_bytes()):
            control, times = records[game['id']]
            n = len(game['san'].split())
            if control == '-' or len(times) != n:
                missing += 1
                out.write('0 0 0 0 0 0 -1\n' * n)
                continue
            base, bonus = map(int, control.split('+'))
            remain, last = [base, base], [0, 0]
            for ply, now in enumerate(times):
                side = ply & 1
                # Each side's initial move can be untimed. Omit both labels.
                dt = max(0, remain[side] + bonus - now) if ply >= 2 else 0
                print(base, bonus, remain[side], remain[1-side],
                      last[side], last[1-side], dt if ply >= 2 else -1, file=out)
                remain[side], last[side] = now, dt
    print(split.name, 'games without complete clock data', missing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ['source', 'split', 'target']:
        parser.add_argument(key, type=Path)
    align(**vars(parser.parse_args()))
