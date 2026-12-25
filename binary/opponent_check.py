"""Reproduce the hidden-defender comparison. No test outcome is learned."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import opponent_model as model
import opponent_game as env
import practice_chess as chess
import rook_selfplay

ROOT = Path(__file__).resolve().parents[1]/'results/spectrum'
LAB = tuple(chess.evaluation_set())
EXTRA = tuple(rook_selfplay.additional_starts())
BOARDS = LAB+EXTRA
MODES = ('automatic', 'pooled', 'restart', 'named', 'noisy')


def schedule(index):
    names = 'ABACBCA' if index % 2 == 0 else 'ACABCBA'
    return list(zip(names, (32, 256, 32, 256, 32, 32, 32)))


class Pooled:
    """Unrestricted updates to the one cost table, including old A entries."""
    def __init__(self, warm):
        self.costs = warm.costs.copy()

    def learn(self, evidence, history, won):
        if won:
            for cost, k in enumerate(reversed(history)):
                self.costs[k] = min(self.costs.get(k, chess.LIMIT), cost)


def probe(player, defender, fixed=None):
    """Record per-board wins and lines so equal totals cannot hide losses."""
    before = player.dumps()
    costs = None if fixed is None else fixed.costs.copy()
    lines, mask = [], 0
    for i, start in enumerate(BOARDS):
        row = env.play(start, defender, player, fixed=fixed, observe=False)
        lines.append((row['outcome'], row['moves']))
        if row['outcome'] == 'mate':
            mask |= 1 << i
    assert player.dumps() == before and (fixed is None or fixed.costs == costs)
    return mask, lines


def score(mask, prior=None):
    lab = (mask & ((1 << len(LAB))-1)).bit_count()
    result = dict(lab=lab, extra=mask.bit_count()-lab, wins=hex(mask))
    if prior is not None:
        result.update(lost=(prior & ~mask).bit_count(), gained=(mask & ~prior).bit_count())
    return result


def game_log(player, name, length, seed, owners, fixed=None, noisy=False):
    """Only this evaluator assigns names to the indices opened by the detector."""
    target = owners.get(name)
    latency = 0 if player.active == target else None
    switches, outcomes = [], Counter()
    neutral = withheld = 0
    for attempt in range(1, length+1):
        noise = random.Random(seed+player.games+1000000) if noisy else None
        before = len(player.profiles)
        row = env.practice(player, name, seed=seed, noise=noise, fixed=fixed,
                           observe=False, trace=fixed is None)
        outcomes[row['outcome']] += 1
        if fixed is not None:
            continue
        # Only count provisional choices actually used to make a White move.
        decisions = row['trace'][:(len(row['moves'])-1)//2]
        neutral += int(any(c is None or c >= before for _, c in decisions))
        withheld += int(row['outcome'] != 'reserved' and any(player.doubts))
        opened = len(player.profiles) > before
        if opened:
            target = owners.setdefault(name, player.active)
        if row['before'] != player.active:
            switches.append(dict(at=attempt, slot=player.active, new=opened,
                                 wrong=player.active != target))
        if latency is None and player.active == target:
            latency = attempt
    result = dict(script=name, attempts=length, practice=dict(outcomes))
    if fixed is None:
        result.update(switches=switches, delay=latency, active=player.active,
                      target=target, neutral=neutral, withheld=withheld,
                      slots=len(player.profiles), bytes=len(player.dumps()))
    return result


def run(mode, index, start, original):
    if mode not in MODES:
        raise ValueError('Unknown comparison')
    player = model.Player.loads(start)
    owners = {'A': 0}
    seed = 14930000 + 10000*index
    initial, lines = original
    bank = {'A': player.profiles[0]}
    fixed = Pooled(bank['A']) if mode == 'pooled' else None
    result = dict(mode=mode, seed=seed, blocks=[])
    earlier = {'A': initial}
    blocks = schedule(index)
    for block, (name, length) in enumerate(blocks):
        if mode == 'restart':
            fixed = model.Profile() if block else bank['A']
        elif mode == 'named':
            fixed = bank.setdefault(name, model.Profile())
        if block == len(blocks)-1:
            if fixed is None:
                saved = player.dumps()
                player = model.Player.loads(saved)
                assert player.dumps() == saved
                assert player.profiles[0].snapshot() == bank['A'].snapshot()
                assert probe(player, 'A', player.profiles[0]) == original
            result['immediate'] = score(probe(player, 'A', fixed)[0], initial)
        record = game_log(player, name, length, seed, owners, fixed, mode == 'noisy')
        mask, replay = probe(player, name, fixed)
        record.update(score(mask, earlier.get(name)))
        earlier.setdefault(name, mask)
        result['blocks'].append(record)
    result['changed_lines'] = sum(a != b for a, b in zip(lines, replay))
    if fixed is None:
        assert player.profiles[0].snapshot() == model.Player.loads(start).profiles[0].snapshot()
        result['positions'] = [len(p.costs) for p in player.profiles]
    if mode == 'noisy':
        stationary = model.Player.loads(start)
        result['stationary'] = game_log(stationary, 'A', 256, seed+2000000, {'A': 0},
                                        noisy=True)
    return result, player


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    warm = env.warm()
    start = warm.dumps()
    assert start == (ROOT/'opponents/start.json').read_bytes()
    assert warm.profiles[0].costs == chess.Player.load(ROOT/'practice/player.json').costs
    original = probe(warm, 'A', warm.profiles[0])
    assert original == probe(warm, 'A')
    result = dict(boards=[len(LAB), len(EXTRA)], start_bytes=len(start), runs=[])
    for label, profile in [('old', warm.profiles[0]), ('blank', model.Profile())]:
        result[label] = {name: score(probe(warm, name, profile)[0]) for name in 'ABC'}
    for index in range(6):
        for mode in MODES:
            row, player = run(mode, index, start, original)
            result['runs'].append(row)
            if mode == 'automatic' and index == 0:
                (dest/'trained.json').write_bytes(player.dumps())
            print(index, mode, [(b['lab']+b['extra'], b.get('delay')) for b in row['blocks']],
                  flush=True)
    (dest/'scores.json').write_text(json.dumps(result, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
