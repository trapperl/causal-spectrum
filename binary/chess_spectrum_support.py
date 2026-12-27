"""Retrospective support test for chess_spectrum. Reuses the frozen game split."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import chess_spectrum as chess


FLOORS = (1, 2, 4)


class Offers:
    """Count one discovery observation per legal offer, not per readout."""
    def __init__(self, referee):
        self.referee = referee
        self.support = Counter()

    def inspect(self, history):
        state, menu = self.referee.inspect(history)
        self.support.update(a for a, _, _ in menu.values())
        return state, menu


def run(engine, path):
    original = json.loads((chess.HERE.parent / 'results/spectrum/repair-chess/report.json').read_text())
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != original['games_sha256']:
        raise ValueError('expected original Rail game file')
    games = json.loads(raw)
    if len(games) != 256 or len({g['id'] for g in games}) != 256:
        raise ValueError('expected 256 distinct games')

    seen = set()
    counts = Offers(engine)
    labels, evidence = chess.discover(counts, games[:96], seen)
    if evidence != {k: v for k, v in original['discovery'].items()
                    if k not in ('fitting', 'most_separating_readout')} | {
                        'most_separating_readout': tuple(original['discovery']['most_separating_readout'])}:
        raise AssertionError('could not reproduce discovery')
    if sum(counts.support.values()) * 2 != evidence['observations']:
        raise AssertionError('offer count mismatch')

    players, details = {}, {}
    for floor in FLOORS:
        allowed = {a: c for a, c in labels.items() if counts.support[a] >= floor}
        # Unlisted addresses retain individual tuple keys in Player.
        sizes = Counter(allowed.values())
        details[floor] = dict(eligible=len(allowed), merges=len(allowed)-len(sizes),
                              sharing=sum(n for n in sizes.values() if n > 1))
        players[floor] = chess.Player(allowed)
    local = chess.Player({})
    shuffled = chess.Player(chess.shuffled(labels))
    for _, _, key, menu, chosen in chess.records(engine, games[96:192]):
        seen.add(key)
        for player in (*players.values(), local, shuffled):
            player.learn(menu, chosen)

    scores = {floor: Counter() for floor in FLOORS}
    by_game = {floor: Counter() for floor in FLOORS}
    baseline = Counter()
    for game, _, key, menu, target in chess.records(engine, games[192:]):
        plain = local.choose(menu)
        original_pick = players[1].choose(menu)
        baseline.update(positions=1, separate=int(plain == target),
                        shuffled=int(shuffled.choose(menu) == target),
                        response_only=int(local.choose(menu, True) == target))
        for floor, player in players.items():
            pick = player.choose(menu)
            scores[floor].update(classes=int(pick == target),
                                 gained_vs_separate=int(pick == target != plain),
                                 lost_vs_separate=int(pick != target == plain),
                                 changed_vs_separate=int(pick != plain),
                                 changed_vs_original=int(pick != original_pick),
                                 outside_fit=int(key not in seen and pick == target))
            by_game[floor][game] += int(pick == target) - int(plain == target)
    audit = original['held_out']['scores']
    expected = dict(baseline, **scores[1])
    expected.pop('changed_vs_original')
    if expected.pop('outside_fit') != audit['outside_fit']['classes'] or any(
            value != audit['all'][k] for k, value in expected.items()):
        raise AssertionError('could not reproduce original choices')
    for floor in FLOORS:
        games = by_game[floor].values()
        details[floor].update(scores[floor], more=sum(v > 0 for v in games),
                              fewer=sum(v < 0 for v in games), tied=sum(v == 0 for v in games))
    return dict(baseline=baseline, support=details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', default=chess.GAMES)
    with chess.Referee() as referee:
        print(json.dumps(run(referee, parser.parse_args().games), indent=2))
