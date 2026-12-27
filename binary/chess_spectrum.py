"""Chess choice via the empirical action quotient. See CHESS-SPECTRUM.md."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess

from effect_rows import EffectTable

HERE = Path(__file__).resolve().parent
GAMES = HERE.parent / 'results/spectrum/rail/games.json'
REFEREE = HERE / 'chess_spectrum_referee'
PIECES = '  nbrq'
MODES = ('classes', 'separate', 'shuffled', 'response_only')
PRIOR = 8


def uci(move):
    def square(i):
        return 'abcdefgh'[i & 7] + '12345678'[(i >> 3) & 7]
    return square(move) + square(move >> 6) + PIECES[move >> 12].strip()


def packed(word):
    if len(word) not in (4, 5):
        raise ValueError('expected a coordinate move like e2e4')
    def square(i):
        return 'abcdefgh'.index(word[i]) + 8 * '12345678'.index(word[i+1])
    promotion = 2 + 'nbrq'.index(word[4]) if len(word) == 5 else 0
    return square(0) + 64 * square(2) + 4096 * promotion


class Referee:
    """Supplied rules. No evaluator, game file, target move or future position."""
    def __enter__(self):
        self.engine = subprocess.Popen([str(REFEREE)], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *exc):
        self.engine.stdin.close()
        self.engine.stdout.close()
        self.engine.wait()

    def inspect(self, history):
        print(*history, file=self.engine.stdin, flush=True)
        result = self.engine.stdout.readline().strip()
        if not result or result == 'illegal':
            raise ValueError('illegal history or referee stopped')
        row = tuple(map(int, result.split()))
        if len(row) < 4 or (len(row) - 4) % 7:
            raise ValueError('broken referee record')
        # Rank reflection gives each side the same forward direction.
        flip = (56 + 64*56) if len(history) % 2 else 0
        previous = (history[-1] >> 6) & 63 if history else -1
        menu = {}
        for start in range(4, len(row), 7):
            move, token, loss, new, check, reply_mask, live = row[start:start+7]
            address = (move ^ flip, token, loss)
            edit = (token, loss, new)
            response = (check, int(bool(reply_mask)), live,
                        int(previous == ((move >> 6) & 63)))
            menu[move] = address, edit, response
        return row[:4], menu


def records(engine, games):
    for game in games:
        history = []
        for target in game['moves']:
            state, menu = engine.inspect(history)
            if target not in menu:
                raise ValueError((game['id'], len(history), target))
            yield game['id'], len(history), state[0], menu, target
            history.append(target)


def discover(engine, games, seen):
    """Only move effects are read here. The second fold teaches preference."""
    table = EffectTable(('apply', 'reply'))
    addresses = set()
    for _, _, key, menu, _ in records(engine, games):
        seen.add(key)
        for address, edit, response in menu.values():
            addresses.add(address)
            table.add(address, 'apply', edit)
            table.add(address, 'reply', response)
    table.freeze()
    labels = {a: table.label(a) for a in sorted(addresses)}
    # The edit is constant per address. Comparing these two laws therefore
    # also preserves the empirical joint distribution on the declared outputs.
    if any(len(table.row(a, 'apply')) != 1 for a in labels):
        raise AssertionError('edit varies within address')
    evidence = table.audit()
    evidence['most_separating_readout'] = table.distinguish(table.representatives())
    evidence['per_class_addresses'] = sorted(Counter(labels.values()).values(), reverse=True)[:10]
    return labels, evidence


def shuffled(labels):
    """Reassign the same multiset of class IDs using a fixed order of addresses."""
    other = sorted(labels, key=lambda a: sha256(str(a).encode()).digest())
    return dict(zip(other, (labels[a] for a in sorted(labels)), strict=True))


def address_key(labels, address):
    # A new address keeps its own evidence, never one common 'unknown' vote.
    return labels.get(address, address)


class Player:
    def __init__(self, labels):
        self.labels = labels
        self.base = Counter()
        self.accept = Counter()
        self.total = Counter()
        self.wins = Counter()

    def learn(self, menu, chosen):
        if chosen not in menu:
            raise ValueError('human move absent from menu')
        for move, (address, _, response) in menu.items():
            cell = address_key(self.labels, address), response
            self.base[response] += 1
            self.total[cell] += 1
            if move == chosen:
                self.accept[response] += 1
                self.wins[cell] += 1

    def ratio(self, candidate, response_only=False):
        """Rate of human choice given current response and learned address class."""
        address, _, response = candidate
        n, d = self.accept[response] + 1, self.base[response] + 2
        if response_only:
            return n, d
        cell = address_key(self.labels, address), response
        return self.wins[cell] * d + PRIOR * n, (self.total[cell] + PRIOR) * d

    def choose(self, menu, response_only=False):
        best, num, den = None, -1, 1
        for move in sorted(menu):
            a, b = self.ratio(menu[move], response_only)
            if a * den > b * num:
                best, num, den = move, a, b
        return best

    def save(self, path):
        data = dict(labels=[[a, k] for a, k in sorted(self.labels.items())],
                    base=[[r, n, self.accept[r]] for r, n in sorted(self.base.items())],
                    cells=[[k, r, n, self.wins[k, r]] for (k, r), n in self.total.items()])
        Path(path).write_text(json.dumps(data, separators=(',', ':')) + '\n')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        player = cls({tuple(a): k for a, k in data['labels']})
        for r, n, y in data['base']:
            player.base[tuple(r)], player.accept[tuple(r)] = n, y
        for k, r, n, y in data['cells']:
            cell = (tuple(k) if isinstance(k, list) else k), tuple(r)
            player.total[cell], player.wins[cell] = n, y
        return player


def audit(engine, players, games, seen):
    scores = {name: Counter() for name in ('all', 'outside_fit')}
    examples = []
    by_game = {}
    main, local, wrong = players
    for game, ply, key, menu, target in records(engine, games):
        picks = (main.choose(menu), local.choose(menu), wrong.choose(menu), main.choose(menu, True))
        counts = Counter(positions=1, legal_candidates=len(menu))
        for mode, pick in zip(MODES, picks, strict=True):
            counts[mode] += int(pick == target)
            if mode != MODES[0]:
                counts['changed_vs_' + mode] += int(picks[0] != pick)
                counts['gained_vs_' + mode] += int(picks[0] == target != pick)
                counts['lost_vs_' + mode] += int(pick == target != picks[0])
        a, _, response = menu[picks[0]]
        role = address_key(main.labels, a)
        counts['picked_using_other_addresses'] += int(
            main.total[role, response] > local.total[a, response])
        scores['all'].update(counts)
        if key not in seen:
            scores['outside_fit'].update(counts)
        by_game.setdefault(game, Counter()).update(counts)
        if len(examples) < 3 and picks[0] != picks[1] and key not in seen:
            examples.append(dict(game=game, ply=ply, human=uci(target),
                                 picks={k: uci(m) for k, m in zip(MODES, picks)},
                                 chosen_address=a, response=response,
                                 class_support=main.total[role, response],
                                 local_support=local.total[a, response]))
    split = Counter()
    for count in by_game.values():
        diff = count['classes'] - count['separate']
        split['better' if diff > 0 else 'worse' if diff < 0 else 'tied'] += 1
    return dict(scores=scores, games_vs_separate=split, examples=examples)


def study(engine, path, save):
    raw = Path(path).read_bytes()
    games = json.loads(raw)
    if len(games) != 256 or len({g['id'] for g in games}) != 256:
        raise ValueError('expected 256 distinct Rail games')
    seen = set()
    labels, result = discover(engine, games[:96], seen)
    players = Player(labels), Player({}), Player(shuffled(labels))
    for _, _, key, menu, chosen in records(engine, games[96:192]):
        seen.add(key)
        for player in players:
            player.learn(menu, chosen)
    main = players[0]
    result['fitting'] = dict(choices=sum(main.accept.values()), offers=sum(main.base.values()),
                             group_cells=len(main.total), separate_cells=len(players[1].total))
    if save:
        main.save(save)
        players = (Player.load(save), *players[1:])
    return dict(games_sha256=sha256(raw).hexdigest(), split=[96, 96, 64],
                discovery=result, held_out=audit(engine, players, games[192:], seen))


def match(engine, player, executable):
    """Two unranked games. Stockfish never supplies a training target."""
    with subprocess.Popen([executable], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as sf:
        def command(text):
            print(text, file=sf.stdin, flush=True)
        def wait_for(prefix):
            for line in sf.stdout:
                if line.startswith(prefix):
                    return line.split()
            raise RuntimeError('Stockfish stopped')
        command('uci')
        wait_for('uciok')
        command('setoption name Threads value 1')
        games = []
        for side in (0, 1):
            command('ucinewgame')
            command('isready')
            wait_for('readyok')
            history, repeated = [], Counter()
            for ply in range(241):
                (key, half, check, bare), menu = engine.inspect(history)
                repeated[key] += 1
                if not menu:
                    outcome = ('loss' if ply % 2 == side else 'win') if check else 'stalemate'
                    break
                if repeated[key] >= 3 or half >= 100 or bare:
                    outcome = 'draw rule'
                    break
                if ply == 240:
                    outcome = 'unfinished'
                    break
                if ply % 2 == side:
                    move = player.choose(menu)
                else:
                    command('position startpos' + (' moves ' + ' '.join(map(uci, history)) if history else ''))
                    command('go movetime 50')
                    move = packed(wait_for('bestmove ')[1])
                if move not in menu:
                    raise ValueError('illegal match move')
                history.append(move)
            games.append(dict(color=('white', 'black')[side], result=outcome,
                              moves=list(map(uci, history))))
        command('quit')
        return games


def main():
    parser = argparse.ArgumentParser()
    cmds = parser.add_subparsers(dest='mode', required=True)
    train = cmds.add_parser('train')
    train.add_argument('--games', default=GAMES)
    train.add_argument('--save')
    play = cmds.add_parser('play')
    play.add_argument('book')
    play.add_argument('moves', nargs='*')
    duel = cmds.add_parser('match')
    duel.add_argument('book')
    duel.add_argument('stockfish')
    args = parser.parse_args()
    with Referee() as engine:
        if args.mode == 'train':
            print(json.dumps(study(engine, args.games, args.save), indent=2))
        elif args.mode == 'play':
            _, menu = engine.inspect([packed(word) for word in args.moves])
            move = Player.load(args.book).choose(menu)
            print(uci(move) if move is not None else '(no legal move)')
        else:
            print(json.dumps(match(engine, Player.load(args.book), args.stockfish), indent=2))


if __name__ == '__main__':
    main()
