"""Rook practice environment. Only the environment sees the defender identity."""
from collections import Counter
from functools import lru_cache
import random

import practice_chess as chess
import opponent_model as model

SEED = 11173000


@lru_cache(maxsize=100000)
def reply(state, defender):
    w, r, b = state
    if defender in ('A', 'B'):
        return chess.reply(w, r, b, defender == 'B')
    if defender != 'C':
        raise ValueError('Unknown defender')
    choices = tuple(chess.black(w, r, b))
    if r in choices:
        return r
    return max(choices, key=lambda j: (chess.EDGE[j], chess.distance(j, r), -chess.key(w, r, j)))


def play(start, defender, player, rng=None, *, fixed=None, observe=True, trace=False,
         noise=None):
    """Evaluation without an RNG is read only. Fixed profiles are controls."""
    if rng is not None and player.games >= model.MAX_GAMES:
        raise ValueError('Episode limit reached')
    game = model.Game(player)
    w_seen, b_seen = Counter(), Counter()
    state = tuple(start)
    moves, log, history = [], [], []
    outcome = 'limit'
    first_pause = None
    for turn in range(chess.LIMIT):
        if rng is not None and chess.reserved(state):
            outcome = 'reserved'
            break
        w_seen[state] += 1
        if w_seen[state] == 3:
            outcome = 'repetition'
            break
        w, r, b = state
        costs = game.costs() if fixed is None else fixed.costs
        state = chess.choose(state, costs, b_seen, rng)
        a, c, _ = state
        history.append(chess.key(*state))
        moves.append(chess.square(w)+chess.square(a) if w != a else chess.square(r)+chess.square(c))
        b_seen[state] += 1
        if b_seen[state] == 3:
            outcome = 'repetition'
            break
        result = chess.examine(*state)
        if result in (-1, -2):
            outcome = 'mate' if result == -1 else 'stalemate'
            break
        j = reply(state, defender)
        if noise is not None and j != c and noise.randrange(20) == 0:
            j = noise.choice(tuple(chess.black(*state)))
        moves.append(chess.square(b)+chess.square(j))
        if fixed is None or observe:
            game.observe(state, j)
            if first_pause is None and game.choice is None:
                first_pause = turn+1
            if trace:
                log.append([game.strikes.copy(), game.choice])
        if j == c:
            outcome = 'capture'
            break
        state = (a, c, j)
    before = player.active
    if rng is not None:
        if fixed is None:
            game.finish(history, outcome)
        else:
            if outcome != 'reserved':
                fixed.learn(game.evidence, history, outcome == 'mate')
            player.games += 1
    return dict(start=list(start), moves=moves, outcome=outcome, choice=game.choice,
                before=before, active=player.active, strikes=game.strikes,
                pause=first_pause, trace=log, informative=any(game.evidence))


def practice(player, defender, *, seed=SEED, **options):
    rng = random.Random(seed+player.games)
    return play(chess._start(rng, False), defender, player, rng, **options)


def warm():
    """Same starts, moves and mate costs as the original defender A lab."""
    player = model.Player()
    for _ in range(model.FREEZE):
        practice(player, 'A', seed=8817200, fixed=player.profiles[0])
    # Close this historical training budget. The 36 discarded games add no evidence.
    player.profiles[0].games = model.FREEZE
    player.games = 0
    return player
