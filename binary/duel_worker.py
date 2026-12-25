"""Isolated single-thread CPU decision process. Receives no challenge seeds."""
import resource
import sys
from time import process_time_ns

BOOT = process_time_ns()


def limit():
    one_gib = 1024**3
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft != resource.RLIM_INFINITY and soft < one_gib:
        raise RuntimeError('Address space below specified limit')
    resource.setrlimit(resource.RLIMIT_AS,(one_gib,one_gib))


if __name__ == '__main__':
    limit()

from base64 import b64encode, b64decode
import json
from pathlib import Path
import numpy as np
import spectrum
import spectrum_guided
import world126
import duel_transformer as net
from duel_features import tokens

RESULTS = Path(__file__).resolve().parents[1]/'results/spectrum/duel'


def encode(boards):
    return b64encode(np.packbits(boards).tobytes()).decode()


def decode(message):
    raw = np.frombuffer(b64decode(message, validate=True), 'u1')
    if raw.size % 72:
        raise ValueError('Invalid board size')
    return np.unpackbits(raw).reshape(-1,24,24).astype(bool)


class Ranker:
    def __init__(self, params):
        self.params = params
        self.calls = self.candidates = 0

    def __call__(self, outcomes, goal, remaining):
        x = tokens(outcomes, goal, remaining)
        logits = net.forward(self.params,x[None])[0]
        if not np.isfinite(logits).all():
            raise ValueError('Non-finite transformer predictions')
        self.calls += 1
        self.candidates += len(logits)
        # Same integer history and tie-breaks as the frozen ranking function.
        return np.rint(-4096*logits).astype(np.int64)


def answer(message, arm, params=None):
    if arm not in ('basic','spectrum','transformer') or (arm=='transformer') != (params is not None):
        raise ValueError('Unexpected arm or weights')
    begin = process_time_ns()
    inputs = decode(message)
    if len(inputs)!=18:
        raise ValueError('Expected eight probe/reply pairs, start and target')
    memory = spectrum.Memory()
    world = memory.world('test')
    for i in range(8):
        bit = i//4
        board,reply = inputs[2*i:2*i+2]
        if world.observe(bit,board,reply) != 144:
            raise ValueError('Wrong reset coverage')
    snapshot = world.resolve()
    start, goal = inputs[-2:]
    ranker = Ranker(params) if params is not None else None

    def pack(plan):
        frames = snapshot.forecast(start,plan.commands)
        if not np.array_equal(frames[-1],plan.end):
            raise ValueError('Inconsistent prediction')
        return dict(commands=''.join(map(str,plan.commands)), forecast=encode(frames),
                    expanded=plan.expanded, cpu_ns=process_time_ns()-begin)

    first = snapshot.plan(start,goal,32,width=16)
    quick = pack(first)
    final, work = quick, {}
    if arm != 'basic' and not first.exact:
        plan, work = spectrum_guided.retry(snapshot.links,start,goal,first,ranker=ranker)
        final = pack(plan)
    return dict(first=quick,final=final,work=work,memory_bytes=len(memory.dumps()),
                calls=ranker.calls if ranker else 0, candidates=ranker.candidates if ranker else 0)


if __name__ == '__main__':
    arm = sys.argv[1]
    world126.tables()
    weights = RESULTS/f'model-{sys.argv[2]}.json' if arm=='transformer' else None
    params = net.load(weights) if weights else None
    print(json.dumps(dict(boot_ns=process_time_ns()-BOOT,
                          parameters=sum(a.size for a in params.values()) if params else 0,
                          checkpoint_bytes=weights.stat().st_size if weights else 0,
                          address_space=resource.getrlimit(resource.RLIMIT_AS)[0],
                          table_bytes=sum(x.nbytes for x in world126.tables()))),flush=True)
    for line in sys.stdin:
        result = answer(line.strip(),arm,params)
        result['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(result),flush=True)
