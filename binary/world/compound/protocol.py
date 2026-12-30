"""Wire protocol and independent verification of actual dependency paths."""
import hashlib
import json
import struct
import subprocess
from contextlib import contextmanager
from time import monotonic_ns

from score import ARMS, L, check

CUTS = ('full', 'cut1', 'cut2', 'cut_both')
TRAINED = tuple(a for a in ARMS if a not in CUTS[1:])
# Depth, used ancestors, raw addresses, walk read, full response law.
PACK = struct.Struct('<4I256I')
GAP = 512
BLIND = 4096


def wire(t, gap, arm):
    cue = t.cue
    # Mask before transport as well as declaring the channel absent in the worker.
    hidden = {'no_text': (0, 2), 'no_image': (2, 6), 'no_sound': (6, 10)}
    if arm in hidden:
        lo, hi = hidden[arm]
        cue = cue[:lo] + bytes(hi-lo) + cue[hi:]
    return f"{cue.hex()} {gap} {t.action} {t.channel}\n"


class Worker:
    def __init__(self, proc, arm):
        self.proc = proc
        self.arm = arm

    def send(self, text):
        self.proc.stdin.write(text.encode('ascii'))

    def receive(self):
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline(8192)
        check(reply.endswith(b'\n'), 'worker stopped')
        return reply.decode('ascii').strip()

    def teach(self, train):
        check(len(train) % 512 == 0, 'truncated teaching block')
        if self.arm == 'stream':
            for t in train:
                self.send("T " + wire(t, GAP, self.arm))
                check(self.receive() == 'READY', 'unlocked byte forecast')
                self.send(f"{t.answer}\n")
            return
        for start in range(0, len(train), 512):
            self.send("T\n")
            for off in (start, start+256):
                chunk = train[off:off+256]
                self.send(''.join(wire(t, GAP, self.arm) for t in chunk))
                check(self.receive() == 'READY', 'unlocked forecasts')
                self.send(bytes(t.answer for t in chunk).hex() + '\n')

    def stats(self, train):
        self.send("S\n")
        header, *rest = self.receive().split()
        check(header == 'STATS', 'worker header')
        nums = list(map(int, rest))
        if self.arm == 'stream':
            check(nums == [len(train)*(GAP+13)], 'old learner byte count')
            return {'learned_bytes': nums[0]}, {}
        check(len(nums) == 7+6*(len(train)//512), 'graph shape')
        cost, tried, short, walked, promoted, merged, nodes = nums[:7]
        check(nodes == len(train)//512 and short <= 64*nodes and 0 < cost < 10*(1 << 30),
              'bad accounting')
        deps, growth, depths, fanout = {}, {}, [], [0]*nodes
        for i, t in enumerate(train[::512]):
            parents, raw, roles, walking, added, witness = nums[7+6*i:13+6*i]
            check(0 <= parents < 1 << i and 0 <= raw < 1024 and 0 <= roles <= 512
                  and walking in (0,1) and witness in (0,1), 'graph boundary')
            # A root can occupy an already charged slot. A map owns tables.
            check(added >= 0 and (not roles or added > 0), 'invalid graph increment')
            check((parents or raw or 0) != 0 if roles else not (parents or raw),
                  'empty graph node')
            source = [j for j in range(i) if parents & (1 << j)]
            for j in source:
                check(depths[j] > 0, 'absent dependency')
                fanout[j] += 1
            depths.append(1+max((depths[j] for j in source),default=0) if roles else 0)
            growth[f'added_{i}'] = added
            growth[f'witness_{i}'] = witness
            growth[f'depth_{i}'] = depths[-1]
            deps[t.action] = (parents, raw, roles, walking)
        initial = cost - sum(growth[f'added_{i}'] for i in range(nodes))
        check(initial > 0, 'negative base')
        for i, uses in enumerate(fanout):
            growth[f'fanout_{i}'] = uses
        check(len(deps) == nodes and sum(bool(r[2]) for r in deps.values()) == promoted
              and sum(r[3] for r in deps.values()) == walked, 'invalid graph counts')
        stats = dict(bytes=cost, proposals=tried, shortlist=short, walked=walked,
                     learned=promoted, merged=merged, blocks=nodes, base_bytes=initial, **growth)
        return stats, deps

    def predict(self, t, cut):
        prefix = 'P ' if self.arm == 'stream' else f'P {cut} '
        self.send(prefix + wire(t, BLIND, self.arm))
        parts = tuple(map(int, self.receive().split()))
        if self.arm == 'stream':
            parts = parts[:1]+(0,0,0)+parts[1:]
        check(len(parts)==260 and sum(parts[4:])==L and min(parts)>=0,
              'invalid forecast')
        return PACK.pack(*parts)


@contextmanager
def worker(out, arm, seed, limits=None):
    args = [out/'legacy'] if arm=='stream' else [out/'worker', arm, str(seed)]
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, preexec_fn=limits)
    try:
        w = Worker(p, arm)
        yield w
        w.send("X\n")
        p.stdin.flush()
        check(p.wait(timeout=15)==0, 'worker exit')
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        p.stdin.close()
        p.stdout.close()


def verify_trace(deps, action, raw, cut=0):
    depth, mask, leaves, walked = struct.unpack_from('<4I', raw)
    if depth == 0:
        check(mask==leaves==walked==0, 'fallback borrowed a graph')
        return
    values = list(deps.values())
    def visit(node):
        parent, inputs, roles, walk = values[node]
        check(roles > 0 and 0 <= parent < 1 << node, 'unpublished parent')
        height, path = 1, parent
        for j in range(node):
            if parent & (1 << j):
                h, chain, src = visit(j)
                check(cut != 3 and (not cut or h!=cut), 'cut edge used')
                height, path, inputs = max(height, h+1), path | chain, inputs | src
        return height, path, inputs
    i = list(deps).index(action)
    check(visit(i)==(depth,mask,leaves) and walked==values[i][3], 'incorrect dependency trace')


def run_arm(out, arm, seed, train, test, limits=None, replay=True):
    start = monotonic_ns()
    with worker(out, arm, seed, limits) as w:
        w.teach(train)
        stats, deps = w.stats(train)
        t1 = monotonic_ns()
        results = {}
        for cut, name in enumerate(CUTS if arm=='full' else (arm,)):
            buffer = bytearray()
            for trial in test:
                row = w.predict(trial, cut)
                verify_trace(deps, trial.action, row, cut)
                buffer.extend(row)
            results[name] = bytes(buffer)
        t2 = monotonic_ns()
        if replay:
            if arm != 'stream':
                w.send('R\n')
                check(w.receive()=='RENAMED', 'ID permutation failed')
            for cut, name in enumerate(results):
                for j in reversed(range(len(test))):
                    check(w.predict(test[j],cut)==results[name][PACK.size*j:PACK.size*(j+1)],
                          'frozen reverse replay differs')
            check(w.stats(train)==(stats,deps), 'audit updated graph')
        w.send("M\n")
        peak = int(w.receive())
        check(0 < peak < 10*1024**2, 'worker peak')
    metadata = dict(stats=stats, fit_ns=t1-start, predict_ns=t2-t1,
                    total_ns=monotonic_ns()-start, peak_kib=peak,
                    graph=hashlib.sha256(json.dumps(list(deps.items())).encode()).hexdigest())
    return results, metadata


def unpack(raw):
    check(len(raw)==576*PACK.size,'wrong lock size')
    return [(p[4:], p[0]) for p in PACK.iter_unpack(raw)]
