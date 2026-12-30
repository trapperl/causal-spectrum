"""Opt-in synthetic resource measurement for one explicitly chosen batch size.

Only run at a reviewed pin after separate local GPU approval. No recordings,
trained model files, downloads, automatic retries or batch-size search.
"""
import argparse
import copy
from contextlib import contextmanager
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time

if __package__:
    from . import budget175, guard
else:
    import budget175, guard


check = guard.check
SECONDS = 180
OUTPUT = 64 << 10
H = 8


@contextmanager
def watcher(args):
    # No checkpoint slots. Reserve the bounded aggregate and the usual spare
    # space, retain the same RSS, allocator, driver and combined limits.
    out, noise = args.out.absolute(), args.noise.absolute()
    check(out.parent == guard.RUNS and out.name.startswith('175-profile')
          and not any(p.is_symlink() for p in (out, *out.parents))
          and guard.RUNS in noise.parents and '..' not in noise.parts
          and 0 < guard._ordinary(noise) <= args.existing_bytes
          and args.existing_bytes + OUTPUT + guard.RESERVE < guard.DISK175
          and shutil.disk_usage(guard.RUNS).free > OUTPUT + guard.RESERVE)
    digest = guard._digest(noise)
    g = guard.Guard(out, args.pin, args.existing_bytes, digest, gpu=True, slot=budget175.SLOT)
    left = SECONDS - (guard.now()-g.begin)/guard.NS
    check(left > 0 and not signal.getitimer(signal.ITIMER_REAL)[0])
    old = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, left)
    try:
        out.mkdir(mode=0o700, exist_ok=False)
        check(out.stat().st_mode & 0o077 == 0)
        g.check()
        g.thread = threading.Thread(target=g._watch, daemon=True)
        g.thread.start()
        yield g
    finally:
        g._stop.set()
        if g.thread is not None and g.thread.is_alive():
            g.thread.join()
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class CountOnly:
    """Measure torch.save output without retaining or writing a model file."""
    def __init__(self):
        self.total = 0

    def write(self, raw):
        size = memoryview(raw).nbytes
        self.total += size
        check(self.total <= budget175.SLOT)
        return size

    def tell(self):
        return self.total

    def flush(self):
        pass


def synthetic(rng, n):
    import numpy as np

    def packet(*shape):
        return 2*rng.random(shape, dtype=np.float32)-1

    return (packet(n, 16, 3, 96, 96), packet(n, 16, 2000),
            rng.integers(1, 257, (n, 256), np.int64), np.full(n, H, np.int64),
            packet(n, 3, 96, 96), packet(n, 2000))


def populate(worker, batch, rng):
    """Synthetic calibration and XOR rows exercise the five loss paths.

    This is a resource fixture only. No admissions or accuracy are measured.
    """
    import numpy as np
    if __package__:
        from . import growing, memory, roles
    else:
        import growing, memory, roles
    x, s, t = worker.tensors(batch[:3])
    worker.anchor = copy.deepcopy(worker.model.target).eval().requires_grad_(False)
    worker.probes = memory.Probes(worker.anchor.packets(x[:, 0], s[:, 0], t).cpu().numpy())
    worker.graph = memory.Memory(worker.library)
    past, _ = worker.evidence(x, s, t, H, 'full', False)
    for scope, codes in zip(worker.graph.pair(H), past):
        # Three distinct binary spellings guarantee both a same-class pair
        # and a distinct-class pair under XOR. Use visible synthetic bits.
        fields = next(list(fs) for fs in combinations(range(16), 2)
                      if len(np.unique(roles.spell(codes, list(fs)))) >= 3)
        for _ in range(8):
            rows = rng.integers(0, 2, (64, scope.width), np.uint8)
            rows[:, fields] = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (16, 1))
            if scope.width == 73:
                rows[:, -1] = 1
            answers = rng.integers(0, 128, 64, np.uint8)*2
            answers |= rows[:, fields[0]] ^ rows[:, fields[1]]
            scope.hist(rows, answers)
        role = roles.Role(scope.width, fields, 0, [[128, p, 8] for p in (0, 128, 128, 0)],
                          1, -1, 0)
        scope.graph.live.append(role)
        for k in growing.channels(scope.index):
            worker._add(growing.name(scope.index, role, k), .5)


def run(args, g):
    import numpy as np
    import torch
    if __package__:
        from . import net175, objective, schedule175, train175
    else:
        import net175, objective, schedule175, train175

    torch.set_num_threads(1)
    cuda = torch.cuda
    props = cuda.get_device_properties(0)
    check(props.total_memory >= guard.GPU175 and cuda.is_bf16_supported())
    cuda.set_per_process_memory_fraction(guard.ALLOC175/props.total_memory, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed = schedule175.SEED
    rng = np.random.default_rng(seed)
    batch = synthetic(rng, args.batch)
    arms = [train175.arm(i, args.noise, 'cuda', tiny=False) for i in range(2)]
    base = budget175.measure(arms)
    check(all(base[name]['trainable_parameters'] == net175.TRAINABLE
              for name in ('reference', 'enhanced')))
    with torch.no_grad():
        populate(arms[1], batch, rng)
    cuda.synchronize()
    peak = cuda.max_memory_allocated()
    g.check(cuda.max_memory_reserved())
    updates = []
    guard.stage('train')
    for step in (1, 2):
        # Repeat the expensive gradient-norm measurement with resident Adam
        # moments on the second update. Never reset the model or optimizer.
        if step == 2:
            arms[1].balance = objective.Balance()
        for i, worker in enumerate(arms):
            cuda.reset_peak_memory_stats()
            row = dict(step=step, enhanced=bool(i), start_bytes=cuda.memory_allocated())

            def before(*_):
                row['forward_input_bytes'] = cuda.memory_allocated()

            def after(*_):
                # Retained online activations and cast buffers. Temporary
                # kernels, backprop and the optimizer contribute to the peak.
                row['forward_retained_delta_bytes'] = cuda.memory_allocated()-row['forward_input_bytes']

            pre = worker.model.register_forward_pre_hook(before)
            post = worker.model.register_forward_hook(after)
            try:
                start = time.monotonic()
                worker.update(batch, 0, H, collect=bool(i))
                cuda.synchronize()
                row['seconds'] = time.monotonic()-start
            finally:
                pre.remove()
                post.remove()
            check(worker.step == step)
            row.update(peak_allocated_bytes=cuda.max_memory_allocated(),
                       peak_reserved_bytes=cuda.max_memory_reserved())
            peak = max(peak, row['peak_allocated_bytes'])
            g.check(row['peak_reserved_bytes'])
            updates.append(row)
        check(all(arms[1].balance.terms[key]['n'] > 0 for key in objective.NAMES))
    guard.stage('save')
    sink = CountOnly()
    torch.save([a.state_dict() for a in arms], sink)
    cuda.synchronize()
    peak = max(peak, cuda.max_memory_allocated())
    g.check(cuda.max_memory_reserved())
    report = budget175.measure(arms, peak_allocated=peak, peak_reserved=g.peaks['gpu_bytes'])
    check(sink.total > 0 and guard._digest(args.noise) == g.identity['tape'])
    config = arms[1].optimizer.param_groups[0]
    return dict(pin=args.pin, fixture='synthetic_xor', device='cuda', input_seed=seed,
                model_seed=torch.initial_seed(), batch=args.batch, horizon=H,
                visible_ticks=16, side=net175.PIXELS, samples_per_tick=net175.SAMPLES,
                caption_bytes=256, online_dtype='bfloat16', learning_rate=config['lr'],
                weight_decay=config['weight_decay'], allocator_limit_bytes=guard.ALLOC175,
                updates_per_arm=2, base_trainable_parameters=net175.TRAINABLE,
                recalibrate_gradient_weights=True, mathematical_terms=len(objective.NAMES),
                updates=updates, measured=report, arm_archive_bytes=sink.total,
                peaks=g.peaks.copy(), elapsed_s=(guard.now()-g.begin)/guard.NS)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--device', choices=('cuda',), required=True)
    parser.add_argument('--batch', type=int, choices=(8, 16, 32), required=True)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--noise', type=Path, required=True)
    parser.add_argument('--existing-bytes', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    guard.preflight(args.pin)
    guard.stage('sizing')
    with watcher(args) as g:
        report = run(args, g)
        data = json.dumps(report, sort_keys=True, allow_nan=False).encode('ascii')+b'\n'
        check(len(data) < OUTPUT)
        with (g.out/'profile.json').open('xb') as dst:
            check(dst.write(data) == len(data))
            dst.flush()
            os.fsync(dst.fileno())
        print(data.decode('ascii'), end='')
    return 0


if __name__ == '__main__':
    sys.exit(guard.safe(main, diagnostic=True))
