"""Unscored 062 timing diagnostic on a development library, independent of study runs."""
import argparse
import json
import platform
import signal
from time import perf_counter

import numpy as np

from batch_experiment import Ranker
import carry_hidden as h
from night_run import _env, _resources
from night_store import lock, RUNS


BASE = 15_019_890
REPEATS = 7


def pack(bits):
    """One 48-bit response in a 64-bit word, with the high 16 bits zero."""
    if bits.shape[-1] != 48:
        raise ValueError('Expected 48-bit responses')
    raw = np.zeros((*bits.shape[:-1], 8), dtype=np.uint8)
    raw[..., :6] = np.packbits(bits, axis=-1)
    return raw.view('<i8')[..., 0]


def pop48(x):
    """Count mismatches in nonnegative 48-bit words with integer tensor operations."""
    x = x-((x >> 1) & 0x555555555555)
    x = (x & 0x333333333333)+((x >> 2) & 0x333333333333)
    x = (x+(x >> 4)) & 0x0f0f0f0f0f0f
    x = x+(x >> 8)
    x = x+(x >> 16)
    return (x+(x >> 32)) & 63


def matchers(library, n, torch=None):
    # Keep the same four fixed programs and all 4,096 labels for every matcher.
    tables = library.binary[list(h.FIXED)]
    keys = np.ascontiguousarray(tables.transpose(1, 0, 2)).reshape(len(library.labels), -1)
    dense = 2*keys.astype(np.float32)-1
    packed = pack(tables)
    ids = [np.full(n, j) for j in h.FIXED]
    unit = 4096**2

    def current(data):
        rank = Ranker(torch)
        return sum(h.distances(library, ix, obs, rank, 'binary')
                   for ix, obs in zip(ids, data, strict=True))

    def encode(data):
        return [h.encoded(library, ix, obs, 'binary')
                for ix, obs in zip(ids, data, strict=True)]

    def xor(data):
        out = np.zeros((n, len(keys)), np.int64)
        for table, q in zip(packed, encode(data), strict=True):
            out += np.bitwise_count(pack(q)[:, None] ^ table)
        return out*unit

    # Dot products of signed bits give matches minus mismatches, exactly.
    # The fixed schedule permits concatenating all four pulses before inference.
    if torch is not None:
        weights = torch.from_numpy(dense).to('cuda')
        words = torch.from_numpy(packed).to('cuda')

    def xor_cuda(data):
        q = torch.from_numpy(pack(np.stack(encode(data)))).to('cuda')
        counts = pop48(q[:, :, None] ^ words[:, None, :]).sum(dim=0)
        return counts.cpu().numpy()*unit

    def matmul(data):
        q = 2*np.concatenate(encode(data), axis=1).astype(np.float32)-1
        if torch is None:
            dot = q@dense.T
        else:
            dot = (torch.from_numpy(q).to('cuda')@weights.T).cpu().numpy()
        return ((keys.shape[1]-dot)*.5).astype(np.int64)*unit

    # Different model, same data. A ridge linear readout is a speed and accuracy control.
    design = np.column_stack([keys, np.ones(len(keys))])
    reg = np.eye(design.shape[1])
    reg[-1, -1] = 0.
    coef = np.linalg.solve(design.T@design+reg, design.T@library.labels).astype(np.float32)
    if torch is not None:
        linear = torch.from_numpy(coef).to('cuda')

    def readout(data):
        q = np.column_stack([*encode(data), np.ones(n)]).astype(np.float32)
        if torch is None:
            pred = q@coef
        else:
            pred = (torch.from_numpy(q).to('cuda')@linear).cpu().numpy()
        return np.clip(pred, h.LOW, h.HIGH)

    methods = {'current': current, 'signed_matmul': matmul, 'packed_cpu': xor}
    if torch is not None:
        methods['packed_cuda'] = xor_cuda
    return methods, readout


def benchmark(torch=None):
    lib = h.bank(BASE)
    report = {}
    for n in (1, 128):
        truth = h.targets(BASE, n)
        data = [h.observe(BASE, truth, np.full(n, pulse)) for pulse in h.FIXED]
        methods, linear = matchers(lib, n, torch)
        expected = methods['current'](data)
        for fn in methods.values():
            np.testing.assert_array_equal(fn(data), expected)
        def predict(name):
            if name == 'linear':
                return linear(data)
            return h.estimate(lib.labels, methods[name](data))
        names = [*methods, 'linear']
        results = {}
        times = {name: [] for name in names}
        for name in names:
            pred = predict(name)
            scores = h.metrics(truth, pred)
            results[name] = dict(joint=int(scores['all'].sum()), forecast=int(scores['forecast'].sum()))
        for j in range(REPEATS):
            for name in names[j % len(names):]+names[:j % len(names)]:
                if torch is not None:
                    torch.cuda.synchronize()
                t = perf_counter()
                predict(name)
                if torch is not None:
                    torch.cuda.synchronize()
                times[name].append((perf_counter()-t)*1000)
        for name in names:
            results[name]['median_ms'] = round(float(np.median(times[name])), 5)
        report[str(n)] = results
    return dict(base=BASE, repeats=REPEATS, library=h.BANK, fixed=list(h.FIXED),
                device='cpu' if torch is None else torch.cuda.get_device_name(0),
                python=platform.python_version(), numpy=np.__version__,
                torch=None if torch is None else str(torch.__version__),
                results=report, resources=_resources(torch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--commit')
    args = parser.parse_args()
    if args.cuda:
        signal.alarm(120)
        with lock(RUNS/'carry-cost', RUNS/'.night-gpu.lock'):
            _, gpu = _env({'device': 'cuda'}, args.commit)
            if 'RTX 4090' not in gpu.cuda.get_device_name(0):
                raise RuntimeError('Expected the RTX 4090')
            stats = benchmark(gpu)
    else:
        stats = benchmark()
    print(json.dumps(stats, allow_nan=False, indent=2))
