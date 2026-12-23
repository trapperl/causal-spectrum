"""070. Canonical MNIST, or synthetic IDX fixtures for development only."""
import gzip
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np


# CVDF mirror. Compressed sizes and SHA-256 from TensorFlow Datasets
# https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/mnist.txt
# Source blob 01078e16a322137f36305d08c539da495f58ac15.
FILES = {
    'train-images-idx3-ubyte.gz': (9912422, '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609'),
    'train-labels-idx1-ubyte.gz': (28881, '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'),
    't10k-images-idx3-ubyte.gz': (1648877, '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'),
    't10k-labels-idx1-ubyte.gz': (4542, 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'),
}
DATA = Path(__file__).resolve().parents[1] / 'runs' / 'mnist'
SIZES = {'smoke': (640, 160), 'pilot': (4000, 800), 'full': (60000, 10000)}


def _staged():
    """Read pinned regular files only. Authenticate all four before inflating any."""
    if DATA.parent.is_symlink() or DATA.is_symlink():
        raise ValueError('Expected real directories under runs/mnist')
    packed = {}
    for name, (size, digest) in FILES.items():
        path = DATA / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing or linked MNIST file under runs/mnist: '+name)
        if path.stat().st_size != size:
            raise ValueError('Wrong compressed size for '+name)
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError('Wrong SHA-256 for '+name)
        packed[name] = payload
    return {name: gzip.decompress(data) for name, data in packed.items()}


def _idx(raw, n, images):
    header = struct.pack('>4I', 2051, n, 28, 28) if images else struct.pack('>2I', 2049, n)
    if not raw.startswith(header) or len(raw) != len(header)+n*(784 if images else 1):
        raise ValueError('Unexpected IDX header, dimensions or payload size')
    values = np.frombuffer(raw, np.uint8, offset=len(header))
    if images:
        return (values.reshape(n, 784) >= 128).astype(np.uint8)
    if values.max() >= 10:
        raise ValueError('Invalid digit in labels')
    return values


def _fixture(seed, sizes):
    """No handwritten digits here. Shared random templates, independent noisy samples."""
    rng = np.random.default_rng([seed, 7001])
    templates = rng.integers(0, 2, (10, 8, 8), dtype=np.uint8)
    glyphs = np.pad(templates.repeat(3, 1).repeat(3, 2), ((0, 0), (2, 2), (2, 2)))
    raw = {}
    for i, (tag, n) in enumerate(zip(('train', 't10k'), sizes, strict=True)):
        rng = np.random.default_rng([seed, 7002+i])
        y = rng.permutation(np.arange(n) % 10).astype(np.uint8)
        noise = rng.integers(0, 100, (n, 28, 28), dtype=np.uint8) < 5
        x = (glyphs[y] ^ noise)*255
        raw[tag+'-images-idx3-ubyte.gz'] = struct.pack('>4I', 2051, n, 28, 28)+x.tobytes()
        raw[tag+'-labels-idx1-ubyte.gz'] = struct.pack('>2I', 2049, n)+y.tobytes()
    return raw


def _groups(seed):
    pixels = np.arange(784).reshape(28, 28)
    groups = [tuple(pixels[i:i+4, j:j+4].ravel().tolist())
              for i in range(0, 25, 3) for j in range(0, 25, 3)]
    rng = np.random.default_rng([seed, 7004])
    for _ in range(2):
        scatter = rng.permutation(pixels[2:26, 2:26].ravel()).reshape(32, 18)
        groups.extend(tuple(g) for g in scatter.tolist())
    return groups


def _centroid(x, y, test):
    """Round class means to 1/255, then minimize integer squared distance."""
    distances = []
    q = test.astype(np.int32)*255
    for label in range(10):
        members = x[y == label]
        n = len(members)
        if not n:
            raise ValueError('All classes required for the centroid control')
        center = (members.sum(0, dtype=np.int32)*255 + n//2)//n
        distances.append(np.square(q-center).sum(1, dtype=np.int32))
    return np.argmin(distances, axis=0)


def _report(truth, answers, scored):
    n = len(truth)
    results, hits, pairs = {}, {}, {}
    for name, labels in answers.items():
        if labels.shape != (n,) or labels.dtype.kind not in 'iu' or labels.min() < 0 or labels.max() > 9:
            raise ValueError('Expected one digit per image')
        hits[name] = labels == truth
        confusion = np.bincount(10*truth.astype(np.int64)+labels.astype(np.int64),
                                minlength=100).reshape(10, 10)
        results[name] = dict(correct=int(hits[name].sum()), accuracy=float(hits[name].mean()),
                             confusion_truth_by_prediction=confusion.tolist(),
                             prediction_sha256=sha256(labels.astype(np.uint8).tobytes()).hexdigest())
    for control in ('single', 'shuffled', 'centroid'):
        d = hits['joint'].astype(np.int8)-hits[control]
        gain = float(d.mean())
        se = float(d.std(ddof=1)/np.sqrt(n))
        pairs[control] = dict(joint_only=int((d == 1).sum()), control_only=int((d == -1).sum()),
                              gain=gain, se=se)
    decision = None
    if scored:
        accuracy = results['joint']['accuracy']
        decision = dict(at_least_85=accuracy >= .85, stretch_90=accuracy >= .90,
                        beats_controls={k: r['gain'] > 2*r['se'] for k, r in pairs.items()})
        decision['passed'] = decision['at_least_85'] and all(decision['beats_controls'].values())
    return dict(methods=results, paired_vs_joint=pairs, decision=decision)


def run(stage, seed, fit):
    n, m = SIZES[stage]
    scored = stage == 'full'
    raw = _staged() if scored else _fixture(seed, (n, m))
    x = _idx(raw['train-images-idx3-ubyte.gz'], n, True)
    y = _idx(raw['train-labels-idx1-ubyte.gz'], n, False)
    query = _idx(raw['t10k-images-idx3-ubyte.gz'], m, True)
    groups = _groups(seed)
    singles = [(i,) for i in range(784)]
    shuffled = np.random.default_rng([seed, 7005]).permutation(y)
    answers = {}
    for name, labels, tables in [('joint', y, groups), ('single', y, singles),
                                 ('shuffled', shuffled, groups)]:
        model = fit(name, x, labels, tables, 2, 10)
        votes = model.scores(query)
        if votes.shape != (m, 10) or votes.dtype != np.int64:
            raise ValueError('Expected 10 int64 scores per image')
        answers[name] = votes.argmax(1)
        del model
    answers['centroid'] = _centroid(x, y, query)
    # Test labels enter the calculation only after all four answers have been frozen.
    truth = _idx(raw['t10k-labels-idx1-ubyte.gz'], m, False)
    return dict(dataset='MNIST' if scored else 'synthetic IDX fixture', train=n, test=m,
                idx_sha256={k[:-3]: sha256(v).hexdigest() for k, v in raw.items()},
                pixel_threshold_inclusive=128, patch_width=4, patch_stride=3,
                scatter_passes=2, scatter_width=18, scatter_center_width=24,
                joint_tables=len(groups), single_tables=len(singles),
                **_report(truth, answers, scored))
