"""131. Read the two final 129 exports and preserve their prediction rules."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import experiment129 as exp
import network129 as net
import train129 as train


COMMIT = 'b9fa4925d61a1587f4b554f3c69c84186c2febd2'
SUMMARY = Path('results/129-rank/summary.json')
INPUT = Path('runs/131-input')
NAMES = net.NAMES


def _identity(name):
    if name not in NAMES:
        raise ValueError('Unknown 129 export')
    run = json.loads(SUMMARY.read_bytes())
    if (run['commit'] != COMMIT or run['status'] != 'complete'
            or run['stage'] != 'complete' or run['settings'] != train.settings()
            or any(run['training'][n]['updates'] != train.STEPS[n] for n in NAMES)):
        raise ValueError('Expected the completed 129 run')
    row = run['training'][name]
    return dict(name=name, commit=COMMIT, step=train.STEPS[name],
                decoder_sha256=run['training']['decoder']['sha256'] if name == 'ranker' else None,
                sha256=row['sha256'], bytes=row['bytes'], parameters=net.parameters(name),
                seed=train.SEEDS[name])


def _read(name):
    expected = _identity(name)
    path = INPUT/(name+'.pt')
    if (INPUT.parent.is_symlink() or INPUT.is_symlink() or path.is_symlink()
            or not path.is_file() or path.stat().st_size != expected['bytes']):
        raise ValueError('Expected a local copy of the 129 export')
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected['sha256']:
        raise ValueError('Wrong 129 export digest')
    return expected, data


def verify(name):
    """Verify the whole file against the pinned summary without deserializing."""
    return _read(name)[0]


def load(name, device):
    """Load only the verified bytes. Bind the ranker to its exact training decoder."""
    if device not in ('cpu', 'cuda'):
        raise ValueError('Expected cpu or cuda')
    expected, data = _read(name)
    artifact = net.torch.load(BytesIO(data), map_location='cpu', weights_only=True)
    del data
    keys = {'name', 'step', 'commit', 'decoder_sha256'}
    if set(artifact) != keys | {'weights'} or any(artifact[k] != expected[k] for k in keys):
        raise ValueError('Wrong 129 export identity or decoder dependency')
    model = net.build(name)
    if sum(p.numel() for p in model.parameters()) != expected['parameters']:
        raise ValueError('Wrong 129 architecture')
    model.load_state_dict(artifact['weights'], strict=True)
    return model.requires_grad_(False).eval().to(device)


class Predict:
    """NumPy observations in, NumPy decisions out. Only 129's networks see CUDA."""
    def __init__(self, device='cuda'):
        self.device = device
        self.decoder = load('decoder', device)
        self.ranker = load('ranker', device)

    def _tensor(self, x):
        return net.torch.as_tensor(np.require(x, requirements=['C', 'W']), device=self.device)

    def _evidence(self, known, positive):
        if (known.ndim != 4 or known.shape[1:] != (net.SIDE, net.SIDE, 2)
                or not len(known) or positive.shape != known.shape
                or known.dtype != np.bool_ or positive.dtype != np.bool_
                or (positive & ~known).any()):
            raise ValueError('Expected two certified Boolean directions per site')
        return exp.Evidence(self._tensor(known), self._tensor(positive))

    def decode(self, known, positive):
        """Prior for selection, with sigmoid in FP32 and certified bits clamped."""
        ev = self._evidence(known, positive)
        p = exp._predict(self.decoder, ev.features()).sigmoid()
        return net.torch.where(ev.known, ev.positive.float(), p).cpu().numpy()

    def complete(self, known, positive):
        """Threshold the original logits directly, avoiding roundoff around 0.5."""
        ev = self._evidence(known, positive)
        logits = exp._predict(self.decoder, ev.features())
        return net.torch.where(ev.known, ev.positive, logits >= 0).cpu().numpy()

    def rank(self, known, positive, prior, boards, bits):
        """Rank exactly the 32 pre-reply menu boards using the 129 feature order."""
        ev = self._evidence(known, positive)
        size = (len(known), exp.QUESTIONS)
        if (prior.shape != known.shape or prior.dtype != np.float32
                or not ((prior >= 0) & (prior <= 1)).all()
                or not np.array_equal(prior[known], positive[known])
                or boards.shape != (*size, net.SIDE, net.SIDE) or boards.dtype != np.bool_
                or bits.shape != size or not np.isin(bits, (0, 1)).all()):
            raise ValueError('Invalid prior or candidate menu')
        torch = net.torch
        common = torch.cat((ev.features(), self._tensor(prior)), dim=-1)
        common = common[:, None].expand(-1, exp.QUESTIONS, -1, -1, -1)
        placed = exp.physics.observed(self._tensor(boards), self._tensor(bits))
        features = torch.cat((common, placed.float()), dim=-1)
        # Only the learned column is used. The other columns are supplied by
        # the NumPy menu separately and never enter the network.
        zero = torch.zeros(len(known), dtype=torch.long, device=self.device)
        controls = dict(count=zero, variance=zero, random=zero)
        indices = exp.select(self.ranker, features, controls)
        return indices[:, exp.POLICIES.index('learned')].cpu().numpy()


def parity():
    """Repeat all 129 FP32 network and exact discrete CPU/CUDA checks."""
    return dict(network_max_abs=net.parity(), motion=exp.physics.parity(),
                menu=exp.menu.parity(), trajectories=exp.parity())
