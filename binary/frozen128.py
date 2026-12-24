"""Read the sealed 126 exports, with the published run as the identity check."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import network126 as net
import train126 as train


COMMIT = 'f1e38374ee6171f2681f9e56ab84ccc1096410fb'
SUMMARY = Path('results/126-inquiry/summary.json')
INPUT = Path('runs/128-input')
NAMES = train.ORDER


def _identity(name):
    if name not in NAMES:
        raise ValueError('Unknown 126 export')
    run = json.loads(SUMMARY.read_bytes())
    row = run['training'][name]
    if (run['commit'] != COMMIT or run['status'] != 'complete'
            or run['settings'] != train.settings() or row['updates'] != train.STEPS):
        raise ValueError('Expected the completed 126 run')
    return dict(name=name, commit=COMMIT, step=train.STEPS, sha256=row['sha256'],
                bytes=row['bytes'], parameters=net.parameters(name), seed=train.SEEDS[name])


def _read(name):
    expected = _identity(name)
    path = INPUT/(name+'.pt')
    if (INPUT.parent.is_symlink() or INPUT.is_symlink() or path.is_symlink()
            or not path.is_file() or path.stat().st_size != expected['bytes']):
        raise ValueError('Expected an unmodified local copy of the 126 export')
    # Deserialize exactly the bytes whose digest matched, without reopening.
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected['sha256']:
        raise ValueError('Wrong 126 export digest')
    return expected, data


def verify(name):
    """Return identity metadata only after matching the full local file."""
    return _read(name)[0]


def load(name, device):
    """Strictly restore a verified export on CPU, then move the frozen model."""
    if device not in ('cpu', 'cuda'):
        raise ValueError('Expected cpu or cuda')
    expected, data = _read(name)
    artifact = net.torch.load(BytesIO(data), map_location='cpu', weights_only=True)
    del data
    if (set(artifact) != {'commit', 'step', 'name', 'weights'}
            or any(artifact[k] != expected[k] for k in ('commit', 'step', 'name'))):
        raise ValueError('Wrong 126 export identity')
    model = net.build(name)
    if sum(p.numel() for p in model.parameters()) != expected['parameters']:
        raise ValueError('Wrong architecture')
    model.load_state_dict(artifact['weights'], strict=True)
    return model.requires_grad_(False).eval().to(device)


def infer(model, context, device):
    """Same BF16 autocast and FP32 sigmoid as 126 on CUDA. FP32 throughout on CPU."""
    if device == 'cuda':
        p = train.inference(model)(context)
    elif device == 'cpu':
        with net.torch.inference_mode():
            p = model.eval()(net.torch.from_numpy(context).float()).float().sigmoid().numpy()
    else:
        raise ValueError('Expected cpu or cuda')
    if p.shape != (*context.shape[:3], 2) or not np.isfinite(p).all():
        raise FloatingPointError('Invalid 126 predictions')
    return p


def parity():
    """Repeat the 126 tiny FP32 spatial and transformer checks on smoke inputs."""
    return train.parity()
