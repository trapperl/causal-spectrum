"""132. Five starts of the 129 decoder, with identical examples and update schedule."""
from hashlib import sha256
from io import BytesIO
from time import perf_counter

import numpy as np

import bridge131
import experiment129 as exp
import network129 as net
import train129 as old
import world129 as world


torch = net.torch
SEEDS = dict(m1=132011, m2=132012, m3=132013, m4=132014, m5=132015)
ROOTS = dict(smoke=16200132, stress=16200133, train=18200132, validation=20200132,
             familiar=23200000, transfer=23200001)
STEPS, BATCH = old.STEPS['decoder'], old.BATCH['decoder']
CHECK, VAL_BATCHES = old.VALIDATE['decoder'], old.VAL_BATCHES['decoder']
PARAMETERS = net.parameters('decoder')


def episode(split, index, batch):
    """Model identity never enters the data generator."""
    if split not in ROOTS or index < 0 or batch < 1:
        raise ValueError('Invalid data stream')
    a, b, c = (np.random.default_rng([ROOTS[split], index, j]) for j in range(3))
    labels = world._hidden(a, batch, split in ('stress', 'transfer'))
    boards, bits = world._boards(b, batch)
    start, commands = world._forecasts(c, (batch,))
    return world.Episode(labels, boards, bits, start, commands)


def signature():
    h = sha256()
    h.update(bridge131.load_table().tobytes())
    for split in ('smoke', 'stress'):
        e = episode(split, 0, BATCH)
        bridge131._hash(h, e.labels, e.boards, e.bits, e.start, e.commands)
    return h.hexdigest()


def construct(name, practice=False, device='cuda'):
    torch.manual_seed(SEEDS[name]+(100 if practice else 0))
    model = net.build('decoder')
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError('Decoder architecture changed')
    return model.to(device)


def update(model, opt, split, index, device='cuda'):
    if split not in ('smoke', 'train'):
        raise ValueError('Evaluation data cannot be used for updates')
    e = episode(split, index, BATCH)
    ev, truth = exp.calibrate(e, device, train_decoder=True)
    return old.update(model, opt, 'decoder', index, ev.features(), truth.float())


def validate(model, split='validation', device='cuda'):
    if split not in ('smoke', 'validation'):
        raise ValueError('Expected practice or validation data')
    model.eval()
    correct = count = 0
    for j in range(VAL_BATCHES):
        e = episode(split, j+(20 if split == 'smoke' else 0), BATCH)
        ev, truth = exp.calibrate(e, device, train_decoder=True)
        hard = exp._predict(model, ev.features()) >= 0
        correct += int(((hard == truth) & ~ev.known).sum().item())
        count += int((~ev.known).sum().item())
    return correct/count


class Predict:
    """Only clamped priors and hard signs leave a frozen decoder."""
    def __init__(self, models, device='cuda'):
        self.models = tuple(models)
        if len(self.models) != len(SEEDS) or any(m.training or any(
                p.requires_grad for p in m.parameters()) for m in self.models):
            raise ValueError('Expected five frozen decoders')
        self.device = device

    def __call__(self, index, known, positive):
        if (not 0 <= index < len(self.models) or known.ndim != 4
                or known.shape[1:] != (24, 24, 2) or positive.shape != known.shape
                or known.dtype != np.bool_ or positive.dtype != np.bool_
                or (positive & ~known).any()):
            raise ValueError('Invalid decoder or evidence')
        k, x = (torch.as_tensor(np.require(a, requirements=['C', 'W']), device=self.device)
                for a in (known, positive))
        logits = exp._predict(self.models[index], exp.Evidence(k, x).features())
        prob = torch.where(k, x.float(), logits.sigmoid())
        hard = torch.where(k, x, logits >= 0)
        return prob.cpu().numpy(), hard.cpu().numpy()


def identity(job, name):
    return dict(name=name, architecture='decoder', commit=job.commit, seed=SEEDS[name],
                data_root=ROOTS['train'], step=STEPS, parameters=PARAMETERS)


def read_export(job, name, row=None):
    """Only load the same verified bytes. A missing row is for interrupted sealing."""
    path = job.out/(name+'.pt')
    if (path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size < 256*2**20):
        raise ValueError('Invalid model file')
    data = path.read_bytes()
    if row is not None and (len(data) != row['bytes'] or sha256(data).hexdigest() != row['sha256']
                            or row['updates'] != STEPS or row['seed'] != SEEDS[name]):
        raise ValueError('Wrong export digest or metadata')
    artifact = torch.load(BytesIO(data), map_location='cpu', weights_only=True)
    weights = artifact.pop('weights')
    if artifact != identity(job, name):
        raise ValueError('Wrong export identity')
    return weights


def restore(job, name, row, device='cuda'):
    weights = read_export(job, name, row)
    model = construct(name, device=device)
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval()


def seal(job, name, row, model):
    if row['updates'] != STEPS or any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError('Incomplete fit or invalid weights')
    weights = model.state_dict()
    filename = name+'.pt'
    path = job.out/filename
    if path.exists() or path.is_symlink():
        # A stop after the atomic rename but before the next checkpoint may
        # leave a complete export beside its exact final optimizer state.
        if not job.resume:
            raise FileExistsError('Duplicate export')
        other = read_export(job, name)
        if set(other) != set(weights) or any(
                other[k].dtype != v.dtype or not torch.equal(other[k], v.cpu()) for k, v in weights.items()):
            raise ValueError('Interrupted export differs from final checkpoint')
        row['bytes'] = path.stat().st_size
    else:
        row['bytes'] = job.export(filename, dict(identity(job, name), weights=weights))
    row['sha256'] = old.fingerprint(path)
    row['worlds_per_s'] = STEPS*BATCH/row['seconds']


def fit(job, report, name, saved, device='cuda'):
    job.stage = 'train-'+name
    row = report['training'].setdefault(name, dict(seed=SEEDS[name], updates=0, seconds=0.,
                                                 loss_sum=0., curve=[]))
    if row['seed'] != SEEDS[name] or 'sha256' in row or not 0 <= row['updates'] <= STEPS:
        raise ValueError('Invalid training record')
    model = construct(name, device=device)
    opt = old.optimizer(model, device == 'cuda')
    if saved is not None:
        if (saved['name'] != name or saved['step'] != row['updates']
                or saved['device'] != device):
            raise ValueError('Checkpoint out of order')
        model.load_state_dict(saved.pop('weights'), strict=True)
        opt.load_state_dict(saved.pop('optimizer'))
        torch.set_rng_state(saved.pop('cpu_rng'))
        if device == 'cuda':
            torch.cuda.set_rng_state(saved.pop('cuda_rng'))
    elif row['updates']:
        raise ValueError('Missing optimizer state')

    def checkpoint():
        current = dict(name=name, step=row['updates'], device=device, weights=model.state_dict(),
                       optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state() if device == 'cuda' else None)
        job.save(dict(report=report, current=current))
        job.partial(report)

    if saved is None:
        checkpoint()
    t = perf_counter()
    for i in range(row['updates'], STEPS):
        job.check()
        loss = update(model, opt, 'train', i, device)
        row.update(updates=i+1, last_loss=loss, loss_sum=row['loss_sum']+loss)
        if (i+1) % 128 == 0:
            old.sample_gpu(row)
        scheduled = (i+1) % CHECK == 0 or i+1 == STEPS
        if scheduled:
            row['curve'].append(dict(step=i+1, lr=old.rate('decoder', i),
                                     unknown_accuracy=validate(model, device=device)))
        if scheduled or job.due() or (i+1) % 128 == 0:
            row['seconds'] += perf_counter()-t
            if scheduled or job.due():
                checkpoint()
            else:
                job.partial(report)
            t = perf_counter()
    seal(job, name, row, model)
    job.save(dict(report=report, current=None))
    job.partial(report)
