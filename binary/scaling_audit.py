"""060. Preserve the continuous exponents and paired outcomes, without replaying control."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np

from glide_experiment import fingerprint
from glide_verify import _read
from night_store import restore, RUNS
from scaling_control import METHODS, SPLITS, TOTAL, discovered, powers
from scaling_data import split, TARGET
from scaling_experiment import SUITE
from scaling_fit import Scaling
from study_review import validate


def unpack(tape):
    q = np.frombuffer(b64decode(tape['angles'], validate=True), '<i2').reshape(TOTAL+1, 2)/10000.
    u = np.frombuffer(b64decode(tape['motor'], validate=True), 'i1')/4.
    if (u.shape != (TOTAL,) or abs(u).max() > 5.
            or not np.allclose(q[0], [np.pi, 0.], atol=.00006)):
        raise ValueError('Corrupt first swing')
    return q, u


def validate_model(model):
    """Check the deployable learner and both unedited trajectory banks."""
    if model['study'] != '060' or model['target_probes'] != 0:
        raise ValueError('Bad experiment or warm start')
    _, source, targets = split(model['base'])
    np.testing.assert_allclose(source, model['source'], rtol=0., atol=1.e-12)
    learner = Scaling(**model['family'])
    if powers(learner) != model['evidence']['powers'][0]:
        raise ValueError('Exponents differ from exported learner')
    for target in targets:
        learner.predict(target)
    flight = model['flight']
    if (flight['methods'] != list(METHODS[:2]) or flight['dt'] != .02
            or len(flight['tapes']) != 2):
        raise ValueError('Unexpected flight bank')
    for bank in flight['tapes']:
        if len(bank) != TARGET:
            raise ValueError('Missing first swing')
        for tape in bank:
            unpack(tape)


def verify_evidence(summary, model, evidence):
    """Rebuild the family-level rule, held-out response and first-try counts."""
    cfg = summary['identity']['settings']
    rows = evidence['families']
    if (len(rows) != cfg['blocks'] or evidence['model_digest'] != fingerprint(model)
            or evidence['digest'] != fingerprint(rows) or rows[0] != model['evidence']
            or model['base'] != cfg['base']):
        raise ValueError('Wrong evidence, model or family count')
    validate_model(model)
    for i, row in enumerate(rows):
        base = cfg['base']+i*cfg['stride']
        if row['base'] != base or set(row['settled']) != set(METHODS):
            raise ValueError('Wrong family or methods')
        targets = np.asarray(row['targets'])
        np.testing.assert_allclose(targets, split(base)[2], rtol=0., atol=1.e-12)
        scores = dict(zip(summary['score_columns'], summary['block_scores'][i], strict=True))
        for k, value in zip(('learned', 'shuffled'), row['powers'], strict=True):
            if value is not None and (np.shape(value) != (2,) or not np.isfinite(value).all()):
                raise ValueError('Invalid exponent pair')
            if scores['exponents/'+k] != int(discovered(value)):
                raise ValueError('Incorrect scaling count')
        errors = np.array(row['torque_error'])
        if (errors.shape != (TARGET,) or not np.isfinite(errors).all() or errors.min() < 0.
                or scores['response/learned'] != int(np.sum(errors <= .02))):
            raise ValueError('Incorrect torque response count')
        for name, bits in row['settled'].items():
            if len(bits) != TARGET or not all(type(v) is bool for v in bits):
                raise ValueError('Missing target result')
            for group, subset in dict(settle=slice(None), **SPLITS).items():
                if scores[group+'/'+name] != sum(bits[subset]):
                    raise ValueError('Incorrect first-try count')
    return rows


def collect(folder, commit):
    summary, smoke, model = [_read(folder/(k+'.json')) for k in ('summary', 'smoke', 'model')]
    cfg = validate(SUITE, summary, smoke, model, commit)
    if cfg['study'] != '060':
        raise ValueError('Unexpected study')
    families = []
    for i in range(cfg['blocks']):
        item = restore(folder/f'block-{i:04d}.gz')
        row = item['data']
        if (item['plan'] != summary['plan'] or item['index'] != i
                or row['scores'] != summary['block_scores'][i]
                or row['fixture'] != summary['block_digests'][i]
                or row['sizes'] != summary['denominators']):
            raise ValueError('Wrong checkpoint')
        validate_model(row['model'])
        families.append(row['model']['evidence'])
    obj = dict(families=families, digest=fingerprint(families), model_digest=fingerprint(model))
    verify_evidence(summary, model, obj)
    body = json.dumps(obj, allow_nan=False, indent=2)+'\n'
    if len(body.encode()) > 128*1024:
        raise ValueError('Evidence exceeds 128 KiB')
    with (folder/'evidence.json').open('x', encoding='utf-8') as f:
        f.write(body)
    print('Checked', len(families), 'family records', obj['digest'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    folder = args.out.resolve()
    if not folder.is_relative_to(RUNS) or folder == RUNS:
        parser.error('Choose the 060 run under runs/')
    collect(folder, args.commit)
