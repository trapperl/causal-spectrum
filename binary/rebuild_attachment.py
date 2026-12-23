"""Recreate 011's frozen visual attachment on CPU from a screened run summary."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import bridge_experiment as study
import bridge_jepa
import bridge_verify as replay


def rebuild(summary_path, output):
    """Validate block zero before publishing the archive locally under runs/."""
    summary_path = Path(summary_path)
    report = replay._read(summary_path)
    _, machines, steps, base = replay._validate(report)
    model = replay._read(summary_path.with_name('model.json'))
    if study.fingerprint(model) != report['model_digest']:
        raise ValueError('Adjacent model.json differs from the published digest')
    output = bridge_jepa._local(output)
    if output.exists():
        raise FileExistsError('Choose a new output path')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Train locally without loading any external network weights.
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder)/'attachment.npz'
        record, _ = study.block(base, machines, steps, export=tmp)
        if record['model'] != model or study.fingerprint(record['core']) != report['block_digests'][0]:
            raise ValueError('First discrete model or scores differ')
        sizes = replay.denominators(record)
        if sizes != report['block_denominators'][0]:
            raise ValueError('Unexpected replay denominator')
        worst = 0.
        for col, actual, expected, n in zip(study.COLUMNS, record['scores'],
                                            report['block_scores'][0], sizes):
            difference = abs(actual-expected)
            if (difference and col in study.CORE_COLUMNS) or 100*difference > n:
                raise ValueError(f'Outside replay tolerance for {col}')
            worst = max(worst, 100*difference/n)
        bridge_jepa.load(tmp)
        # Atomic, with no possibility of overwriting an existing artifact.
        output.hardlink_to(tmp)
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True,
                        help='New file under runs/ with extension .npz')
    args = parser.parse_args()
    try:
        error = rebuild(args.summary, args.out)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f'Exported verified attachment. Maximum score difference {error:.6f} pp.')


if __name__ == '__main__':
    main()
