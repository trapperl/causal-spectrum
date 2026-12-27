"""Train the integer drawing repair and keep all learned state local."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from .ink_bank import ANIMALS, bank, load_pieces
from .ink_draft import Drafter
from .ink_metrics import copy_stats, gallery, tally
from .ink_repair import FULL, fit
from .ink_roles import load_roles


def _save(path, value):
    # The model has no floating-point path, including the report.
    def check(x):
        if type(x) in (int, str, bool) or x is None:
            return
        if isinstance(x, dict):
            for k, v in x.items():
                if type(k) is not str:
                    raise ValueError('invalid field')
                check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                check(v)
        else:
            raise ValueError('unsupported data in integer record')
    check(value)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, sort_keys=True, separators=(',', ':'), allow_nan=False)
        f.write('\n')


def _ratio(counts):
    numerator = 2 * counts['tp']
    den = numerator + counts['fp'] + counts['fn']
    return numerator, max(den, 1)


def beats(a, b):
    n, d = _ratio(a)
    m, e = _ratio(b)
    return n*e > m*d


def _read(record, view, unavailable):
    node = record['tree']
    used = 0
    while type(node) is list:
        q, no, yes = node
        used += int(q > FULL)
        if q & unavailable and q & (view | unavailable) == q:
            # Claude's stored fallback class for an unseen pair is a guess.
            # Withhold this answer instead of interpreting that guess as data.
            return (0, 0), used, 1
        node = yes if view & q == q else no
    return tuple(record['common'][node]), used, 0


def evaluate(models, train, dev, signals):
    """One masked query per development source and piece, no feedback."""
    names = [*models, 'mode']
    all_masks = {k: Counter() for k in names}
    ink_masks = {k: Counter() for k in names}
    comparison = {k: Counter() for k in names if k != 'repaired'}
    pages = [signals.observation(p) for p in dev]
    for j, rec in enumerate(models['repaired']):
        mask = rec['mask']
        counts = Counter(p & mask for p in train)
        mode = min(counts, key=lambda x: (-counts[x], x))
        # Neither the raw target nor its role is visible to any query.
        blocked = mask
        for flag, origin in signals.sources.items():
            if origin & mask:
                blocked |= flag
        for source, (extended, unavailable) in zip(dev, pages):
            visible = extended & ~blocked
            answers = {'mode': (mode, mask)}
            for name, records in models.items():
                result, role_steps, unknown = _read(records[j], visible, unavailable & ~blocked)
                all_masks[name]['unknown_role_abstentions'] += unknown
                answers[name] = result
                all_masks[name]['role_steps'] += role_steps
                all_masks[name]['used_roles'] += int(bool(role_steps))
            for name, (ink, known) in answers.items():
                result = tally(source, mask, ink, known)
                all_masks[name].update(result)
                if source & mask:
                    ink_masks[name].update(result)
            final, decided = answers['repaired']
            for name, audit in comparison.items():
                prior, was_known = answers[name]
                audit['changed_masks'] += int((prior, was_known) != (final, decided))
                audit['changed_ink_masks'] += int(prior != final)
                audit['recovered_ink'] += (source & final & ~prior).bit_count()
                audit['lost_ink'] += (source & prior & ~final).bit_count()
                audit['new_false_ink'] += (final & ~source & ~prior).bit_count()
                audit['removed_false_ink'] += (prior & ~source & ~final).bit_count()
    for name, totals in all_masks.items():
        if totals['hidden'] != len(dev)*784:
            raise ValueError('support partition did not cover each pixel once')
    return dict(all_masks=all_masks, ink_masks=ink_masks, comparison=comparison)


def _used_signals(records, signals):
    def union(tree):
        if type(tree) is int:
            return 0
        q, no, yes = tree
        return q | union(no) | union(yes)
    seen = 0
    for r in records:
        seen |= union(r['tree'])
    return {bit: value for bit, value in signals.items() if bit & seen}


def _draft(records, signals, train, first_seed, count, folder, arm):
    if signals is not None:
        signals = _used_signals(records, signals)
    relation = Drafter(records, signals=signals)
    if any(not relation.valid(page) for page in train):
        raise ValueError('training page lost by quotient or by role export')
    outcomes = []
    stats = Counter()
    for i in range(count):
        draft, audit = relation.draw(first_seed+i, budget=4096)
        stats.update(audit)
        outcomes.append(draft)
    # None marks a failed search. Keep its original position and do not redraw.
    valid = [x for x in outcomes if x is not None]
    stats.update(copy_stats(valid, train))
    stats.update(attempts=count, failed=count-len(valid))
    _save(folder.joinpath(arm+'-drafts.json'), outcomes)
    return stats, outcomes


def report_decision(reports):
    totals = {arm: Counter() for arm in next(iter(reports.values()))['all_masks']}
    differences = Counter()
    better = 0
    for report in reports.values():
        raw = report['all_masks']
        for k, values in raw.items():
            totals[k].update(values)
        better += int(beats(raw['repaired'], raw['frozen']))
        for name, delta in report['comparison'].items():
            differences[name] += delta['changed_ink_masks']
    comparisons = {k: beats(totals['repaired'], v)
                   for k, v in totals.items() if k != 'repaired'}
    passed = (comparisons['frozen'] and comparisons['scrambled']
              and better >= 6 and differences['frozen'] > 0)
    return dict(aggregate=totals, ink_f1={k: _ratio(x) for k, x in totals.items()},
                strictly_above=comparisons, animals_above_frozen=better,
                changed_ink_masks=differences, masked_repair_gate=passed,
                above_counting=comparisons['mode'],
                above_no_roles=comparisons['no_roles'])


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _checkpoint(models, signals, path):
    # The two source exports remain local alongside this file. Trees use
    # integer leaf row IDs, so loading and replay require no training.
    _save(path, dict(format='ink-153-v1', records=models['repaired'],
                     flags=[[j, r, f] for (j, r), f in signals.flags.items()],
                     signals=[[bit, j, codes] for bit, (j, codes)
                              in signals.signals.items()]))
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if loaded['records'] != models['repaired']:
        raise ValueError('checkpoint replay failure')
    return loaded['records'], {f: (i, codes) for f, i, codes in loaded['signals']}


def run(folder, pieces_file, roles_file, out, revision, smoke=False):
    import numpy as np
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('full git revision required')
    if out.exists():
        raise FileExistsError('refusing to replace a run')
    pieces = load_pieces(pieces_file)
    roles = load_roles(roles_file, pieces)
    data = bank(folder, smoke)
    out.mkdir(parents=True, exist_ok=False)
    first = 153501 if smoke else 153001
    attempts = 1 if smoke else 10
    scores, rows = {}, []
    metadata = dict(revision=revision, python=list(sys.version_info[:3]),
                    numpy=np.__version__, seed=first, smoke=smoke,
                    piece_sha256=_digest(pieces_file), roles_sha256=_digest(roles_file),
                    role_export=roles.metadata, animals=list(ANIMALS))
    _save(out.joinpath('source.json'), metadata)
    for i, animal in enumerate(ANIMALS):
        train, dev = data[animal]
        target = out.joinpath(animal)
        target.mkdir()
        seed = first + 1000*i
        models, training, traces, signals = fit(train, pieces, roles, seed=seed)
        if signals.unknown:
            raise ValueError('a training spelling was absent from the original roles')
        records, flags = _checkpoint(models, signals, target.joinpath('memory.json'))
        _save(target.joinpath('witnesses.json'), traces)
        _save(target.joinpath('evidence.json'), train)
        del traces
        report = evaluate(models, train, dev, signals)
        report.update(training=training, train_sources=len(train),
                      dev_sources=len(dev), first_draft_seed=seed+100,
                      flag_count=len(flags), draws={})
        # Never use the shuffled (potentially inconsistent) rows for drafting.
        # The mode control concerns covered-region recovery only.
        for arm in ('repaired', 'frozen', 'no_roles'):
            summary, drafts = _draft(records if arm == 'repaired' else models[arm],
                                     None if arm == 'no_roles' else flags,
                                     train, seed+100, attempts, target, arm)
            report['draws'][arm] = summary
            # Render every attempt, including failed ones as marked blanks.
            label = animal + ' ' + arm
            rows.append((label, drafts))
        _save(target.joinpath('report.json'), report)
        scores[animal] = report
        print('completed', animal, flush=True)
        del records, models, flags, signals
    gallery(out.joinpath('drafts.svg'), rows)
    result = dict(source=metadata, results=scores, decision=report_decision(scores))
    _save(out.joinpath('summary.json'), result)
    print(json.dumps(result['decision'], sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('folder', 'pieces', 'roles', 'out'):
        parser.add_argument('--'+field, type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.pieces, args.roles, args.out, args.revision, args.smoke)


if __name__ == '__main__':
    main()
