"""Post-test oracle for the choice of basis witness on unplanted direct circuits."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from cancellation_geometry_v70_checks import integer_state, truth
from cancellation_geometry_v72 import push_bits
from cancellation_geometry_v73 import cuts, projected_mass
from cancellation_geometry_v73_checks import cases


def run():
    path = Path(__file__).with_name('cancellation_geometry_v73_confirmation.jsonl')
    rows = {r['key']: r for r in map(json.loads, path.read_text().splitlines())
            if r['form'] == 'original' and r['actual'] != 'GAP'
            and r['kind'] in ('direct', 'sparse H direct')}
    for key, n, _, form, gates, output, initial in cases():
        if form != 'original' or key not in rows:
            continue
        actual = rows[key]['actual']
        correct_bit = int(actual == 'YES')
        attempts = []
        for i in cuts(gates):
            state, h = integer_state(gates[:i],output,initial)
            den = 1 << h
            counts = Counter()
            heavy = []
            for z, amp in enumerate(state.flat):
                numerator = int(amp)**2
                if numerator:
                    counts[numerator] += 1
                if 3*numerator > den:
                    heavy.append((z, Fraction(numerator,den)))
            total = size = 0
            for numerator, count in sorted(counts.items(), reverse=True):
                need = (den - 3*total) // (3*numerator) + 1
                if need <= count:
                    size += need
                    break
                total += count * numerator
                size += count
            skeleton = push_bits(initial,[g for g in gates[:i] if g[0] != 'H'])
            endpoints = []
            for z, m in heavy:
                q = truth(gates[i:], output, z)
                side = projected_mass(m,q if correct_bit else 1-q)
                exact = Fraction(rows[key]['truth'])
                assert side <= (exact if correct_bit else 1-exact)
                endpoints.append(dict(z=z,m=m,q=q,bound=side,certifies=(side>Fraction(1,3)),
                                      input_guess=(z==initial),classical_guess=(z==skeleton)))
            attempts.append(dict(cut=i,max_m=Fraction(max(counts),den),
                                 minimum_pool_size=size,heavy=endpoints))
        print(json.dumps(dict(key=key,n=n,actual=actual,attempts=attempts),default=str),flush=True)


def boundaries():
    """Compare the recovered cut against the withheld construction boundary."""
    from cancellation_geometry_v74 import cut_plan, dependency_order
    expected = {}
    for key, _, kind, form, gates, _, _ in cases('cg74-blind-v1',(18,)):
        if not kind.startswith('buried'):
            continue
        if form == 'original':
            suffix_length = 15 + int(key.rsplit('/',1)[1]) % 2
            parts = [gates[:-suffix_length],gates[-suffix_length:]]
            expected[key] = [[part[i] for i in dependency_order(part)[1]] for part in parts]
        prefix, suffix, score = cut_plan(gates)
        actual = [[part[i] for i in dependency_order(part)[1]] for part in (prefix,suffix)]
        exact = expected[key] == actual
        print(json.dumps(dict(key=key,form=form,matched_both_parts=exact,
                              prefix=len(prefix),suffix=len(suffix),score=score)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--boundaries',action='store_true')
    if parser.parse_args().boundaries:
        boundaries()
    else:
        run()
