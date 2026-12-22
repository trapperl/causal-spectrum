"""Independent replication concentrating the score on fractional promised decisions."""
from fractions import Fraction
from hashlib import sha256
import json
from random import Random

from cancellation_geometry_v70_checks import truth
from cancellation_geometry_v72_checks import checked, timed
from cancellation_geometry_v74 import decide as baseline
from cancellation_geometry_v75 import decide
from cancellation_geometry_v75_checks import diagnostic, single


def cases():
    for j in range(192):
        n = (10,14,18)[j%3]
        key = f'cg75-fractional-v1/{j}/{n}'
        rng = Random(int.from_bytes(sha256(key.encode()).digest(),'big'))
        initial = rng.randrange(1<<n)
        gates = [('H',q) for q in rng.sample(range(n),2+j%2)]
        for t in range(6*n):
            if t in (n,3*n,5*n) or rng.randrange(16)==0:
                gates.append(('H',rng.randrange(n)))
            else:
                name,k = rng.choice([('X',1),('CX',2),('CCX',3),('CCX',3)])
                gates.append((name,*rng.sample(range(n),k)))
        output = rng.choice(gates[-8:])[-1]
        yield key,n,gates,output,initial


def run():
    seen = 0
    for j,(key,n,g,o,a) in enumerate(cases()):
        methods = [('baseline',baseline),('integrated',decide)]
        results = {k:timed(fn,g,o,a) for k,fn in (methods if j%2==0 else methods[::-1])}
        results['one'] = timed(single,g,o,a)
        results['parity'] = timed(diagnostic,g,o,a)
        if results['parity']['label'] not in ('TIMEOUT','ERROR'):
            details = json.loads(results['parity'].pop('route'))
            results['parity']['route'] = details.pop('method')
            results['parity'].update(details)
        p = truth(g,o,a)
        actual = 'NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'GAP'
        for result in results.values():
            checked(result,p,actual)
        qualifies = actual != 'GAP' and 0 < p < 1
        seen += qualifies
        print(json.dumps(dict(key=key,n=n,truth=p,actual=actual,qualifies=qualifies,
                              **results),default=str),flush=True)
        if seen == 16:
            break


if __name__ == '__main__':
    run()
