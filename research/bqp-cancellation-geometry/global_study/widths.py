"""Post-score structural audit. Compute the rest of the work schedule without amplitudes."""
import csv
from statistics import median
from experiment import HERE, challenge, fingerprint, sha
from global_measurement import _fold
from bqp_experiment_v5 import decision_polynomial, bitlist, cone


def schedule(poly, live):
    # Primal graph has an edge between any variables sharing a factor.
    graph = {b:set() for b in bitlist(live)}
    for m in poly:
        vs = set(bitlist(m))
        for b in vs:
            graph[b].update(vs-{b})
    while graph:
        key = min(graph,key=lambda b:(len(graph[b]),b))
        scope = graph.pop(key)
        yield 1+len(scope)
        for b in scope:
            graph[b].discard(key)
            graph[b].update(scope-{b})


def run():
    allrows = []
    for line in (HERE/'predictions.sha256').read_text().splitlines():
        digest,name = line.split()
        path = HERE/name
        assert sha(path.read_bytes()) == digest
        data = []
        with path.open() as f, (HERE/(path.stem+'_answers.csv')).open() as answers:
            for pred,actual,(track,n,i,g,o) in zip(csv.DictReader(f),csv.DictReader(answers),
                                                    challenge(path.stem),strict=True):
                if pred['label'] != 'UNRESOLVED':
                    continue
                assert pred['sha256']==fingerprint(g,o)
                assert (actual['track'],int(actual['n']),int(actual['i']))==(track,n,i)
                poly,live,_ = decision_polynomial(cone(g,o),o)
                p,l,_ = _fold(poly,live,{})
                widths = list(schedule(p,l))
                stop = next(j for j,v in enumerate(widths) if v>16)
                assert widths[stop]==int(pred['width'])
                assert sum(1<<k for k in widths[:stop])==int(pred['entries'])
                data.append(dict(cohort=path.stem,n=n,i=i,actual=actual['actual'],
                                 before=pred['entries'],first_blocked=widths[stop],
                                 peak=max(widths),planned=sum(1<<k for k in widths)))
        allrows.extend(data)
        for key in ('peak','planned'):
            a = [row[key] for row in data]
            print(path.stem,len(a),key,'min median max',min(a),median(a),max(a))
    with (HERE/'widths.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(allrows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(allrows)


if __name__=='__main__':
    run()
