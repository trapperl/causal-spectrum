"""Score only after publishing the three frozen prediction digests."""
import csv
from collections import Counter
from fractions import Fraction as F
from statistics import median

from experiment import HERE, ROOT, challenge, fingerprint, sha
from score import stream_oracle, phase_oracle, dense, reference, validate


def report(name, data):
    called = [r for r in data if r['probability']]
    error = sum(r['invalid'] for r in data)
    failed = sum(r['label']=='ERROR' for r in data)
    methods = Counter(r['method'] for r in data)
    promised = [r for r in data if r['actual']!='GAP']
    good = sum(bool(r['probability']) and not r['invalid'] for r in promised)
    miss = sum(r['label']=='UNRESOLVED' for r in promised)
    wrong = sum(r['invalid'] for r in promised)
    print(name,len(data),len(promised),good,miss,wrong,len(data)-len(promised),
          len(called)-error,error,failed,methods['commuting'],methods['contraction'],
          methods['limit'])
    return good==len(promised)>0 and error==failed==0


def metrics(name, rows):
    measured = [r for r in rows if r['peak_KiB']]
    if measured:
        ms = [float(r['wall_ms']) for r in measured]
        rss = [int(r['peak_KiB']) for r in measured]
        print(name,len(measured),round(median(ms),3),round(max(ms),3),round(max(rss)/1024,2),
              max(int(r['triples'] or 0) for r in measured),
              max(int(r['checks'] or 0) for r in measured),
              max(int(r['entries'] or 0) for r in measured))


def run():
    with (ROOT/'scaling_challenge/scores.csv').open() as f:
        originals = {(r['track'],int(r['n']),int(r['i'])): r for r in csv.DictReader(f)}
    predictions = {}
    for line in (HERE/'predictions.sha256').read_text().splitlines():
        digest,name = line.split()
        path = HERE/name
        assert sha(path.read_bytes()) == digest
        with path.open() as f:
            predictions[path.stem] = list(csv.DictReader(f))
        print('Verified',path.name,digest)
    assert {key:len(rows) for key,rows in predictions.items()} == dict(replay=440,fresh=440,mix=96)
    validate((HERE/'seed.txt').read_text().strip())
    for kind,rows in predictions.items():
        checks = 0
        for row,(track,n,i,g,o) in zip(rows,challenge(kind),strict=True):
            key = track,n,i
            assert (row['track'],int(row['n']),int(row['i']))==key
            assert row['sha256']==fingerprint(g,o) and int(row['gates'])==len(g)
            if kind=='replay':
                old = originals[key]
                assert row['sha256']==old['sha256']
                p = F(old['probability'])
            elif track in ('mix','dense'):
                p = dense(g,n,o)
                if n<=12:
                    assert p == reference(g,o)[0]
                    checks += 1
            elif track=='stream':
                p = stream_oracle(g,n,o)[0]
            else:
                p = phase_oracle(g,n,o)[0]
            assert 0<=p<=1
            label = 'NO' if 3*p<=1 else 'YES' if 3*p>=2 else 'GAP'
            if row['probability']:
                invalid = F(row['probability'])!=p or row['label']!=label
            else:
                invalid = row['label'] not in ('UNRESOLVED','ERROR')
            row.update(actual=label,reference=str(p),invalid=int(invalid))
        print('Dense independent cross-checks',kind,checks)
        with (HERE/(kind+'_answers.csv')).open('w') as f:
            keys = ['track','n','i','reference','actual','invalid']
            writer = csv.DictWriter(f,keys,extrasaction='ignore',lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print('cohort total promised right missed wrong gap exact invalid failures commuting contraction limit')
        passed = report(kind,rows)
        for track in sorted({r['track'] for r in rows}):
            group = [r for r in rows if r['track']==track]
            report(track,group)
            for size in sorted({int(r['n']) for r in group}):
                subset = [r for r in group if int(r['n'])==size]
                passed &= report(track+'-'+str(size),subset)
        print('Complete pass',kind,passed)
        print('metric N median-wall-ms max-wall-ms peak-MiB max-CCX max-checks max-bucket-entries')
        metrics(kind,rows)
        for track in sorted({r['track'] for r in rows}):
            group = [r for r in rows if r['track']==track]
            metrics(track,group)
            if track in ('phase','stream','control'):
                metrics(track+'-1000',[r for r in group if r['n']=='1000'])
    replay = predictions['replay']
    changes = Counter((originals[r['track'],int(r['n']),int(r['i'])]['result'],
                       'exact' if r['probability'] and not r['invalid'] else r['label'])
                      for r in replay if r['actual']!='GAP')
    print('Paired promised outcomes',dict(changes))
    print('Number of shared circuit hashes between original and fresh',
          len({r['sha256'] for r in replay} & {r['sha256'] for r in predictions['fresh']}))


if __name__=='__main__':
    run()
