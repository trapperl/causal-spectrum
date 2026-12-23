"""Paired simulations with a fixed registry, exact ranking and sampled CPU review.

Extends the independent-block design of 035–044. A Suite owns its seed range,
source hashes, fixture file and studies. Previous runs keep their own code.
"""
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter, process_time

from batch_experiment import Ranker
from glide_experiment import fingerprint, fixture, _paired
from inquiry_run import LIMIT, check_model
from night_run import CAP, WATCHDOG
from world_run import timing_sample


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Suite:
    modules: dict
    reference: Path
    seed_offset: int
    sources: tuple

    @property
    def studies(self):
        return tuple(self.modules)

    def source_hash(self):
        return fingerprint({name: sha256((ROOT/name).read_bytes()).hexdigest()
                            for name in self.sources})

    def module(self, study):
        if study not in self.modules:
            raise ValueError('Unknown study')
        return import_module(self.modules[study])

    def settings(self, study, profile):
        if study not in self.modules or profile not in ('pilot', 'overnight'):
            raise ValueError('Unknown study or profile')
        main = (int(study)+self.seed_offset)*100_000
        pilot = profile == 'pilot'
        return dict(study=study, profile=profile, device='cpu' if pilot else 'cuda',
                    training_device='cpu', blocks=2 if pilot else 16, machines=32 if pilot else 128,
                    base=main-500 if pilot else main, stride=100, smoke_base=main-200,
                    smoke_machines=16, timing_base=main-(600 if pilot else 100),
                    limit_seconds=LIMIT, checkpoint_timeout_seconds=WATCHDOG,
                    cuda_allocator_bytes=CAP)

    def groups(self, study):
        return self.module(study).GROUPS[study]

    def columns(self, study):
        return [g+'/'+m for g, methods in self.groups(study).items() for m in methods]

    def costs(self, study):
        return 625 + self.module(study).comparisons(study)

    def truth(self, study):
        """Rebuild the small planning fixture using the CPU oracle."""
        cfg = self.settings(study, 'pilot')
        n = cfg['smoke_machines']
        return dict(digest=fingerprint(fixture(cfg['smoke_base'], n)), comparisons=n*self.costs(study))

    def block(self, study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
        experiment = self.module(study)
        if type(n) is not int or n < 16 or n % 16:
            raise ValueError('Expected a positive multiple of 16')
        guard()
        if torch is not None:
            torch.cuda.synchronize()
        start, cpu = perf_counter(), process_time()
        core = fixture(base, n, torch, verify)
        tick = perf_counter()
        rank = Ranker(torch, verify)
        totals, model = experiment.run(study, base, n, rank, guard, trace=trace)
        if torch is not None:
            torch.cuda.synchronize()
        stop = perf_counter()
        timing = timing_sample(dict(fit=stop-tick-rank.seconds, planning=rank.seconds,
                                    other=tick-start), stop-start, process_time()-cpu)
        guard()
        check_model(model)
        if set(totals) != set(self.groups(study)) or any(
                set(totals[g]) != set(ms) for g, ms in self.groups(study).items()):
            raise ValueError('Unexpected measurement schema')
        names = self.columns(study)
        cells = [totals[g][m] for g, ms in self.groups(study).items() for m in ms]
        data = dict(study=study, base=base, n=n, fixture=fingerprint(core),
                    comparisons=core['count']+rank.count, model=model, timing=timing,
                    scores=[t['correct'] for t in cells], sizes=[t['n'] for t in cells])
        if (rank.count <= 0 or data['comparisons'] != n*self.costs(study)
                or len(set(names)) != len(names)):
            raise ValueError('Invalid candidate count or duplicate scores')
        self.decode(study, data['scores'], data['sizes'])
        return data

    def decode(self, study, scores, sizes):
        names = self.columns(study)
        if len(scores) != len(names) or len(sizes) != len(names):
            raise ValueError('Missing scores or denominators')
        totals = {}
        for col, value, size in zip(names, scores, sizes):
            if type(value) is not int or type(size) is not int or size < 1 or not 0 <= value <= size:
                raise ValueError('Invalid cell counts')
            g, m = col.split('/')
            row = totals.setdefault(g, {})
            if row and size != next(iter(row.values()))['n']:
                raise ValueError('Mismatched paired denominators')
            row[m] = dict(correct=value, n=size)
        return totals

    def aggregate(self, study, scores, sizes):
        """Reconstruct every cell and paired comparison from integer counts."""
        names = self.columns(study)
        count = len(scores)
        for row in scores:
            self.decode(study, row, sizes)
        if not count:
            return dict(totals={}, rates={}, paired={})
        totals = self.decode(study, [sum(col) for col in zip(*scores)], [n*count for n in sizes])
        rates = {g: {m: round(t['correct']/t['n'], 8) for m, t in by.items()}
                 for g, by in totals.items()}
        paired = {}
        for g, methods in self.groups(study).items():
            left = names.index(g+'/'+methods[0])
            for other in methods[1:]:
                right = names.index(g+'/'+other)
                delta = [row[left]-row[right] for row in scores]
                paired[f'{g}/{methods[0]}-{other}'] = _paired(dict(
                    blocks=count, n=count*sizes[left], gain=sum(delta),
                    squares=sum(d*d for d in delta), wins=sum(d > 0 for d in delta),
                    ties=delta.count(0)))
        return dict(totals=totals, rates=rates, paired=paired)
