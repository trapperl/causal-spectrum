"""Calibrate on intact prior episodes. No source membership or fault labels."""
import argparse
from pathlib import Path

from logic_rules import load, save
from recovery_model import codes
from recovery_train import checkpoint
from sense_memory import remember
from sense_world import SEEDS,make
from source_policy import fit_groups,calibrate
from source_world import sample

DEFAULT = Path('runs/sources')
SCENARIOS = ('shared','independent','rewired','global')


def previous(seed):
    return load(Path(__file__).with_name('evidence-results')/f'{seed}.json')


def train(out):
    out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        m = checkpoint(seed)
        table = previous(seed)['table']
        cal,f,_ = make(seed,'fresh')
        reliability = calibrate(table,codes(m,remember(m,cal)),sample(seed,f,41))
        x,f,_ = make(seed,'train')
        trusted = codes(m,remember(m,x))
        fits = {}
        for name in SCENARIOS:
            bank = sample(seed,f,42,name)
            fits[name] = fit_groups(table,trusted,bank,reliability)
        save(out/f'{seed}.json',dict(reliability=reliability,groups=fits))
        print(seed,reliability,{k:[len(set(col)) for col in v.values()] for k,v in fits.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    train(p.parse_args().out)
