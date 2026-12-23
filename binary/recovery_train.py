"""Fit future reading tables and choose an edit threshold on clean histories."""
import argparse
from pathlib import Path

from logic_rules import load, save
from recovery_model import calibrate, fit_checks
from recovery_world import make_stream
from sense_world import SEEDS

BASE = Path(__file__).with_name('sense-results')
DEFAULT = Path('runs/recovery')


def checkpoint(seed):
    return load(BASE/f'{seed}.json')['models']['full']


def inputs(data, stream='clean'):
    return data['initial'],data[stream],data['sensors'],data['bits']


def train(out):
    out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        model = checkpoint(seed)
        train = make_stream(seed,'train')
        tables = fit_checks(model,*inputs(train),count=5)
        calibration = make_stream(seed,'fresh')
        policy = calibrate(model,tables,*inputs(calibration))
        save(out/f'{seed}.json',policy)
        print(seed,policy,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    train(p.parse_args().out)
