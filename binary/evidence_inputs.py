"""Reconstruct full binary memories for subsequent independent verification."""
from pathlib import Path

import numpy as np

from logic_rules import load
from recovery_bench import WINDOW, tone_probe
from recovery_model import run, states
from recovery_train import checkpoint, inputs
from recovery_world import make_stream
from sense_memory import remember
from sense_world import channels, make


def histories(seed, split='long'):
    """Sample the previous recovery benchmark at its 48th check.

    Only the selected branch's memory goes to the verifier. The simulator
    supplies factors for generating observations and a reference for scoring.
    Neither the error time nor the reference enters the recovery recurrence.
    """
    model = checkpoint(seed)
    path = Path(__file__).with_name('recovery-results') / f'{seed}.json'
    policy = dict(load(path), nearest=True)
    data = make_stream(seed, split)
    final = np.arange(len(data['when'])), data['when'] + WINDOW - 1

    def replay(source, branch):
        trace, _, _ = run(model, policy, *inputs(source, branch))
        return trace[final]

    return dict(clean=replay(data, 'clean'), tap=replay(data, 'damaged'),
                double=replay(tone_probe(data, seed, both=True), 'damaged'),
                factors=data['truth'][final],
                reference=states(model, data['initial'], data['clean'])[final])


def matched(seed, split='challenge'):
    """Create a physically valid opposite memory by changing three input events."""
    model = checkpoint(seed)
    events, factors, _ = make(seed, split)
    layout = channels(seed)
    changed = events.copy()
    rows = np.arange(len(events))
    for kind in ('vision', 'audio', 'touch'):
        col = layout[kind][0]
        active = events[:, :, col] != 0
        if not active.any(1).all():
            raise ValueError('Missing event in matched history')
        # Last light, last tone and first tap. No turn is inserted or deleted.
        idx = active.argmax(1) if kind == 'touch' else -1 - active[:, ::-1].argmax(1)
        changed[rows, idx, col] = 3 - events[rows, idx, col]
    return dict(memory=remember(model, events), factors=factors,
                flipped=remember(model, changed))
