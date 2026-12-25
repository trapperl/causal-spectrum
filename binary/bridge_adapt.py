"""One controller can weigh multiple histories without a supplied fault label."""
import numpy as np

import bridge_model as model


MASS = 2**16
Q = model.Q


def experts(records):
    return np.stack([np.zeros(model.BASE, dtype=np.int64),
                     *(model.compile_prob(record) for record in records)])


def revise(weights, forecasts, label):
    """Keep a little probability for a new regime. No update on missing evidence."""
    reverse = np.clip(forecasts, 41, Q-41)
    likelihood = np.where(label[..., None] == 1, reverse, Q-reverse)
    scaled = likelihood*weights
    # At most five specialists. The full integer numerator fits exactly in JS.
    total = scaled.sum(axis=-1, keepdims=True)
    result = scaled*(MASS-5*64)//total+64
    return np.where(label[..., None] == model.UNKNOWN, weights, result)


class Adaptive(model.Controller):
    """Use the same learned bank across plants or evaluate matched control banks."""
    def __init__(self, checkpoint, banks=None):
        super().__init__(checkpoint)
        self.banks = banks if banks is not None else {'adapt': checkpoint['bank']}

    def start(self, kind, shape=(), modes=('adapt',)):
        super().start(kind, shape)
        self.modes = modes
        self.context = np.full((len(modes), *shape), model.BASE-1, dtype=np.int64)
        self.last_clear = np.zeros_like(self.context)
        self.bank = np.stack([experts(self.banks[name]) for name in modes])
        self.weights = np.ones(self.context.shape+(5,), dtype=np.int64)
        return self

    def _probability(self, oracle):
        if oracle is not None:
            raise ValueError('Hidden input forbidden')
        # Gather each expert's prediction at the same past history.
        context = self.context.reshape(len(self.modes), 1, -1)
        predictions = np.take_along_axis(self.bank, context, axis=2)
        self.votes = predictions.swapaxes(1, 2).reshape(self.weights.shape)
        total = self.weights.sum(-1)
        p = ((self.votes*self.weights).sum(-1)+total//2)//total
        if 'pooled' in self.modes:
            i = self.modes.index('pooled')
            p[i] = self.votes[i, ..., 1]
        return p

    def observe(self, outcome):
        evidence = super().observe(outcome)
        self.weights = revise(self.weights, self.votes, evidence)
        return evidence
