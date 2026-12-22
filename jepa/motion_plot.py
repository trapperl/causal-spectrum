"""Plot forward predictions after a change, using the saved experiment totals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def draw():
    path = Path(__file__).parent/'results'
    data = json.loads((path/'motion-update.json').read_text())['hidden']['0.1']
    ink, muted = '#122a43', '#475f73'
    palette = {'right': '#117967', 'withheld': '#dce5eb', 'wrong': '#b94332'}
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.3))
    fig.subplots_adjust(left=.05, right=.975, top=.68, bottom=.24, wspace=.16)
    fig.text(.05, .90, 'How much evidence changes a prediction?', size=22,
             weight='bold', color=ink)
    fig.text(.05, .825, 'Each bar shows the next prediction across 320 trials. The system first saw six examples of the old motion.',
             size=11.5, color=muted)
    x = np.arange(6)
    for ax, key, title in zip(axes, ['one_exception', 'switch', 'unknown'],
                              ['One exception', 'A lasting change', 'An unfamiliar shift']):
        ax.set_title(title, loc='left', fontsize=13, weight='bold', color=ink, pad=10)
        bottom = np.zeros(6)
        for status, color in palette.items():
            counts = np.array(data[key]['recent'][status])
            ax.bar(x, counts, bottom=bottom, width=.82, color=color)
            for i, value in enumerate(counts):
                if value > 160:
                    ax.text(i, bottom[i]+value/2, str(value), va='center', ha='center',
                            fontsize=10.5, color=ink if status=='withheld' else 'white', weight='bold')
            bottom += counts
        ax.set_xticks(x, labels=x, color=muted)
        ax.set_xlim(-.5, 5.5)
        ax.set_yticks([])
        ax.set_ylim(0, 320)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel('New outcomes already seen', color=muted, labelpad=6)
    fig.legend([Patch(facecolor=c) for c in palette.values()], ['Correct', 'Withheld', 'Wrong'],
               loc='lower left', bbox_to_anchor=(.039, .02), ncol=3, frameon=False,
               labelcolor=ink, fontsize=11, handlelength=1.2)
    fig.text(.975, .059, 'Frozen JEPA features   /   50% weight on the latest result   /   Noise 0.10',
             ha='right', fontsize=9.5, color=muted)
    fig.savefig(path/'motion-update.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    draw()
