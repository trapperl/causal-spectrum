"""Optional Matplotlib visualization of the repeated-view follow-up."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .count_experiment import N_TRAIN, observations
from .count_groups import discover
from .count_views import VIEWS, SIGMA
from .discovery import hidden
from .model import JEPA


def example(switches):
    seed, display = 11, 0
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    rest, change, first, truth = observations(seed+2000, display, 8)
    base = hidden(teacher, rest)
    rng = np.random.default_rng([seed, display, 7467])
    total = np.zeros_like(base, dtype=np.float64)
    for num in range(1, max(VIEWS)+1):
        noise = first if num == 1 else rng.standard_normal(first.shape)
        total += hidden(teacher, rest+(change+SIGMA*noise).astype(np.float32)) - base
        if num not in VIEWS:
            continue
        x = total / num
        model = discover(x[:N_TRAIN])
        z = (x - model.mean) @ model.basis
        # Rotate the plots for direct comparison using matched training events.
        if num == 1:
            initial = z[:N_TRAIN]
        u, _, vt = np.linalg.svd(z[:N_TRAIN].T @ initial)
        rot = u @ vt
        yield num, z[N_TRAIN:] @ rot, model.centers @ rot, truth[N_TRAIN:]


def draw(switches, filename):
    data = list(example(switches))
    colors = np.array(['#00776f', '#dd8b09', '#374d91', '#bc4362',
                       '#61a534', '#7342ae', '#009ac0', '#ea5925'])
    fig = plt.figure(figsize=(13.6, 5.55), facecolor='#f8fafc')
    ink, muted = '#142c42', '#46617a'
    fig.text(.037, .899, 'How eight outcomes come into focus', fontsize=23, weight='bold',
             color=ink)
    fig.text(.038, .834, 'The same 2,048 test events at noise level 0.50. Colors show true outcomes. Black crosses mark inferred centers.',
             fontsize=12.3, color=muted)
    extent = max(abs(z).max() for _, z, _, _ in data) * 1.035
    for i, (views, z, centers, y) in enumerate(data):
        mid = .19 + .31*i
        fig.text(mid, .748, f"{views} view{'s' if views>1 else ''}   /   {len(centers)} groups found",
                 fontsize=14.5, weight='bold', ha='center',
                 color=('#006e62' if len(centers)==8 else ink))
        ax = fig.add_axes([mid-.141, .119, .282, .586], facecolor='white')
        ax.scatter(*z.T, c=colors[y], alpha=.49, s=10, linewidths=0, rasterized=True)
        ax.scatter(*centers.T, marker='X', s=122, edgecolors='white',
                   c='#101926', linewidths=1.3, zorder=4)
        ax.set(xlim=(-extent, extent), ylim=(-extent, extent), xticks=[], yticks=[])
        ax.set_aspect('equal')
        for spine in ax.spines.values():
            spine.set_color('#d3dfe8')
    fig.text(.5, .049, 'JEPA hidden features in two learned dimensions   •   Seed 11, display 0   •   All panels use the same scale',
             fontsize=11.3, color=muted, ha='center')
    fig.savefig(filename, dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--output', type=Path, default=Path('runs/counts/count-views.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    draw(args.switches, args.output)
