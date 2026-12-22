"""Plot evidence in a matched pair, including the unrequested A controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .active_policy import THRESHOLD
from .active_world import read


def example(folder):
    records = json.loads((folder/'decisions'/'learned.json').read_text())
    choices = []
    for i, row in enumerate(read(folder, 'test')):
        hidden, smooth = records[3*i+1:3*i+3]
        if hidden['outcome']=='correct' and smooth['decision'] is None:
            assert hidden['a']==smooth['a'] and hidden['b'] and smooth['b']
            choices.append((row, hidden, smooth))
    # Prefer an eight-sector example where B also requires repetition and
    # control evidence prompts an early pause. Break ties in generation order.
    return max(choices, key=lambda trio: (trio[0]['k']==8, trio[2]['early'],
                                         trio[1]['b']>1, trio[1]['b']))


def draw(folder, path):
    row, hidden, smooth = example(folder)
    k, av = row['k'], hidden['a']
    ink, muted, blue, green, amber = '#112c41', '#496075', '#395f9f', '#007b68', '#a2460d'
    fig = plt.figure(figsize=(12.6,5.55), facecolor='#f7f9fc')
    def label(x,y,s,size,color=ink,bold=False,align='left'):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=align)
    label(.04,.904,'When a second sensor changes the answer',21,ink,True)
    label(.04,.835,'Two scenes produce the same observations on A. Only one has distinct groups on B.',13,muted)
    for i, (title, steps) in enumerate([('Sensor A  ·  identical evidence', [1,2,4,8]),
                                          ('Sensor B  ·  after switching', [1,2,4])]):
        left = .072+i*.495
        ax = fig.add_axes([left,.279,.391,.402],facecolor='white')
        label(left+.1955,.722,title,14,ink,True,'center')
        ax.set(xlim=(-.27,len(steps)-.73),ylim=(-.065,1.04),xticks=range(len(steps)),
               xticklabels=steps,yticks=[0,.25,.50,.75,1.])
        ax.tick_params(axis='both',colors=muted,labelsize=10,length=0,pad=7)
        ax.set_xlabel('Views on this sensor',color=muted,labelpad=5,fontsize=10)
        ax.grid(axis='y',lw=.7,color='#e2e9f0')
        for sp in ax.spines.values():
            sp.set_color('#d1dfea')
        ax.axhline(THRESHOLD,color='#556578',linestyle=(0,(4,3)),lw=1.45)
        if not i:
            y = [r['strength'] for r in row['a_smooth']]
            stop = steps.index(av)
            ax.plot(range(stop,len(steps)),y[stop:],ls=':',color=blue,lw=2.4,alpha=.6,
                    marker='o',mfc='white',ms=6)
            ax.plot(range(stop+1),y[:stop+1],color=blue,lw=2.6,marker='o',ms=9,mec='white')
            ax.text(.03,.55,f'Commit threshold {THRESHOLD:.4f}',transform=ax.transAxes,fontsize=10,color=muted)
            label(left+.1955,.126,f"Both switch after {av} A view"+('s' if av!=1 else ''),
                  12,blue,True,'center')
        else:
            for sensor,decision,color,marker in [('b_discrete',hidden,green,'o'),
                                                  ('b_smooth',smooth,amber,'s')]:
                y = [r['strength'] for r in row[sensor] if r['views']<=decision['b']]
                ax.plot(range(len(y)),y,color=color,lw=2.6,marker=marker,ms=9,mec='white')
                for j,val in enumerate(y):
                    if abs(val-THRESHOLD) < .002:
                        ax.annotate(f'{val:.4f}', (j,val), xytext=(-5,14), ha='center',
                                    textcoords='offset points', fontsize=10, color=color,
                                    weight='bold', bbox=dict(facecolor='white',edgecolor='none',pad=1))
            label(left+.083,.126,f"●  {k} groups at B{hidden['b']}",11.5,green,True,'center')
            label(left+.30,.126,f"■  Pause at B{smooth['b']}",11.5,amber,True,'center')
    label(.5,.038,f"Vertical axis shows evidence. Dotted points are unused A views.   •   Seed {row['seed']}, display {row['display']}, noise A {row['sigma_a']:.2f}, B {row['sigma_b']:.2f}",
          10.4,muted,False,'center')
    fig.savefig(path,dpi=144)
    plt.close(fig)
    print('Matched example',row['seed'],row['display'],k,row['sigma_a'],hidden['trace'],smooth['trace'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/active'))
    parser.add_argument('--output', type=Path, default=Path('runs/active/paired-sensors.png'))
    args = parser.parse_args()
    draw(args.out, args.output)
