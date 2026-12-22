"""Draw three examples from one teacher and display, using recorded decisions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(folder, output):
    threshold = json.loads((folder/'calibration.json').read_text())['fit']['threshold']
    rows = json.loads((folder/'panels'/'11-0.json').read_text())
    panels = [('regular', 8, .10, 'Eight outcomes, low noise'),
              ('regular', 8, .50, 'Eight outcomes, high noise'),
              ('continuous', None, .50, 'Continuous, high noise')]
    ink, muted, accent, line = '#122b40', '#496075', '#00816f', '#3b66a4'
    fig = plt.figure(figsize=(13.25, 5.3), facecolor='#f7f9fc')
    fig.text(.036, .902, 'When does the model have enough evidence?', fontsize=22,
             weight='bold', color=ink)
    fig.text(.036, .837, f'The first score to reach {threshold:.2f} locks in a count. Below the dashed line the model needs more evidence.',
             fontsize=12.7, color=muted)
    for i, (kind, count, sigma, title) in enumerate(panels):
        row = next(r for r in rows if (r['kind'],r['truth'],r['noise']) == (kind,count,sigma))
        left = .06+i*.314
        ax = fig.add_axes([left,.235,.271,.451], facecolor='white')
        center = left+.1355
        fig.text(center,.723,title,fontsize=13.5,weight='bold',ha='center',color=ink)
        ax.set(xlim=(-.38,3.38),ylim=(-.075,1.02),xticks=range(4),xticklabels=['1','2','4','8'],
               yticks=[0.,.25,.5,.75,1.])
        ax.tick_params(axis='both',colors=muted,labelsize=10,length=0,pad=7)
        ax.grid(axis='y',linewidth=.65,color='#e0e8ef')
        for s in ax.spines.values():
            s.set_color('#cedbe6')
        ax.axhspan(threshold,1.02,facecolor='#e2f4ed')
        ax.axhline(threshold,color=accent,linestyle=(0,(4,3)),lw=1.5)
        steps = [h for h in row['history'] if h['views']<=row['views']]
        y = [h['strength'] for h in steps]
        ax.plot(range(len(y)),y,lw=2.5,color=line)
        for j,h in enumerate(steps):
            val = y[j]
            col = accent if h['accepted'] else line
            ax.scatter([j],[val],s=82,c=col,edgecolors='white',linewidths=1.5,zorder=5)
            ax.annotate(f'{val:.2f}',(j,val),xytext=(0,10),textcoords='offset points',
                        color=ink,fontsize=10,weight='bold',ha='center')
        result = (f"{row['decision']} groups after {row['views']} view" +
                  ('s' if row['views']>1 else '')) if row['decision'] else 'No decision after 8 views'
        fig.text(center,.113,result,ha='center',fontsize=13.2,color=accent if row['decision']
                 else '#935112',weight='bold')
    fig.text(.5,.034,'Views per event along the bottom     •     Evidence score on the left     •     Seed 11, display 0',
             ha='center',fontsize=11,color=muted)
    fig.savefig(output,dpi=128)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/stopping'))
    parser.add_argument('--output', type=Path, default=Path('runs/stopping/decisions.png'))
    args = parser.parse_args()
    draw(args.out, args.output)
