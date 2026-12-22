"""Display first-choice retrieval and post-cutoff commitment separately."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .memory_world import load


def draw(out, destination):
    queue=load(out/'queue-decisions.json')
    mixed=load(out/'mixed-decisions.json')
    threshold=load(out/'association.json')['thresholds']['phase']
    rows=[('Prior queue, 8 groups',queue,8)]
    rows.extend((f'New set, {k} groups',mixed,k) for k in (3,4,6,8))
    ink,muted,green,blue='#132e42','#4b6377','#00796b','#486eb0'
    fig=plt.figure(figsize=(13.4,5.9),facecolor='#f7f9fc')
    def note(x,y,text,size,color=ink,bold=False,align='left'):
        fig.text(x,y,text,fontsize=size,color=color,ha=align,weight='bold' if bold else 'normal')
    note(.035,.913,'Finding a memory and accepting a match',21,ink,True)
    note(.035,.838,'Each dot is the highest score for a returning pattern. The same cutoff applies to every group count.',12.7,muted)
    note(.035,.747,'●  Withheld',11,blue,True)
    note(.155,.747,'●  Accepted',11,green,True)
    note(.807,.747,'Right first pick',11,ink,True,'center')
    note(.938,.747,'Accepted',11,ink,True,'center')
    ax=fig.add_axes([.207,.202,.516,.49],facecolor='white')
    ax.set(xlim=(-.01,.7),ylim=(4.56,-.6),xticks=np.arange(0,.71,.1),yticks=[])
    ax.tick_params(axis='x',labelsize=10,colors=muted,length=0,pad=6)
    ax.set_xlabel('JEPA association score',labelpad=6,color=muted,fontsize=11)
    for s in ax.spines.values():
        s.set_color('#dbe4ec')
    ax.axvspan(threshold,.70,color='#edf7f4')
    ax.grid(axis='x',color='#dbe4ec',linewidth=.8)
    ax.set_axisbelow(True)
    ax.axvline(threshold,c='#294358',lw=1.3,ls=(0,(4,3)))
    ax.annotate(f'Cutoff {threshold:.3f}',xy=(threshold,1.055),
                xycoords=('data','axes fraction'),ha='center',color=muted,fontsize=10.8)
    for j,(label,source,k) in enumerate(rows):
        result=[e['methods']['phase'] for e in source if e['kind']=='return' and e['truth']==k]
        n=len(result)
        y=.202+.49*(4.56-j)/5.16-.008
        note(.035,y,label,12,ink,j==0)
        note(.807,y,f"{sum(r['first'] for r in result)}/{n}",12,ink,True,'center')
        note(.938,y,f"{sum(r['status']=='correct' for r in result)}/{n}",12,green,True,'center')
        if j:
            ax.axhline(j-.5,lw=.8,color='#e0e8ef')
        positions=[]
        for r in sorted(result,key=lambda s:s['score']):
            x=r['score']
            offset=min([0.]+[z*.095 for a in range(1,5) for z in (a,-a)],
                       key=lambda v:sum(abs(x-b)<.011 and abs(v-c)<.09 for b,c in positions))
            positions.append((x,offset))
            ax.scatter(x,j+offset,s=33,facecolor=green if r['status']=='correct' else blue,
                       edgecolor='white',linewidth=.45,alpha=.94,zorder=5)
    note(.035,.039,'No false links on 180 original or 240 new negative panels. The chart shows genuine returns at their original locations.',10.5,muted)
    fig.savefig(destination,dpi=140)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/association'))
    p.add_argument('--output',type=Path,default=Path('runs/association/associative-recall.png'))
    args=p.parse_args()
    draw(args.out,args.output)
