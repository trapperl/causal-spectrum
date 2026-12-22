"""Illustrate the held queue and the preselected six-process example."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .memory_world import load


def draw(data,path):
    methods=data['methods']
    ink, muted, green, blue, light = '#122e43','#435f75','#007663','#38659f','#adbed3'
    fig = plt.figure(figsize=(13.7,6.1),facecolor='#f7f9fc')
    def text(x,y,s,size,color=ink,bold=False,align='left'):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=align)
    text(.04,.908,'When is a second look worth it?',23,ink,True)
    text(.04,.838,'225 open cases   /   45 recoverable counts   /   Budget of 45 new readings across six rounds',13,muted)
    text(.04,.725,'Average counts recovered',15,ink,True)
    text(.04,.672,'All 720 orders of the same six opportunities',11,muted)
    text(.545,.725,'One fresh process per round',15,ink,True)
    text(.545,.672,'Counts recovered',11,green,True)
    text(.717,.672,'Readings with no answer',11,muted)
    methods_shown = [('learned','Learned timing'),('immediate','Spend immediately'),
                     ('clear_learned','Clear + learned rank'),('clear_harmonic','Clear + angular peak'),
                     ('no_harmonic','No angular features'),('matched_random','Random, same timing')]
    left=fig.add_axes([.217,.167,.244,.46],facecolor='none')
    right=fig.add_axes([.678,.167,.248,.46],facecolor='none')
    for ax,lim,ticks in ((left,45,[0,15,30,45]),(right,30,[0,10,20,30])):
        ax.set_xlim(0,lim)
        ax.set_ylim(5.55,-.55)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.tick_params(axis='x',colors=muted,length=0,pad=6,labelsize=10)
        ax.grid(axis='x',color='#dbe4ec',linewidth=.9)
        for s in ax.spines.values():
            s.set_visible(False)
    for i,(name,label) in enumerate(methods_shown):
        x=methods[name]['correct']
        color=green if not i else blue
        left.barh(i,x,height=.52,color=color)
        left.text(-1.5,i,label,va='center',ha='right',fontsize=10.5,color=ink,
                  weight='bold' if not i else 'normal')
        left.text(x+1,i,f'{x:.1f}',va='center',fontsize=10.5,color=ink,weight='bold')
    for i,h in enumerate(data['example']['rounds']):
        q=['clear','medium','noisy'][h['offer']%3]
        label=f"{i+1}    {h['sensor'].upper()} · {q}"
        spent,won=h['spent'],h['correct']
        right.text(-1.,i,label,va='center',ha='right',fontsize=10.5,color=ink)
        if spent:
            right.barh(i,won,height=.52,color=green)
            right.barh(i,spent-won,left=won,height=.52,color=light)
            right.text(spent+.7,i,f'{won}/{spent}',va='center',fontsize=10,color=ink,weight='bold')
        else:
            right.text(.8,i,'Wait' if sum(x['spent'] for x in data['example']['rounds'][:i])<45
                       else 'Budget used',va='center',fontsize=10,color=muted)
    text(.04,.046,'Clear rules use the quality with the most calibration passes. Random selection gets the learned policy’s exact round budgets.',10.35,muted)
    fig.savefig(path,dpi=132)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/memory'))
    parser.add_argument('--output',type=Path,default=Path('runs/memory/when-to-revisit.png'))
    args=parser.parse_args()
    draw(load(args.out/'memory.json'),args.output)
