"""Draw matched-label and two-edit results from the checked experiment logs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root=Path(__file__).resolve().parent
screen=json.loads((root/'cancellation_geometry_v40_screen.json').read_text())
interventions=[json.loads(s) for s in (root/'cancellation_geometry_v40_interventions.jsonl').read_text().splitlines()]
records=[r for r in interventions if r['polar']==0]
assert len(records)==32
groups=sorted(screen['pairs'],key=lambda g:(not bool(g&4),g))
atoms=screen['atoms']
flags=[f'add_{atoms.index([1<<gate,1<<axis])}' for gate,axis in ((10,14),(11,37))]
runs=[('Bit 7 off','none'),('Natural edit to inner bit 14',flags[0]),
      ('Natural edit to inner bit 37',flags[1]),('Bit 7 on (linear term)','all')]
ink='#142d35'; muted='#465d64'; teal='#17677a'; gray='#e3e9ea'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'round40'})
fig=plt.figure(figsize=(12,5.6),facecolor='white')
fig.text(.04,.93,'Which edits explain the 32–32 split?',fontsize=23,color=ink,weight='bold')
fig.text(.04,.865,'Circuit 280914   /   32 matched pairs   /   hard-side quadratic matrix held fixed',
         fontsize=11,color=muted)
fig.text(.04,.75,'Natural edits across the matched pairs',fontsize=15,weight='bold',color=ink)
fig.text(.685,.75,'Independent edits',fontsize=15,weight='bold',color=ink)
ax=fig.add_axes([.23,.258,.407,.39]); ax.set_xlim(-.08,32.08);ax.set_ylim(-.1,4.05);ax.axis('off')
for j,(label,name) in enumerate(runs):
    wins=set(screen['screens'][name]);y=3-j
    ax.text(-.6,y+.45,label,va='center',ha='right',fontsize=10,color=ink,clip_on=False)
    for i,g in enumerate(groups):
        ax.add_patch(Rectangle((i+.04,y+.075),.92,.75,facecolor=teal if g in wins else gray,
                               edgecolor='none'))
ax.axvline(16,color='white',lw=2)
for center,which in ((8,2),(24,3)):
    ax.text(center,4.13,f'16 pairs: bit {which} on',ha='center',va='bottom',fontsize=10,color=muted)
fig.text(.23,.19,'Each column is one matched pair.',fontsize=10,color=muted)
ax2=fig.add_axes([.728,.267,.219,.36]);ax2.set_xlim(0,2);ax2.set_ylim(0,2);ax2.set_aspect('auto')
for x,y,name in ((0,1,'native_hard'),(1,1,'inner14'),(0,0,'inner37'),(1,0,'both_unconditionally')):
    n=sum(r['passed'][name] for r in records)
    ax2.add_patch(Rectangle((x+.015,y+.02),.97,.96,facecolor=teal if n else gray,edgecolor='none'))
    ax2.text(x+.5,y+.49,f'{n} / 32',ha='center',va='center',color='white' if n else ink,
             weight='bold',fontsize=15)
ax2.set_xticks([.5,1.5],['off','on']);ax2.xaxis.tick_top()
ax2.set_yticks([1.5,.5],['off','on'])
ax2.set_ylabel('Edit 37',fontsize=10,color=muted)
ax2.set_xlabel('Edit 14',fontsize=10,color=muted);ax2.xaxis.set_label_position('top')
ax2.tick_params(length=0,labelsize=10,colors=ink)
for spine in ax2.spines.values():spine.set_visible(False)
fig.text(.04,.075,'Quadratic flip formula:',color=ink,fontsize=11,weight='bold')
for x,col,label in ((.225,teal,'exists'),(.313,gray,'ruled out')):
    fig.add_artist(Rectangle((x,.071),.014,.026,facecolor=col,transform=fig.transFigure))
    fig.text(x+.02,.075,label,fontsize=10,color=ink)
fig.text(.64,.075,'Cell counts show groups admitting a formula.',fontsize=10,color=muted)
for ext in ('svg','png'):
    fig.savefig(root/f'cancellation_geometry_v40_switch.{ext}',dpi=165,
                metadata={'Date':None} if ext=='svg' else {})
