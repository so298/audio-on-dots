#!/usr/bin/env python3
"""Static SVG of numeric model replay benchmark summary (no raw model data)."""
from pathlib import Path
import sys
sys.path=[x for x in sys.path if Path(x or ".").resolve()!=Path(__file__).resolve().parent]
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parent/'results'
s=json.loads((p/'summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
c=s['comparisons']
stream=[x for x in c if x['label'].startswith('stream-width')]
ax=axes[0]
if stream:
    x=np.arange(len(stream));w=.35
    ax.bar(x-w/2,[v['wall_speedup']for v in stream],w,label='Wall',color='#3d7aa8')
    ax.bar(x+w/2,[v['cpu_speedup']for v in stream],w,label='Process CPU',color='#e2a24d')
    ax.set_xticks(x,[v['label'].replace('stream-width','T=')for v in stream])
    ax.axhline(1,color='black',lw=.8);ax.legend()
    ax.set_ylabel('Legacy / interleaved time')
ax.set_title('Real-weight projection stream\nsynthetic activations, exact output')
replay=s['replay']
ax=axes[1]
for i,span in enumerate(['short','long']):
    a=[v for v in replay if v['label'].startswith(span+'-a')];b=[v for v in replay if v['label'].startswith(span+'-b')]
    for j,(vv,col,name)in enumerate([(a,'#60788c','Legacy'),(b,'#429e70','Interleaved')]):
        if vv:
            ys=[v['throughput']for v in vv];xx=i*3+j
            ax.bar(xx,np.mean(ys),.75,color=col,alpha=.7,label=name if i==0 else None)
            ax.scatter([xx]*len(ys),ys,color='black',s=16,zorder=3)
ax.set_xticks([.5,3.5],['128 forced steps','749 forced steps'])
ax.set_ylabel('Sequential tokens/sec');ax.set_title('Matched native replay\nindividual trials + averages')
if replay:ax.legend()
ax=axes[2]
for i,t in enumerate([2,3,5]):
    gg=[v for v in replay if v['label'].startswith(f'w{t}-')]
    for j,(nm,col)in enumerate([('legacy','#60788c'),('legacy-odd','#e2a24d'),('stream','#429e70')]):
        z=next((v for v in gg if v['label']==f'w{t}-{nm}'),None)
        if z:ax.bar(i*4+j,z['throughput'],.8,color=col,label=nm if i==1 else None)
ax.set_xticks([1,5,9],['Width 2','Width 3','Width 5'])
ax.set_ylabel('Known-future verification tok/s')
ax.set_title('Full taps + snapshots\nverification only, not generation')
if any(v['label'].startswith('w3-')for v in replay):ax.legend()
fig.suptitle('ACE Music native target: exact packed Q5_K/Q6_K optimization',fontsize=15,fontweight='bold')
fig.savefig(p/'benchmark.svg',format='svg')
