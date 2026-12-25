#!/usr/bin/env python3
"""Plot measured full generations; not controlled same-session speedups.
python plot.py AUDIO_ON_DOTS_REPO metrics-a.json [metrics-b.json ...] chart.svg
"""
import json, runpy, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.spines.left':False,'svg.fonttype':'none','svg.hashsalt':'30s-e2e'})
if len(sys.argv)<4: raise SystemExit(__doc__)
repo=Path(sys.argv[1]); out=Path(sys.argv[-1]); runs=[json.loads(Path(p).read_text()) for p in sys.argv[2:-1]]
prev=runpy.run_path(str(repo/'ace-music/profiles/e2e_30s.py'))['measurements']()
colors=['#7660BB','#5279B9','#168C8C','#C66626','#929EA9'];labels=['LM plan','Music codes','DiT solve','VAE to PCM','Other']
ordered=['Plan','Music','DiT','VAE (process + format)','Process / load / other']
fig=plt.figure(figsize=(11,6.7+.22*len(runs)));fig.subplots_adjust(left=.24,right=.94,bottom=.15,top=.81,hspace=.82)
ax,bx=fig.subplots(2,1,gridspec_kw={'height_ratios':[1,1]})
rounds=[[v['plan'],v['music'],v['dit'],v['decoder_stage'],v['other']] for v in prev]
rounds.extend([[q['stage'][k]['wall_s'] for k in ordered] for q in runs])
names=['Original GGML','Native VAE only']+[('Baseline rerun: GGML DiT' if q['condition']['dit']=='GGML Q5_K_M' else 'Native DiT + VAE')+(' + native LM' if q['condition']['lm']!='GGML Q5_K_M' else '')+' / '+str(i+1)+(' ('+str(q['output_duration']['actual_s'])+'s)' if q.get('output_duration',{}).get('actual_s',30)!=30 else '') for i,q in enumerate(runs)]
for row,values in enumerate(rounds):
 pos=0
 for idx,value in enumerate(values):
  ax.barh(row,value,left=pos,height=.58,color=colors[idx],label=labels[idx] if row==0 else '')
  if value>38:ax.text(pos+value/2,row,f'{value:.0f}',ha='center',va='center',color='white',fontsize=9,fontweight='bold')
  pos+=value
 ax.text(pos+5,row,f'{pos:.1f} s',va='center',fontsize=9,fontweight='bold')
ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncols=5,frameon=False,fontsize=9)
ax.set_yticks(range(len(names)),names);ax.set_xlim(0,max(sum(v) for v in rounds)*1.15);ax.invert_yaxis()
ax.set_xlabel('Actual elapsed time (seconds)')
h=.75/len(runs)
for j,q in enumerate(runs):
 for i,key in enumerate(ordered):
  v=q['stage'][key];n=v['cpu_s']/v['wall_s'];y=i+(j-(len(runs)-1)/2)*h
  bx.barh(y,n,color=colors[i],height=h*.9,alpha=1.-.45*j/max(1,len(runs)-1))
  bx.text(n+.07,y,f'{n:.2f}',va='center',fontsize=8)
bx.set_yticks(range(len(labels)),labels);bx.invert_yaxis()
bx.set_xlim(0,max(8.4,1.12*max(q['stage'][k]['cpu_s']/q['stage'][k]['wall_s'] for q in runs for k in ordered)))
bx.set_xlabel('New run(s), dark to light: scheduled process CPU seconds per elapsed second')
for a in (ax,bx):
 a.set_axisbelow(True);a.grid(axis='x',alpha=.22);a.tick_params(axis='y',length=0)
fig.suptitle('30-second request | From fresh text to actual PCM',x=.028,y=.98,ha='left',fontsize=18,fontweight='bold',color='#162C44')
fig.text(.028,.925,'CPU only · 8 workers · seed 42 · 15 solver steps (16 evaluations) · no fixed-plan or token replay',size=10,color='#496078')
fig.text(.028,.045,'Different VM load across runs; historical pipelines were each measured once. These bars are timings, not guaranteed speedups.',size=9,color='#52657A')
fig.text(.028,.020,'Plan / Music / DiT: internal stage timers, including prefill. VAE includes PCM conversion. Other includes model loading and condition encoding.',size=8,color='#52657A')
fig.savefig(out,format='svg',metadata={'Date':None})
