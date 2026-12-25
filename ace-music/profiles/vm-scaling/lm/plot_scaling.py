#!/usr/bin/env python3
"""Render plots from numerical summary.json (no model or raw logits needed)."""
import argparse,os,json,csv
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/lm-vm-plot-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=argparse.ArgumentParser();p.add_argument('summary');p.add_argument('--out',default='plots');p.add_argument('--raw',default='raw');a=p.parse_args()
j=json.loads(Path(a.summary).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
colors={'native':'#007D8A','ref':'#C87525'};labels={'native':'Native C++ VNNI','ref':'GGML reference'}
markers={2:'v',4:'o',6:'s',8:'^',9:'D'}
plt.rcParams.update({'font.size':11,'axes.labelsize':11,'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.20,'figure.dpi':150,'svg.fonttype':'none','svg.hashsalt':'ace-lm-vm-scaling'})
for stage in sorted(set(g['stage']for g in j['aggregate'])-{'policy'}):
 rows=[r for r in j['trials']if r['stage']==stage];gs=[g for g in j['aggregate']if g['stage']==stage]
 fig,axs=plt.subplots(2,2,figsize=(12.2,8.4),constrained_layout=True)
 for ax,metric,title,ylabel in [(axs[0,0],'tok_s','Decode throughput (one token per call)','Tokens / second'),(axs[0,1],'forward_p95_ms','Per-step tail latency','p95 forward latency (ms)'),(axs[1,0],'cpu_equiv','Accounted CPU across entire process','CPU seconds / elapsed seconds')]:
  for engine in ['native','ref']:
   g=sorted([r for r in gs if r['engine']==engine],key=lambda x:x['threads'])
   if not g:continue
   x=[r['threads']for r in g];y=[r[metric+'_median']for r in g]
   lo=[r[metric+'_median']-r[metric+'_min']for r in g];hi=[r[metric+'_max']-r[metric+'_median']for r in g]
   ax.errorbar(x,y,yerr=[lo,hi],marker='o',capsize=4,linewidth=2,markersize=6,label=labels[engine],color=colors[engine])
   for r in g:
    ax.annotate(f"{r[metric+'_median']:.2f}",(r['threads'],r[metric+'_median']),xytext=(0,8 if engine=='native' else -14),textcoords='offset points',ha='center',fontsize=9,color=colors[engine])
  if metric=='cpu_equiv':
   ax.text(.03,.03,'RUSAGE CPU accounting, not physical core utilization',transform=ax.transAxes,fontsize=8,color='#666')
   xx=sorted({r['threads']for r in gs});ax.plot(xx,xx,linestyle='--',color='#777',linewidth=1,label='all requested workers busy')
  ax.set_xticks(sorted({r['threads']for r in gs}));ax.set_xlabel('Requested worker threads');ax.set_ylabel(ylabel);ax.set_title(title,loc='left',fontweight='bold');ax.legend(frameon=False,fontsize=9)
 ax=axs[1,1]
 for r in rows:
  ax.scatter(r['selected_steal_pct'],r['tok_s'],c=colors[r['engine']],marker=markers.get(r['threads'],'o'),s=70,alpha=.82,edgecolor='white',linewidth=.6)
 handles=[Line2D([0],[0],color=colors[k],marker='o',linestyle='None',label=v)for k,v in labels.items()]
 handles +=[Line2D([0],[0],color='#666',marker=markers.get(n,'o'),linestyle='None',label=f'{n} threads')for n in sorted({r['threads']for r in rows})]
 ax.legend(handles=handles,frameon=False,fontsize=8,ncol=2);ax.set_xlabel('Guest steal on allowed CPUs (%)');ax.set_ylabel('Decode tokens / second');ax.set_title('Observed contention vs decode rate',loc='left',fontweight='bold')
 ax.text(.03,.03,'Whole-process steal; idle-inclusive, association only',transform=ax.transAxes,fontsize=8,color='#666')
 samples=sorted({r['steps']for r in rows});fig.suptitle(f"ACE-Music LM CPU scaling — {stage} replay\n234-token prefill + {' / '.join(map(str,samples))} single-token calls, same Q5_K_M, taskset 0–7\nMarkers: medians; error bars: observed min–max, {len(rows)} monitored runs",fontsize=15,fontweight='bold')
 fig.savefig(out/f'lm-{stage}-scaling.svg',bbox_inches='tight',facecolor='white',metadata={'Date':None});plt.close(fig)

# Per-step traces (actual measured forward latencies, log scale for stalls).
raw=Path(a.raw)
for stage in sorted(set(g['stage']for g in j['aggregate'])-{'policy'}):
 rows=[r for r in j['trials']if r['stage']==stage]
 keys=sorted(set((r['engine'],r['threads'])for r in rows))
 if not all((raw/(r['label']+'.steps.csv')).exists()for r in rows):continue
 fig,axs=plt.subplots(2,(len(keys)+1)//2,figsize=(12.8,6.6),constrained_layout=True,squeeze=False)
 for ax,key in zip(axs.ravel(),keys):
  for r in [r for r in rows if(r['engine'],r['threads'])==key]:
   vals=[float(z['forward_seconds'])*1000 for z in csv.DictReader((raw/(r['label']+'.steps.csv')).open())]
   ax.plot(range(len(vals)),vals,alpha=.7,linewidth=.8,label=f"r{r['round']}: active steal {r['selected_active_steal_pct']:.1f}%")
  ax.set_yscale('log');ax.set_title(f"{labels[key[0]]} / {key[1]} workers",loc='left',fontweight='bold')
  ax.set_xlabel('Forced decode step');ax.set_ylabel('Forward ms (log scale)');ax.legend(frameon=False,fontsize=8)
 for ax in axs.ravel()[len(keys):]:ax.axis('off')
 fig.suptitle(f"ACE-Music LM per-step latency — {stage}\nWhole-process active steal included in legend; no time-resolved causal association",fontsize=14,fontweight='bold')
 fig.savefig(out/f'lm-{stage}-latency-traces.svg',bbox_inches='tight',facecolor='white',metadata={'Date':None});plt.close(fig)

# Optional native 8-worker OMP wait-policy ABBA: labelled categorical x axis.
g=[z for z in j['aggregate'] if z['stage']=='policy']
if g:
 fig,axs=plt.subplots(1,3,figsize=(12.1,4.3),constrained_layout=True)
 for ax,metric,title,ylabel in [(axs[0],'tok_s','Decode throughput','Tokens/s'),(axs[1],'forward_p95_ms','Tail latency','p95 forward ms'),(axs[2],'cpu_equiv','Accounted CPU','CPU seconds / wall seconds')]:
  for i,z in enumerate(g):
   med=z[metric+'_median'];lo=med-z[metric+'_min'];hi=z[metric+'_max']-med
   ax.errorbar(i,med,yerr=[[lo],[hi]],marker='o',capsize=4,color='#007D8A')
   for r in j['trials']:
    if r['stage']=='policy' and r['policy']==z['policy']:ax.scatter(i,r[metric],color='#007D8A',alpha=.55)
  ax.set_xticks(range(len(g)),[z['policy'] for z in g]);ax.set_title(title,loc='left',fontweight='bold');ax.set_ylabel(ylabel)
 fig.suptitle('Native LM 8 workers: OpenMP wait policy ABBA\nSame exact kernels, fixed CPU mask, whole-process contention varies',fontweight='bold',fontsize=14)
 fig.savefig(out/'lm-policy-comparison.svg',bbox_inches='tight',facecolor='white',metadata={'Date':None});plt.close(fig)
