#!/usr/bin/env python3
"""Build plot-ready CSV and the two-axis benchmark figure from shipped log/guest metrics."""
import csv, json, re, sys, statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1];runs=root/'data'
order=['upper-base-128','base-h1','head-h1','head-h2','base-h2','head-128-30s','head-trim128-30s','head-383-30s','head-383-30s-b']
labels={'upper-base-128':('Prior oneDNN · 128/16','prior reference',750,128,7),
'base-h1':('oneDNN · A1','paired',200,200,1),'base-h2':('oneDNN · A2','paired',200,200,1),
'head-h1':('direct · B1','paired',200,200,1),'head-h2':('direct · B2','paired',200,200,1),
'head-128-30s':('Direct head · 128/16','new',750,128,7),
'head-trim128-30s':('Direct + trim · 128/16','new',750,128,7),
'head-383-30s':('Direct head · 383/16 · 1','new',750,383,2),
'head-383-30s-b':('Direct head · 383/16 · 2','new',750,383,2)}
rows=[]
for tag in order:
 if not (runs/f'{tag}.json').exists():continue
 j=json.loads((runs/f'{tag}.json').read_text())
 log=(runs/f'{tag}.log').read_text()
 wall=re.search(r'^pass=0 frames=\d+ wall=([.\d]+)',log,re.MULTILINE)
 hs=re.findall(r'^output_conv [^\n]+?\s+([.\d]+)s \[',log,re.MULTILINE)
 name,cohort,n,k,nt=labels[tag]
 rows.append(dict(id=tag,name=name,cohort=cohort,audio_s=n/25,latent_frames=n,chunk=k,overlap=16,windows=nt,
       decoded_wall_s=float(wall[1]),head_bucket_s=sum(map(float,hs)) if hs else None,
       process_wall_s=j['wall_s'],rss_gib=j['peak_child_rss_kib']/1048576,
       cpu_equivalents=j['accounted_cpu_equivalents'],guest_steal_pct=j['guest_cpu']['cpu']['steal_pct']))
with (root/'timings.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['svg.hashsalt']='ace-vae-head'
except ImportError:
 sys.exit(0)
c0,c1='#48647f','#087f77'
fig,ax=plt.subplots(1,2,figsize=(12.3,4.6),gridspec_kw={'width_ratios':[1,1.35]})
for a,secs in zip(ax,[8,30]):
 data=[r for r in rows if r['audio_s']==secs]
 vals=[r['decoded_wall_s'] for r in data]; colors=[c0 if r['id'].startswith(('base','upper')) else c1 for r in data]
 a.barh(range(len(vals)),vals,color=colors,height=.48);a.set_yticks(range(len(vals)),[r['name'] for r in data],fontsize=8.4);a.invert_yaxis()
 for i,r in enumerate(data):
  a.text(vals[i]+max(vals)*.015,i,f"{vals[i]:.1f}s · steal {r['guest_steal_pct']:.0f}%",va='center',fontsize=8)
 a.set_xlim(0,max(vals)*1.43);a.spines[['right','top','left']].set_visible(False);a.grid(axis='x',alpha=.16);a.set_axisbelow(True)
 a.tick_params(axis='y',length=0);a.set_xlabel('Decoder wall time (seconds)');a.set_title(f'{secs}s latent replay',loc='left',fontweight='bold',fontsize=11)
fig.suptitle('ACE Music VAE | Final-head specialization and window ownership',fontweight='bold',x=.07,ha='left',fontsize=16)
fig.text(.07,.895,'CPU-only · 8 OpenMP workers · FP32 · each bar is an individual run, including lazy weight preparation',fontsize=9,color=c0)
fig.subplots_adjust(top=.78,left=.11,right=.995,bottom=.19,wspace=.53)
fig.text(.1,.04,'Same 128/16 window schedule for trim. 383/16 changes join locations; inspect seam error before choosing it.',fontsize=9,color=c0)
fig.savefig(root/'timing.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
