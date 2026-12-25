#!/usr/bin/env python3
"""Build a plot-ready CSV and SVG from the shipped raw numerical logs."""
from pathlib import Path
import json,csv,re,statistics
root=Path(__file__).resolve().parents[1]
data=root/'data'
rowspec=[
 ('prior-383-a','Prior direct, 383/16 (1)','existing',383,0,4,'off'),
 ('prior-383-b','Prior direct, 383/16 (2)','existing',383,0,4,'off'),
 ('base-first','Matched direct baseline','reference',383,0,4,'off'),
 ('strip512-first4','Four stripes, stage 4','stripes',383,512,4,'off'),
 ('inplace383-a','Serial compaction','inplace',383,0,4,'1'),
 ('strip-ip383-a','Four stripes + serial compact (1)','both',383,512,4,'1'),
 ('strip-ip383-b','Four stripes + serial compact (2)','both',383,512,4,'1'),
 ('compact383-a','Parallel compaction','inplace',383,0,4,'parallel'),
 ('stripcompact383-768-a','Three stripes + parallel compact','both',383,768,4,'parallel'),
 ('stripcompact383-1024-a','Two stripes + parallel compact (1)','both',383,1024,2,'parallel'),
 ('stripcompact383-1024-b','Two stripes + parallel compact (2)','both',383,1024,2,'parallel'),
 ('stripcompact128','128/16 compact + strip','both',128,1024,2,'parallel'),
 ('single750','Single full window + strip/compact','different partition',750,1024,2,'parallel'),
]
rows=[]
for tag,desc,group,chunk,stripe,first,ip in rowspec:
    f=data/f'{tag}.json'
    if not f.exists():continue
    j=json.loads(f.read_text());s=(data/f'{tag}.log').read_text()
    m=re.search(r'pass=0 frames=\d+ wall=([.\d]+) prepare=([.\d]+) conv=([.\d]+) other=([.\d]+)',s)
    if not m:continue
    q=data/f'{tag}-quality.qjson';q=json.loads(q.read_text()) if q.exists() else {}
    rows.append(dict(id=tag,configuration=desc,group=group,chunk_frames=chunk,overlap_frames=16,
         strip_limit=stripe,first_block=first,inplace_mode=ip,decoder_wall_s=float(m[1]),prepare_s=float(m[2]),
         convolution_s=float(m[3]),other_s=float(m[4]),peak_rss_gib=j['peak_child_rss_kib']/1048576,
         guest_steal_pct=j['guest_cpu']['cpu']['steal_pct'],accounted_cpu_equivalents=j['accounted_cpu_equivalents'],
         f32_bitwise_equal_to_prior_direct=q.get('f32_bitwise_equal'),pcm16_max_lsb=q.get('pcm16',{}).get('max_lsb')))
with (root/'timings.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
except ImportError:raise SystemExit(0)
plt.rcParams['svg.hashsalt']='ace-vae-memory'
cols={'existing':'#5b7083','reference':'#52647c','stripes':'#126e9b','inplace':'#da8f30','both':'#0d8173','different partition':'#7948a3'}
fig,axs=plt.subplots(1,2,figsize=(12.6,5.7),gridspec_kw={'width_ratios':[1.25,1]})
ys=range(len(rows))
for a,k,title in zip(axs,['peak_rss_gib','decoder_wall_s'],['Peak process RSS (GiB)','Decoder wall time (seconds)']):
 vals=[r[k] for r in rows]
 a.barh(ys,vals,color=[cols[r['group']] for r in rows],height=.57)
 a.invert_yaxis();a.set_xlim(0,max(vals)*1.35);a.grid(axis='x',alpha=.18);a.set_axisbelow(True)
 a.set_yticks(list(ys),[r['configuration'] for r in rows] if k=='peak_rss_gib' else [],fontsize=8.8)
 a.spines[['right','top','left']].set_visible(False);a.tick_params(axis='y',length=0)
 a.set_title(title,fontweight='bold',loc='left',fontsize=11)
 for i,r in enumerate(rows):a.text(vals[i]+max(vals)*.015,i,f"{vals[i]:.2f}" if k=='peak_rss_gib' else f"{vals[i]:.1f}s  ({r['guest_steal_pct']:.0f}% steal)",va='center',fontsize=8)
fig.suptitle("ACE Music VAE | Keep the window, shrink the activations",x=.06,ha='left',fontweight='bold',fontsize=16)
fig.text(.06,.9,"30s fixed latent · CPU only · 8 workers · FP32 · one row per independent process",fontsize=9,color='#52647c')
fig.subplots_adjust(top=.8,left=.24,right=.99,bottom=.11,wspace=.11)
fig.text(.06,.038,"Steal time varies across trials; numerical equality reported separately. No weights or audio distributed.",fontsize=8.5,color='#52647c')
fig.savefig(root/'memory-speed.svg',bbox_inches='tight',metadata={'Date':None})
