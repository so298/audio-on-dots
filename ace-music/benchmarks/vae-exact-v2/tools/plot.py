#!/usr/bin/env python3
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['svg.hashsalt']='ace-vae-exact-v2'
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'timings.csv').open()))
labels={
 'time8':'Time-only (reference)',
 'xy8':'Time × frequency strips',
 'pool-reference8':'Time-only (pool control)',
 'pool8':'Time-only + pool',
 'pack8':'Time-only + direct pack/advice',
 'combined8-a':'2D + pack',
 'combined8-b':'2D + pack + pool',
 'combined8-repeat':'Combined repeat',
 'huge-direct8':'2D + pack + THP direct',
 'arena-huge8':'2D + pack + THP arena',
 'combined30-a':'Combined exact 30s (1)',
 'combined30-b':'Combined exact 30s (2)',
 'combined30-128':'Combined 128/16',
 'huge-direct30':'2D + pack + THP direct',
 'arena-huge30':'2D + pack + THP arena',
 'single30':'Single latent window',
}
for secs in (8,30):
 data=[r for r in rows if int(r['audio_s'])==secs]
 if not data:continue
 n=len(data);h=max(4.4,n*.37+1.7)
 fig,axes=plt.subplots(1,3,figsize=(13.4,h),gridspec_kw={'width_ratios':[1.0,1.43,1.05]})
 keys=['peak_rss_gib','decoder_s','minor_page_faults'];titles=['Peak RSS (GiB)','Decoder wall time (s)','Minor faults (millions)']
 colors=['#48637e' if r['id'] in ['time8','pool-reference8'] else '#0c8170' if ('combined' in r['id'] or 'huge' in r['id']) else '#437d9e' for r in data]
 for j,(ax,k,t) in enumerate(zip(axes,keys,titles)):
    vals=[float(r[k] or 0)/(1e6 if j==2 else 1) for r in data]
    ax.barh(range(n),vals,color=colors,height=.56)
    ax.invert_yaxis()
    ax.set_yticks(range(n),[labels.get(r['id'],r['configuration']) for r in data] if j==0 else [],fontsize=8.5)
    lim=max(vals)*1.44;ax.set_xlim(0,lim)
    ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.set_title(t,loc='left',fontweight='bold',fontsize=11)
    for i,(v,r) in enumerate(zip(vals,data)):
       txt=f"{v:.2f}" if j!=1 else f"{v:.1f}s ({float(r['guest_steal_pct']):.0f}% steal)"
       ax.text(v+max(vals)*.018,i,txt,va='center',fontsize=8)
 fig.suptitle(f'ACE Music VAE | {secs}s exact-latent memory and CPU study',x=.055,ha='left',fontweight='bold',fontsize=16)
 fig.text(.055,.89,'8 OpenMP workers · strict FP32 · each row is an individual process',fontsize=9,color='#48637e')
 fig.subplots_adjust(left=.23,right=.995,top=.8,bottom=.12,wspace=.16)
 fig.text(.055,.04,'Peak RSS includes resident file mappings; page-fault counts are process totals. Wall time varies with guest scheduling.',color='#48637e',fontsize=8.5)
 fig.savefig(root/f'exact-{secs}s.svg',bbox_inches='tight',metadata={'Date':None})
 plt.close(fig)
