#!/usr/bin/env python3
"""Simulate activation allocation lifetimes using size-only trace data.
Offline offsets are valid only for the same allocation sequence and never
contain model data or absolute process pointers. No inference performed."""
from pathlib import Path
import argparse,re,json,math
p=argparse.ArgumentParser();p.add_argument('log');p.add_argument('--write-plan');p.add_argument('--max-mib',type=int,default=8192);a=p.parse_args()
events=[];objs=[];live={}
for k,line in enumerate(Path(a.log).read_text().splitlines()):
 if line.startswith('arena_trace overflow'):raise SystemExit('Trace contains overflow; choose bigger arena and retrace')
 m=re.match(r'arena_trace (alloc|free) (\d+) (\d+)',line)
 if not m:continue
 kind,off,n=m[1],int(m[2]),int(m[3]);assert n>=2**20 and n%4096==0 and off%4096==0
 if kind=='alloc':
    assert all(off+n<=u or u+objs[j]['n']<=off for u,j in live.items())
    ID=len(objs);objs.append(dict(id=ID,start=k,end=-1,n=n,old=off));live[off]=ID;events.append((kind,ID))
 else:
    ID=live.pop(off);assert objs[ID]['n']==n;objs[ID]['end']=k;events.append((kind,ID))
for ID in live.values():objs[ID]['end']=k+1
assert objs
def merge(spans):
 out=[]
 for l,r in sorted(spans):
    if out and l<=out[-1][1]:out[-1]=(out[-1][0],max(r,out[-1][1]))
    else:out.append((l,r))
 return out
def online(best=True,capacity=None):
 size=sum(q['n'] for q in objs) if capacity is None else capacity
 free=[(0,size)];live={};pos={};high=peak=n_live=0
 for kind,ID in events:
    n=objs[ID]['n']
    if kind=='alloc':
      choices=[(b-a,a,i) for i,(a,b) in enumerate(free) if b-a>=n]
      if not choices:return None,None,None
      _,a,i=min(choices) if best else min(choices,key=lambda x:x[1]);lo,hi=free.pop(i)
      if lo+n<hi:free.insert(i,(lo+n,hi))
      live[ID]=pos[ID]=lo;high=max(high,lo+n);n_live+=n;peak=max(peak,n_live)
    else:
      lo=live.pop(ID);free=merge(free+[(lo,lo+n)]);n_live-=n
 return high,peak,pos
def check(placed):
 for i,o in enumerate(objs):
    assert placed[i]%4096==0
    for j,q in enumerate(objs[:i]):
        if q['start']<o['end'] and o['start']<q['end']:
            assert placed[j]+q['n']<=placed[i] or placed[i]+o['n']<=placed[j]
 return max(placed[o['id']]+o['n'] for o in objs)
def offline(order):
 placed={}
 for o in sorted(objs,key=order):
    busy=[(off,off+objs[k]['n']) for k,off in placed.items() if objs[k]['start']<o['end'] and o['start']<objs[k]['end']]
    a=0
    for l,r in merge(busy):
        if l-a>=o['n']:break
        a=max(a,r)
    placed[o['id']]=a
 return check(placed),placed
b,peak,bpos=online(True);f,_,fpos=online(False)
variants={'actual':(check({o['id']:o['old'] for o in objs}),{o['id']:o['old'] for o in objs}),
 'best-fit-unbounded':(b,bpos),'first-fit-unbounded':(f,fpos),
 'offline-size':offline(lambda o:(-o['n'],-(o['end']-o['start']),o['start'])),
 'offline-area':offline(lambda o:(-o['n']*(o['end']-o['start']),-o['n'],o['start'])),
 'offline-lifetime':offline(lambda o:(-(o['end']-o['start']),-o['n'],o['start']))}
# Real best fit can improve at a carefully chosen cap because the terminal free
# range size changes its tie/order relative to interior gaps. Search caps in
# 2MiB steps around the live floor, avoiding unbounded-cap assumptions.
start=(peak+2**21-1)//2**21*2**21;maxcap=min(a.max_mib*2**20,int(variants['actual'][0]//2**21+1)*2**21)
for best in (True,False):
 for cap in range(start,maxcap+1,2**21):
    hi,_,pos=online(best,cap)
    if hi is not None:
      variants[('best' if best else 'first')+'-fit-compact-cap']=(hi,pos)
      break
name,(high,chosen)=min(variants.items(),key=lambda kv:kv[1][0]);assert check(chosen)==high
if a.write_plan:
    with open(a.write_plan,'w') as o:
        o.write('# ACE activation placement v1; size_bytes offset_bytes\n')
        for obj in objs:o.write(f'{obj["n"]} {chosen[obj["id"]]}\n')
print(json.dumps(dict(allocations=len(objs),shape_peak_live_mib=peak/2**20,
 variants_mib={k:v[0]/2**20 for k,v in variants.items()},selected=name,
 selected_highwater_mib=high/2**20,recommended_cap_mib=math.ceil(high/2**21)*2,
 max_compaction_pct=100*(1-high/variants['actual'][0])),indent=2))
