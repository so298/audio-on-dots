#!/usr/bin/env python3
"""Shape-derived live activation bytes; excludes oneDNN packed weights, scratch,
mmap, allocator slack, snapshots and non-graph buffers. No raw model loaded.
Used to reason about the shape-limited memory floor independently from RSS.
"""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('idx');p.add_argument('--chunk',type=int,default=383);p.add_argument('--first',type=int,default=4);p.add_argument('--rows',type=int,default=0);p.add_argument('--cols',type=int,default=0);p.add_argument('--inplace',action='store_true');a=p.parse_args()
weights={}
for l in Path(a.idx).read_text().splitlines():
    tok=l.split()
    if not tok or tok[0]=='#':continue
    weights[tok[0]]=list(map(int,tok[2:]))
def sh(n):return weights[n+'.weight']
def count(n,cap,R):
    if not cap or cap>=n:return n,1
    assert cap>2*R
    k=math.ceil((n-2*R)/(cap-2*R))
    return math.ceil((n-2*R)/k)+2*R,k
t=a.chunk;f=8;c=1024;kept=0;results=[]
R_t=2*(7-a.first)+3
phase=[]
for i in range(a.first,7):
    d=sh(f'decoder_stream.{i}.transposed_conv')
    sf=d[1]//2 if d[1]%2==0 else 1;phase.append((sf,d[1]//sf))
sc=math.prod(s for s,w in phase);lo=-3;hi=sc+3
for s,w in reversed(phase):
    lo=(lo+s//2)//s-w//2-1;hi=(hi-1+s//2)//s-w//2+w+1
R_f=max(-lo,hi-1)
for i in range(7):
    p=f'decoder_stream.{i}'
    if i==a.first and (a.rows or a.cols):
        kept=t*f*c*4
        t,nt=count(t,a.rows,R_t);f,nf=count(f,a.cols,R_f)
    ic,kf,kt,nc=sh(p+'.transposed_conv')
    st=kt//2 if kt%2==0 else 1;sf=kf//2 if kf%2==0 else 1
    mt=kt//st;mf=kf//sf
    ot=t+2*(mt//2)-mt+1;of=f+2*(mf//2)-mf+1
    x=t*f*c*4;mid=t*f*ic*4;skip=t*f*nc*4;main=ot*of*nc*st*sf*4;out=t*st*f*sf*nc*4
    # input + residual + mid; mid + residual + phase output;
    # residual + phase output + new output (or reuse old phase).
    buckets=[x+skip+mid,mid+skip+main,skip+main+(0 if a.inplace and st==1 else out)]
    results.append(dict(block=i,input=[t,f,c],phase_bytes=main,output_bytes=out,
                        kept_prefix_bytes=kept,peak_activation_bytes=max(buckets)+kept,
                        peak_activation_gib=(max(buckets)+kept)/2**30))
    t*=st;f*=sf;c=nc
print(json.dumps(dict(shape_only=True,chunk=a.chunk,rows=a.rows,cols=a.cols,inplace=a.inplace,blocks=results),indent=2))
