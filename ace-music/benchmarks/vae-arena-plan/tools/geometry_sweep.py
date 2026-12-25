#!/usr/bin/env python3
"""Shape-only trade-off between activation lifetime floor and repeated dense work.
No model weights, samples or hardware counters measured. Assumes the post-stride
exact NATIVE_INPLACE_PHASE=1/NATIVE_FINAL_FUSE=2 implementation. Includes kept
pre-split stereo prefix, tail input, live residual/intermediate/phase tensors,
head output, but excludes persistent packed weights, oneDNN scratch, ISTFT and
allocator slack below size threshold. A RAM lower bound, not a predicted RSS.
"""
from pathlib import Path
from itertools import product
import argparse,csv,json,math
p=argparse.ArgumentParser();p.add_argument('index');p.add_argument('--chunk',type=int,default=383);p.add_argument('--output',default='geometry-sweep.csv');a=p.parse_args()
w={}
for line in Path(a.index).read_text().splitlines():
    q=line.split()
    if q and q[0]!='#':w[q[0]]=list(map(int,q[2:]))
def dims(key):return w[key+'.weight']
def spans(n,limit,R):
    if not limit or n<=limit:return [(0,n,0,n)]
    if limit<=2*R:raise ValueError('bad halo/cap')
    k=(n-2*R+limit-2*R-1)//(limit-2*R);rows=(n-2*R+k-1)//k+2*R
    o=[];start=owned=0
    while owned<n:
        start=min(start,n-rows);end=n if start==n-rows else start+rows-R
        assert end>owned and (start==0 or owned-start>=R)
        o.append((start,rows,owned,end));owned=end;start+=rows-2*R
    return o
def phase(x):
    ic,kf,kt,nc=x
    st=kt//2 if kt%2==0 else 1;sf=kf//2 if kf%2==0 else 1
    return ic,kf//sf,kt//st,nc,st,sf
def outdim(n,k):return n+2*(k//2)-k+1
def convwork(t,f,ic,oc,kt,kf):return 2*outdim(t,kt)*outdim(f,kf)*ic*oc*kt*kf
def bytes4(*x):return math.prod(x)*4
def block(t,f,c,i,held,final=False):
    n='decoder_stream.'+str(i);ci,lf,lt,no,st,sf=phase(dims(n+'.transposed_conv'))
    assert dims(n+'.conv1')==[c,3,3,ci]
    skip=bytes4(t,f,no);x=bytes4(t,f,c);mid=bytes4(t,f,ci);main=bytes4(outdim(t,lt),outdim(f,lf),no*st*sf);out=bytes4(t*st,f*sf,no)
    peak=max(x+skip+mid,mid+skip+main,skip+main+(0 if st==1 else out))
    work=convwork(t,f,c,no,1,1)+convwork(t,f,c,ci,3,3)+convwork(t,f,ci,no*st*sf,lt,lf)
    if final:peak=max(peak,main+bytes4(t*st,f*sf,2));work+=convwork(t*st,f*sf,no,2,7,7)
    return t*st,f*sf,no,peak+held,work
def model(first,rows,cols):
    # Common pre-split storage is present during both channel decodes.
    t0=a.chunk;f0=8;c=1024;held0=bytes4(t0,f0,2048)
    # up-front prefix includes both pre-split and bottleneck. Dominance estimate
    # counts work exactly once, but activation floor here is post-split only.
    prefix_work=2*t0*(128*8192+128*8192+8192*8192)
    prefix_work+=convwork(t0,8,1024,2048,1,1)+convwork(t0,8,1024,2048,3,3)+convwork(t0,8,2048,2048,3,3)
    t,f=t0,f0;peak=0;branch_work=0;held=held0
    for i in range(first):
        t,f,c,pk,ops=block(t,f,c,i,held);peak=max(peak,pk);branch_work+=ops
    pre_t,pre_f,pre_c=t,f,c
    factor=math.prod(phase(dims(f'decoder_stream.{i}.transposed_conv'))[-1] for i in range(first,7))
    assert pre_f*factor==2048
    lo=-3;hi=factor+3
    for i in reversed(range(first,7)):
        _,wf,_,_,_,sf=phase(dims(f'decoder_stream.{i}.transposed_conv'))
        lo=(lo+sf//2)//sf-wf//2-1;hi=(hi-1+sf//2)//sf-wf//2+wf+1
    Rt=2*(7-first)+3;Rf=max(-lo,hi-1);ts,fs=spans(t,rows,Rt),spans(f,cols,Rf)
    if len(ts)*len(fs)>1:held+=bytes4(pre_t,pre_f,pre_c)
    work=branch_work
    for tv,fv in product(ts,fs):
        t,f,c=tv[1],fv[1],pre_c
        for i in range(first,7):
            t,f,c,pk,ops=block(t,f,c,i,held,final=i==6);peak=max(peak,pk);work+=ops
    return dict(first=first,time_cap=rows,freq_cap=cols,actual_rows=ts[0][1],actual_cols=fs[0][1],slabs=len(ts)*len(fs),phase_peak_live_mib=peak/2**20,dense_ref_gflop=(prefix_work+2*work)/1e9)
base=model(4,0,0)['dense_ref_gflop'];all=[]
for i in range(2,7):
    t=4*a.chunk;f=[32,64,128,512,1024][i-2]
    for rows,cols in product([0,128,192,256,320,384,512,640,768,896,1024],sorted({0,f//2+8,f//3+8,f//4+8,f//6+8})):
        try:r=model(i,rows,cols)
        except ValueError:continue
        r['dense_overhead_pct']=100*(r['dense_ref_gflop']/base-1);all.append(r)
all.sort(key=lambda r:(r['phase_peak_live_mib'],r['dense_overhead_pct']))
leader=1e9
for r in all:
    r['pareto']=r['dense_overhead_pct']<leader-1e-8
    if r['pareto']:leader=r['dense_overhead_pct']
with open(a.output,'w') as f:
    cw=csv.DictWriter(f,fieldnames=all[0]);cw.writeheader();cw.writerows(all)
print('shape-only per latent window (both stereo sides); selected exact schedule:',json.dumps({**model(4,512,80)},indent=2))
for cap in [700,800,900,1024,1200,1500,1800,2300]:
    ok=[r for r in all if r['phase_peak_live_mib']<=cap]
    if ok:
        r=min(ok,key=lambda r:(r['dense_overhead_pct'],r['phase_peak_live_mib']))
        print(f'floor <= {cap} MiB: {r}')
print('Pareto frontier:',[(r['first'],r['time_cap'],r['freq_cap'],round(r['phase_peak_live_mib']),round(r['dense_overhead_pct'],2)) for r in all if r['pareto']])
