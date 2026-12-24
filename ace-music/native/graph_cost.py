"""Algorithmic dense FMA count (2 FLOPs), including computed padding; excludes non-convolution ops."""
import argparse
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument('index');p.add_argument('frames',type=int,nargs='?',default=200);a=p.parse_args()
w={}
for line in open(a.index):
    if line.startswith('#'):continue
    k,off,*dims=line.split()
    if k.endswith('.weight'): w[k[:-7]]=list(map(int,dims))
stats=defaultdict(int)
def layer(prefix,name,t,f,times=1,trans=False):
    d=w[prefix+'.'+name] if name else w[prefix]
    ic,oc=d[0],d[-1]; kf,kt=(d[1:3] if len(d)==4 else (1,1))
    st=(kt//2 if not kt%2 else 1) if trans else 1;sf=(kf//2 if not kf%2 else 1) if trans else 1
    h,wf=kt//st,kf//sf;oh=t+2*(h//2)-h+1;ow=f+2*(wf//2)-wf+1
    stats[prefix]+=2*oh*ow*ic*oc*st*sf*h*wf*times
    return t*st,f*sf
t,f=a.frames,1
for n in ('shortcut','conv1','conv2'):layer('bottleneck_block',n,t,f)
f=8
for i in range(8):
    prefix='pre_split_block' if not i else 'decoder_stream.'+str(i-1)
    for n in ('projection','conv1'):layer(prefix,n,t,f,1 if not i else 2)
    t,f=layer(prefix,'transposed_conv',t,f,1 if not i else 2,True)
layer('output_conv','',t,f,2)
total=sum(stats.values())
print('block,nominal_gflops,% of_total')
for k,v in stats.items():print(f'{k},{v/1e9:.3f},{100*v/total:.2f}')
print(f'total,{total/1e9:.3f},100')
