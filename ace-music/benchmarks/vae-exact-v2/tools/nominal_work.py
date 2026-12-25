#!/usr/bin/env python3
"""Shape-derived operation count from PROFILE_OPS log (not hardware counters).
Dense reference counts include padding and repeated strips. For transformed
Winograd layers, additionally estimate transform-domain matrix products,
excluding input/output transforms and padded final matmul group.
"""
import re,sys,json,math
weights={}
for l in open(sys.argv[1]):
    a=l.split()
    if a and a[0]!='#':weights[a[0]]=list(map(int,a[2:]))
rows=[]
rex=r'^([\w.]+) (\d+) x (\d+) -> (\d+)\s+([.\d]+)s \[([^\]]+)\]'
for l in open(sys.argv[2]):
 m=re.match(rex,l)
 if not m:continue
 key,t,f,oc,sec,impl=m.groups();t,f,oc=int(t),int(f),int(oc);sec=float(sec)
 d=weights[key+'.weight'];ic=d[0];kt=d[2] if len(d)==4 else 1;kf=d[1] if len(d)==4 else 1
 tr='.transposed_conv' in key
 st=kt//2 if tr and kt%2==0 else 1;sf=kf//2 if tr and kf%2==0 else 1
 ht=kt//st;wf=kf//sf
 ot=t+2*(ht//2)-ht+1;of=f+2*(wf//2)-wf+1
 dense=2*ot*of*oc*ic*ht*wf
 gemm=None
 if impl=='wino_f4':
    mt=4;mf=2 if tr else 4;domains=18 if tr else 36
    gemm=math.ceil(ot/mt)*math.ceil(of/mf)*domains*ic*oc*2
 if impl in ('wino_f2','wino_batched'):
    mt=mf=2;domains=12 if tr else 16
    gemm=math.ceil(ot/mt)*math.ceil(of/mf)*domains*ic*oc*2
 rows.append(dict(block=key.rsplit('.',1)[0],op=key,t=t,f=f,oc=oc,sec=sec,
        dense_reference_gflop=dense/1e9,dense_reference_gflop_s=dense/max(sec,1e-10)/1e9,
        matrix_products_gflop=gemm/1e9 if gemm else None,impl=impl))
total=sum(x['dense_reference_gflop'] for x in rows)
sec=sum(x['sec'] for x in rows)
blocks={}
for x in rows:
 b=blocks.setdefault(x['block'],dict(dense_ref_gflop=0.,conv_bucket_s=0.,matrix_products_gflop=0.))
 b['dense_ref_gflop']+=x['dense_reference_gflop'];b['conv_bucket_s']+=x['sec']
 b['matrix_products_gflop']+=x['matrix_products_gflop'] if x['matrix_products_gflop'] is not None else x['dense_reference_gflop']
print(json.dumps(dict(nominal_dense_ref_total_gflop=total,conv_bucket_wall_sum_s=sec,
 nominal_dense_ref_gflop_s=total/sec if sec else None,blocks=blocks,ops=rows),indent=2))
