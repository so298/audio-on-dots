#!/usr/bin/env python3
"""Prove conservative local bounds against exact discrete conv support for Flash.
No model/audio required. Each span's committed output dependency must remain
within its input rectangle except where the original full window is padded.
"""
import math
freq_sf=[2,2,2,2,4,2,2]
# Stream 2-6 use temporal K=3, freq K=3 conv1 then temporal K=3
# and freq K=2 phase correlation (each slot) after packing.
def spans(n,L,R,align=1):
    if L==0 or n<=L:return [(0,n,0,n)]
    assert L>2*R
    nsp=(n-2*R+L-2*R-1)//(L-2*R)
    N=(n-2*R+nsp-1)//nsp+2*R
    rd=((N+align-1)//align)*align
    if rd<=L:N=rd
    core=N-2*R; start=owned=0;last=n-N;ret=[]
    while owned<n:
        start=min(start,last);end=n if start==last else start+N-R
        ret.append((start,N,owned,end));owned=end;start+=core
    return ret
def halo(first):
    scale=math.prod(freq_sf[first:])
    lo,hi=need_for(first,0,scale)
    return max(-lo,hi-1),scale
def need_for(first,out_lo,out_hi):
    # Inclusive low, exclusive high. Final output head extends 3 taps.
    lo,hi=out_lo-3,out_hi+3
    # Each output lane uses group floor((f+s/2)/s), phase correlation input
    # group-1 and group; conv1 subsequently needs 1 tap further at both ends.
    for s in reversed(freq_sf[first:]):
        lo=(lo+s//2)//s-2
        hi=((hi-1+s//2)//s)+2
    return lo,hi
cases=0
for first in range(2,7):
    R,sc=halo(first)
    for n in [8,16,23,32,64,128,512,1024]:
      for L in [0,2*R+1,2*R+2,16,24,32,48,64,96,128,256,512,2048]:
        if L and L<=2*R and n>L:continue
        for align in [1,8,16,32]:
         prev=0
         for start,sz,l,r in spans(n,L,R,align):
             assert l==prev and l<r<=n
             lo,hi=need_for(first,l*sc,r*sc)
             assert max(0,lo)>=start and min(n,hi)<=start+sz,(first,n,L,R,start,sz,l,r,lo,hi)
             prev=r
             cases+=1
         assert prev==n
print("PASS",cases,"frequency ownership / exact receptive-field checks")
