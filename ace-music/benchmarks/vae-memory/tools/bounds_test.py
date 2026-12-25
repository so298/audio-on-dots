#!/usr/bin/env python3
"""Test fixed strip geometry and receptive-field coverage, model-free."""
cases=0
for T in [1,2,8,9,16,17,18,19,31,32,33,128,256,511,512,513,750,1024,1532,3000]:
 for first in range(2,7):
  R=2*(7-first)+3
  for lim in [2*R+1,2*R+2,32,64,128,256,397,512,768,1024,4096]:
   if lim<=2*R:continue
   count=max(1,(max(1,T-2*R)+lim-2*R-1)//(lim-2*R))
   rows=min(T,(max(1,T-2*R)+count-1)//count+2*R)
   assert rows<=lim
   core=max(1,rows-2*R);last=T-rows
   owned=start=actual=0
   while owned<T:
    start=min(start,last);end=T if start==last else start+rows-R
    assert end>owned
    assert start<=max(0,owned-R) and start+rows>=min(T,end+R)
    assert 0<=start<=owned<end<=start+rows<=T
    owned=end;start+=core;actual+=1
   assert actual<=count
   cases+=1
print("PASS",cases,"strip length/halo/limit combinations")
