#!/usr/bin/env python3
"""Check the late-row prescription against exact temporal support at all tiny test lengths.
No model required. Inclusive/exclusive integer ranges. The two adjacent 3-tap ops in
each post-stride block add a halo of two time rows to the parent's interval.
"""
def ceildiv(a,b): return -(-a//b)
cases=0
for T in [1,2,5,7,8,16,31,32,63,128]:
  for l in range(T):
    for r in range(l+1,T+1):
      # Spectrum frame k has support [k*480-2048, k*480+2047] in output samples.
      first=ceildiv(l*1920-2047,480)
      last=((r*1920-1)+2048)//480
      for i in [1,4]:
        pad=3+2*(6-i)  # Head plus remaining post-stride blocks
        need=(max(0,first-pad),min(4*T,last+1+pad))
        guard=5+pad
        keep=(max(0,4*l-guard),min(4*T,4*r+guard))
        assert 0<=keep[0]<=need[0]<need[1]<=keep[1]<=4*T
        cases+=1
print(f'validated {cases} (length, owned interval, stage) combinations')
