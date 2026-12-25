#!/usr/bin/env python3
"""Compare two opt-in full native inferences from the same text request. Aggregate numbers only."""
import sys,json
from pathlib import Path
import numpy as np
a,b=map(Path,sys.argv[1:3])
def same(x,y):
 if x.stat().st_size!=y.stat().st_size:return False
 with x.open('rb') as l,y.open('rb') as r:
  while True:
   i,j=l.read(1<<20),r.read(1<<20)
   if i!=j:return False
   if not i:return True
def read(p):return json.loads((p/'unused.json').read_text())
x,y=read(a),read(b);cx=x['music_tokens'].split(',');cy=y['music_tokens'].split(',')
res={'scope':'two freely generated requests; same original text and seeds','plan_exact':x['plan']==y['plan'],'codes_a':len(cx),'codes_b':len(cy),'codes_equal_pos':sum(s==t for s,t in zip(cx,cy)),'first_divergent_code':next((i for i,(s,t) in enumerate(zip(cx,cy)) if s!=t),None)}
files=[('latent','song.latent'),('float_pcm','decode/decoded-planar.f32'),('final_wav','decode/decoded.wav')]
for name,file in files:
 l,r=a/file,b/file
 res[name+'_exact']=same(l,r);res[name+'_bytes']=[l.stat().st_size,r.stat().st_size]
print(json.dumps(res,indent=2))
