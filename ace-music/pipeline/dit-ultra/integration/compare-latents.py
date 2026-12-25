#!/usr/bin/env python3
import numpy as np,sys,json,hashlib
from pathlib import Path
r,a=map(Path,sys.argv[1:3])
b0=r.read_bytes();b1=a.read_bytes()
x=np.frombuffer(b0,np.float32);y=np.frombuffer(b1,np.float32)
if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
    raise SystemExit("shape/nonfinite mismatch")
d=x.astype(np.float64)-y.astype(np.float64);p=np.mean(d*d);q=np.mean(x.astype(np.float64)**2)
o=dict(elements=x.size,bytes_equal=b0==b1,nonidentical_elements=int(np.count_nonzero(x.view(np.uint32)!=y.view(np.uint32))),
       max_abs=float(np.max(np.abs(d))),rms=float(np.sqrt(p)),snr_db=float(10*np.log10(q/p)) if p else None,
       reference_sha256=hashlib.sha256(b0).hexdigest(),candidate_sha256=hashlib.sha256(b1).hexdigest())
print(json.dumps(o,indent=2))
# A replay can differ from earlier compile flags, but current baseline and candidate
# should be bit-exact. Return failure on any difference, don't silently accept.
sys.exit(0 if o['bytes_equal'] else 1)
