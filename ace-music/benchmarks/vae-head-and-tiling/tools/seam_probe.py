#!/usr/bin/env python3
"""Extract an existing latent neighborhood or evaluate a center band against its *interior*.
No generation, blending, gain matching or lag search. Center in 25 Hz latent frames.
1. seam_probe.py cut --latent existing.latent.f32 --center 120 --out /tmp/probe.latent.f32
2. Decode the 48-frame probe once with no tile splits, same FP32 variant.
3. seam_probe.py score --center 120 --oracle /tmp/probe.f32 --output whole30s.f32
"""
import argparse, json, numpy as np
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode',choices=['cut','score']);p.add_argument('--center',type=int,required=True)
p.add_argument('--latent');p.add_argument('--out');p.add_argument('--oracle');p.add_argument('--output')
a=p.parse_args()
if a.mode=='cut':
    lat=np.fromfile(a.latent,'<f4').reshape(-1,128)
    if not 24<=a.center<=len(lat)-24:raise ValueError('Need ±24 latent frames of context')
    lat[a.center-24:a.center+24].tofile(a.out)
else:
    def samples(path,c):
        x=np.fromfile(path,'<f4').reshape(2,-1); q=c*1920
        assert 960<=q<=x.shape[1]-960
        return (np.clip(x[:,q-960:q+960],-1,1)*32767).astype('<i2').astype('float64')
    ref=samples(a.oracle,24);other=samples(a.output,a.center);d=other-ref
    e=np.sum(d*d); print(json.dumps(dict(center_s=a.center/25,band_ms=20,
          source=Path(a.output).name,n=d.size,differing=int(np.count_nonzero(d)),max_lsb=int(abs(d).max()),
          rmse_lsb=float(np.sqrt(e/d.size)),snr_db=None if not e else float(10*np.log10(np.sum(ref*ref)/e))),indent=2))
