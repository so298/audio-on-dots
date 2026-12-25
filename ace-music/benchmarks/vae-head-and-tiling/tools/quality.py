#!/usr/bin/env python3
"""Compare existing ACE outputs without resampling, phase, gain or lag fitting.
Usage: quality.py baseline.{wav,f32} test.f32 [--partition CHUNK OVERLAP]...
A .f32 file is two contiguous 48-kHz float32 PCM channels.
"""
import argparse, json, wave
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("reference");p.add_argument("test");p.add_argument("--partition",action="append",nargs=2,type=int,default=[])
a=p.parse_args()
def load(s):
    if s.lower().endswith(".wav"):
        with wave.open(s,'rb') as f:
            assert (f.getframerate(),f.getsampwidth(),f.getnchannels()) == (48000,2,2)
            pcm=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,2).T
        return pcm,None
    raw=np.fromfile(s,"<f4").reshape(2,-1); assert np.isfinite(raw).all()
    return (np.clip(raw,-1,1)*32767).astype("<i2"),raw
ref,rf=load(a.reference); out,of=load(a.test);assert ref.shape==out.shape
def measure(x,y):
    xx=x.astype(np.float64);d=y.astype(np.float64)-xx;d2=np.sum(d*d);s2=np.sum(xx*xx)
    return dict(n=d.size,differing=int(np.count_nonzero(d)),max_lsb=int(np.max(np.abs(d))),rmse_lsb=float(np.sqrt(d2/d.size)),snr_db=float(10*np.log10(s2/d2)) if d2 and s2 else None,snr_status=("identical" if not d2 else "zero-reference" if not s2 else "finite"))
result=dict(reference=Path(a.reference).name,candidate=Path(a.test).name,channels=2,hz=48000,
    pcm16=measure(ref,out),pcm16_bitwise_equal=bool(np.array_equal(ref,out)),f32_bitwise_equal=bool(np.array_equal(rf.view("<u4"),of.view("<u4"))) if rf is not None else None,
    f32_max_abs=float(np.max(np.abs(rf-of))) if rf is not None else None,seams=[])
T=ref.shape[1]//1920
for chunk,ov in a.partition:
    assert chunk>ov>=0 and T*1920==ref.shape[1]
    last=max(T-chunk,0); start=owned=0
    while owned<T:
        start=min(start,last); end=min(start+chunk,T)
        owned=end if start==last else end-ov//2
        if owned<T:
            center=owned*1920
            sl=slice(max(0,center-960),min(ref.shape[1],center+960))
            result['seams'].append(dict(chunk=chunk,overlap=ov,time_s=center/48000,band_ms=20,**measure(ref[:,sl],out[:,sl])))
        start+=chunk-ov
print(json.dumps(result,indent=2,allow_nan=False))
