"""Translate a full run's per-convolution instrumentation into compact, path-free JSON."""
import re,json,sys
from pathlib import Path
raw=Path(sys.argv[1]).read_text()
layers=[]
for mode,t,f,ic,oc,kw,kh,sec in re.findall(r'\[simd\] (\S+) P=(\d+)x(\d+) in=(\d+) out=(\d+) k=(\d+)x(\d+) ([.\d]+)s',raw):
    t,f,ic,oc,kw,kh=map(int,(t,f,ic,oc,kw,kh))
    layers.append(dict(kernel=mode,time_bins=t,freq_bins=f,kernel_time=kw,kernel_freq=kh,ic=ic,oc=oc,seconds=float(sec),gflops=2.*t*f*ic*oc*kw*kh/1e9))
m=re.search(r'Decoded: T_latent=(\d+) -> T_audio=(\d+) .*?, (\d+) ms',raw)
r=json.loads(raw.strip().splitlines()[-1])
r.update(frames=int(m[1]),stereo_samples_per_channel=int(m[2]),decode_seconds=int(m[3])/1000,total_conv_seconds=sum(x['seconds'] for x in layers),total_conv_gflop=sum(x['gflops'] for x in layers),layers=layers)
print(json.dumps(r,indent=2))
