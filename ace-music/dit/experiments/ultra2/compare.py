import numpy as np,sys,json
a,b=[np.fromfile(p,dtype='<f4').astype(np.float64) for p in sys.argv[1:]]
assert a.shape==b.shape and a.size and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
err=a-b; rms=np.sqrt(np.mean(err**2)); s=np.sqrt(np.mean(a**2)); print(json.dumps(dict(n=int(a.size),snr_db=float(20*np.log10(s/rms)) if rms else 'inf',rmse=float(rms),reference_rms=float(s),maxabs=float(np.max(abs(err))),corr=float(np.corrcoef(a,b)[0,1])),indent=2))
