"""Compare complete time-aligned 48kHz stereo PCM16 samples, floor-toward-zero as neural-codec."""
import argparse, wave, numpy as np
p=argparse.ArgumentParser()
p.add_argument('reference');p.add_argument('candidate_planar_f32')
p.add_argument('--seams',type=int,nargs=2,metavar=('CHUNK','OVERLAP'),
    help='evaluate +/-20ms bands around upstream midpoint joins (25Hz Flash latent)')
a=p.parse_args()
with wave.open(a.reference) as f:
    assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(2,2,48000)
    r=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,2).astype('float64')
x=np.fromfile(a.candidate_planar_f32,'<f4').reshape(2,-1).T
assert r.shape==x.shape and np.isfinite(x).all()
y=(np.clip(x,-1,1)*32767).astype('int16').astype('float64')
d=y-r
rms=lambda v: np.sqrt(np.mean(np.square(v)))
print('frames=%d snr_db=%.6f rmse_lsb=%.6f max_abs_lsb=%d diff_samples=%d/%d ref_rms_lsb=%.3f peak_candidate_f32=%.6f' % (len(y),20*np.log10(rms(r)/rms(d)),rms(d),np.max(np.abs(d)),np.count_nonzero(d),d.size,rms(r),np.max(np.abs(x))))

if a.seams:
    chunk,overlap=a.seams; T=len(y)//1920
    assert len(y)==T*1920 and chunk>overlap>=0
    owned=start=0;last=max(T-chunk,0);seams=[]
    while owned<T:
        start=min(start,last);end=min(start+chunk,T)
        owned=end if start==last else end-overlap//2
        if owned<T:seams.append(owned*1920)
        start+=chunk-overlap
    if seams:
        take=np.concatenate([np.arange(max(0,s-960),min(len(y),s+960)) for s in seams])
        print('seams_s=%s seam_band_ms=+-20 snr_db=%.6f rmse_lsb=%.6f max_abs_lsb=%d' %
              (','.join('%.2f'%(v/48000) for v in seams),20*np.log10(rms(r[take])/rms(d[take])),rms(d[take]),np.max(np.abs(d[take]))))
