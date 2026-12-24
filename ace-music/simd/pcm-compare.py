"""Compare two uncompressed 16-bit integer PCM WAV files without rescaling or alignment."""
import sys,wave,numpy as np,json
def read(p):
 with wave.open(p,'rb') as f:
  assert f.getsampwidth()==2
  return (f.getframerate(),f.getnchannels()),np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('float64')
sa,a=read(sys.argv[1]);sb,b=read(sys.argv[2]);assert sa==sb and a.shape==b.shape
e=a-b;r=np.sqrt(np.mean(e**2))
print(json.dumps(dict(snr_db=20*np.log10(np.sqrt(np.mean(a**2))/r) if r else 'inf',rms_error_pcm=r,max_error_pcm=float(np.abs(e).max()),corr=float(np.corrcoef(a,b)[0,1]),exact_percent=100*np.mean(e==0),samples=int(len(a)),sample_rate=sa[0],channels=sa[1]),indent=2))
