#!/usr/bin/env python3
"""Replay only the completed long latent with opt-in final F4 suffix crop.
Verify untouched partitions, seam-band and whole-output numerical comparisons.
No raw model/input/output data are written to the public JSON result.
"""
import argparse,hashlib,json,math,os,re,resource,subprocess,time,wave
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
for n in ('binary','repo','up','private','f4_result','exact_result','results'):p.add_argument(n,type=lambda v:Path(v).resolve())
a=p.parse_args();f=a.private;latent=f/'song.latent'
assert not a.results.exists() and not (f/'tail').exists() and not (f/'tail.log').exists()
b=json.loads(a.f4_result.read_text());x=json.loads(a.exact_result.read_text())
n=b['output_duration']['generated_codes'];assert n==x['output_duration']['generated_codes']
assert x['same_latent_approximate_vs_exact']['latent_unchanged_during_replay']
receipt=(f/'latent.sha256').read_text().strip()
assert hashlib.sha256(latent.read_bytes()).hexdigest()==receipt and latent.stat().st_size==n*512
assert len(b['vae_partitions'])>=2
last=b['vae_partitions'][-1];old=n-last['owned_start'];assert 0<old<383
# Reuse exactly the previous F4 kernel flags; only add the explicitly opt-in crop.
env={k:v for k,v in os.environ.items() if not k.startswith(('NATIVE_','DIT_','LM_','AM_','OMP_','PROFILE_'))}
env.update(OMP_NUM_THREADS='8',AM_CPU_THREADS='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',NATIVE_BIN=str(a.binary),NATIVE_HEAD='direct',NATIVE_TRIM='off',NATIVE_CHUNK='383',NATIVE_OVERLAP='16',NATIVE_TAIL_ONLY_TRIM='1')
env.update(b['condition']['kernel_env'])
def snap():
 row=list(map(int,open('/proc/stat').readline().split()[1:9]));return(row[7],sum(row))
def usage():return resource.getrusage(resource.RUSAGE_CHILDREN)
def cpu(u):return u.ru_utime+u.ru_stime
s0=snap();r0=usage();t0=time.monotonic()
with (f/'tail.log').open('w') as log,subprocess.Popen(['sh',str(a.repo/'ace-music/pipeline/decode-latent.sh'),str(a.repo/'ace-music/native'),str(a.up/'models/ACE-Music-V1-Flash-decoder-F32.gguf'),str(latent),str(f/'tail')],stdout=log,stderr=subprocess.STDOUT,env=env) as proc:
 pid,status,u=os.wait4(proc.pid,0);assert pid==proc.pid
 rc=proc.returncode=os.waitstatus_to_exitcode(status)
 assert rc==0,f'exit {rc}'
wall=time.monotonic()-t0;r1=usage();s1=snap()
assert hashlib.sha256(latent.read_bytes()).hexdigest()==receipt
log=(f/'tail.log').read_text()
rows=[]
for row in re.findall(r'\[Long partition\] start=(\d+) end=(\d+) owned_start=(\d+) owned_end=(\d+) wall_s=([\d.]+) cpu_s=([\d.]+) cumulative_peak_rss_kib=(\d+) guest_ticks=(\d+) steal_ticks=(\d+)',log):
 st,en,os_,oe,w,c,rss,g,s=row
 rows.append(dict(start=int(st),end=int(en),owned_start=int(os_),owned_end=int(oe),wall_s=float(w),cpu_s=float(c),cumulative_peak_rss_kib=int(rss),guest_steal_pct=100*int(s)/int(g)))
assert len(rows)==len(b['vae_partitions'])
for v,q in zip(rows,b['vae_partitions']):
 assert all(v[k]==q[k] for k in ('start','end','owned_start','owned_end'))
# One suffix log per stereo branch, precisely same crop.
crops=[list(map(int,m)) for m in re.findall(r'\[Tail suffix\] original_rows=(\d+) crop_start=(\d+) crop_end=(\d+) owned_rows=(\d+) halo_rows=(\d+)',log)]
assert len(crops)==2 and crops[0]==crops[1],('opt-in crop was not exercised in both branches',len(crops))
orig,lo,hi,owned,guard=crops[0];assert orig==hi==383*4 and owned==old*4 and guard>=48 and hi-lo==owned+guard
def load(name):
 floats=np.fromfile(f/name/'decoded-planar.f32',dtype='<f4').reshape(2,-1)
 with wave.open(str(f/name/'decoded.wav')) as w:
  assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,n*1920)
  pcm=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').reshape(-1,2).T
 assert floats.shape==pcm.shape==(2,n*1920) and np.isfinite(floats).all()
 return floats,pcm
new,np_=load('tail');prev,pp=load('f4');exact,ep=load('exact')
seam=last['owned_start']*1920;total=n*1920
def compare(af,ap,bf,bp,lo,hi):
 af=af[:,lo:hi];bf=bf[:,lo:hi];ap=ap[:,lo:hi];bp=bp[:,lo:hi]
 delta=ap.astype(np.int32)-bp.astype(np.int32)
 err_rms=float(np.sqrt(np.mean(delta.astype(np.float64)**2)));ref_rms=float(np.sqrt(np.mean(bp.astype(np.float64)**2)))
 return {'compared_samples':int(delta.size),'different_samples':int(np.count_nonzero(delta)),'max_abs_lsb':int(np.max(abs(delta))),'pcm16_snr_db':20*math.log10(ref_rms/err_rms) if err_rms and ref_rms else None,'float32_bitwise_identical':bool(np.array_equal(af.view(np.uint32),bf.view(np.uint32))),'float32_max_abs':float(np.max(abs(af-bf)))}
quality={}
for scope,l,h in [('whole',0,total),('unchanged_prefix',0,seam),('last_owned',seam,total),('seam_pm20ms',seam-960,min(total,seam+960))]:
 quality[scope]={'vs_same_F4':compare(new,np_,prev,pp,l,h),'vs_exact_V2':compare(new,np_,exact,ep,l,h)}
result={'type':'same generated long latent replay only; final suffix crop, NOT a new E2E run',
        'condition':{'f4_flags':b['condition']['kernel_env'],'NATIVE_TAIL_ONLY_TRIM':'1','workers':8,'duration_s':n/25,'same_latent_receipt_ok':True,'binary_sha256':hashlib.sha256(a.binary.read_bytes()).hexdigest()},
        'candidate_process':{'wall_s':wall,'cpu_s':cpu(r1)-cpu(r0),'user_cpu_s':r1.ru_utime-r0.ru_utime,'system_cpu_s':r1.ru_stime-r0.ru_stime,'minor_faults':r1.ru_minflt-r0.ru_minflt,'major_faults':r1.ru_majflt-r0.ru_majflt,'peak_child_rss_kib':u.ru_maxrss,'guest_steal_pct':100*(s1[0]-s0[0])/(s1[1]-s0[1])},
        'prior_f4_process':b['decoder_process'],'exact_v2_process':x['decoder_process'],'partitions':rows,
        'crop':{'original_post_stride_rows':orig,'crop_origin':lo,'crop_end':hi,'kept_rows':hi-lo,'owned_rows':owned,'left_guard_rows':guard,'owned_latent_frames':old,'original_latent_window':383,'math_guard_rows':18,'conservative_F4_arithmetic_guard_rows':48,'pre_crop_graph_prefix_unchanged':True,'stereo_branches':len(crops),'rule':'only final baseline slab; original owner bounds, identity of complete preceding partitions and mod4 relative slab phase preserved'},
        'quality':quality}
a.results.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(f'crop replay wall={wall:.3f}s, last partition {rows[-1]["wall_s"]:.3f}s, kept={hi-lo}/{orig} rows, old new frames={old}; prefix f32 exact={quality["unchanged_prefix"]["vs_same_F4"]["float32_bitwise_identical"]}; whole max LSB vs F4={quality["whole"]["vs_same_F4"]["max_abs_lsb"]}, vs exact={quality["whole"]["vs_exact_V2"]["max_abs_lsb"]}',flush=True)
# Never silently adopt if any pre-tail data changed.
if not quality['unchanged_prefix']['vs_same_F4']['float32_bitwise_identical']:raise SystemExit('non-last-f32 parity gate FAILED')
if quality['whole']['vs_same_F4']['max_abs_lsb']>1:raise SystemExit('tail-approximation numerical guardrail FAILED (max>1 LSB vs same F4)')
