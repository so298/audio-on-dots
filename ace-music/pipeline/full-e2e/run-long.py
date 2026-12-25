#!/usr/bin/env python3
"""Long-context inference experiment: actual 90s free generation with windowed DiT
and approximate F4 tiled VAE; independent exact replay of the same latent.
No lyrics, token IDs, PCM, latent or prompts written to public numeric results.
Run each mode beneath vm-bench/monitor.py; use private output dirs (mode 0700).
"""
import argparse, collections, hashlib, json, math, os, re, resource, shutil, subprocess, time, wave
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
for n in ('build','repo','up','index','private','results'):p.add_argument(n,type=lambda x:Path(x).resolve())
p.add_argument('--mode',choices=('generate','replay'),required=True)
a=p.parse_args();f=a.private
assert not a.results.exists(), 'numeric result already exists'
assert shutil.disk_usage(f.parent).free >= 512*1024*1024, 'insufficient free workspace space (512 MiB minimum)'
assert f.parent.is_dir()
env={k:v for k,v in os.environ.items() if not k.startswith(('NATIVE_','DIT_','LM_','AM_','OMP_','PROFILE_'))}
env.update(OMP_NUM_THREADS='8',AM_CPU_THREADS='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',NATIVE_CHUNK='383',NATIVE_OVERLAP='16',NATIVE_HEAD='direct',NATIVE_TRIM='off',AM_DIT_NATIVE_INDEX=str(a.index))
def flags(s):return dict(v.split('=',1) for v in s.split())
ditflags=flags('DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_DIRECT_QPACK=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_SCAN_PAIR=1 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_TURN_ACC=1 DIT_TURN_M=8 DIT_TURN_KBLOCK=2 DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1')
common=flags('NATIVE_INPLACE_PHASE=1 NATIVE_PACK_DIRECT=1 NATIVE_SHARE_PACKED=1 NATIVE_DROP_PACKED_WEIGHTS=1 NATIVE_ARENA_HUGE=1 NATIVE_FINAL_FUSE=2 NATIVE_POOL_MIB=0')
f4flags=flags('NATIVE_TAIL_FROM=2 NATIVE_TAIL_STRIP=768 NATIVE_FREQ_STRIP=0 NATIVE_ARENA_MIB=2560 NATIVE_WINO_BATCH=23456 NATIVE_WINO_PHASE=23456 NATIVE_WINO_VARIANT=f4 NATIVE_WINO_PHASE_VARIANT=f4 NATIVE_WINO_TILES=2048')
exactflags=flags('NATIVE_TAIL_FROM=4 NATIVE_TAIL_STRIP=512 NATIVE_FREQ_STRIP=80 NATIVE_ARENA_MIB=1280')
env.update(ditflags,**common)
env.update(f4flags if a.mode=='generate' else exactflags)
native=a.build/('f4' if a.mode=='generate' else 'exact')/'native-fast';env['NATIVE_BIN']=str(native)
src=a.repo/'ace-music/benchmarks/smoke-request.json'
assert src.read_bytes()==(a.up/'smoke-request.json').read_bytes(),'request differs from original local fixture'
request=json.loads(src.read_text())
assert not request.get('music_tokens') and not request.get('plan') and not request.get('source_tokens') and not request.get('streaming',False),'actual independent original text request required'
assert request.get('lm_batch_size',1)==request.get('synth_batch_size',1)==1
m=a.up/'models'
lm=m/'ACE-Music-V1-Flash-lm-Q5_K_M.gguf';dit=m/'ACE-Music-V1-Flash-dit-Q5_K_M.gguf';vae=m/'ACE-Music-V1-Flash-decoder-F32.gguf'
wrapper=a.repo/'ace-music/pipeline/decode-latent.sh'
for path in (a.build/'app/am-synth',native,lm,dit,vae,wrapper,a.index):assert path.is_file()
def psnap():
 row=list(map(int,open('/proc/stat').readline().split()[1:9]));return(row[7],sum(row))
def usage():return resource.getrusage(resource.RUSAGE_CHILDREN)
def cpu(r):return r.ru_utime+r.ru_stime
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fraction(t):return None if t[1]<=0 else 100*t[0]/t[1]
def proc(cmd,log):
 s=psnap();r=usage();t=time.monotonic()
 with log.open('w') as o,subprocess.Popen(list(map(str,cmd)), stdout=o, stderr=subprocess.STDOUT,env=env) as child:
  pid,status,u=os.wait4(child.pid,0)
  assert pid==child.pid
  rc=child.returncode=os.waitstatus_to_exitcode(status)
 elapsed=time.monotonic()-t;r1=usage();s1=psnap()
 if rc:raise RuntimeError(f'failed stage {log.name}: {rc}')
 return dict(wall_s=elapsed,cpu_s=cpu(r1)-cpu(r),user_cpu_s=r1.ru_utime-r.ru_utime,system_cpu_s=r1.ru_stime-r.ru_stime,minor_faults=r1.ru_minflt-r.ru_minflt,major_faults=r1.ru_majflt-r.ru_majflt,peak_child_rss_kib=u.ru_maxrss,guest_steal_pct=fraction((s1[0]-s[0],s1[1]-s[1])))
def timings(log,pattern,keys):
 output=[]
 for row in re.findall(pattern,log):
  r=dict(zip(keys,row));v={}
  for k,e in r.items():v[k]=float(e) if k in ('wall_s','cpu_s') else int(e)
  steal=v.pop('steal_ticks');total=v.pop('guest_ticks');v['guest_steal_pct']=fraction((steal,total))
  output.append(v)
 return output
start=time.monotonic();s0=psnap();r0=usage()
if a.mode=='generate':
 f.mkdir(mode=0o700,exist_ok=False)
 synth=proc([a.build/'app/am-synth','--lm',lm,'--dit',dit,'--decoder',vae,'--device','CPU','--request',src,'--duration','90','--steps','15','--lm-seed','42','--seed','42','--low-vram','--vae-chunk','128','--vae-overlap','16','--latent-only','--windowed-latents','--latent',f/'song.latent','--out',f/'unused.wav'],f/'synth.log')
else:
 assert f.is_dir() and (f/'f4/decoded-planar.f32').is_file(), 'actual F4 stage must have completed successfully first'
 assert not (f/'exact').exists() and not (f/'exact.log').exists()
 synth=None
info=(f/'synth.log').read_text()
assert '[Long] strict-offload windowed latents' in info and '[DiT Ultra] Native CPU backend' in info and '[LM-native]' not in info
track=json.loads((f/'unused.json').read_text())
# Code identities are inspected only in process; never record them in numeric JSON.
numcodes=len(track['music_tokens'].split(','));assert 0<numcodes<=2250
latent=f/'song.latent';x=np.fromfile(latent,dtype='<f4');assert x.size==numcodes*128 and np.isfinite(x).all()
latdigest=sha(latent) # local compare only; not published
receipt=f/'latent.sha256'
if a.mode=='generate':
 receipt.write_text(latdigest+'\n')
else:
 assert receipt.is_file() and receipt.read_text().strip()==latdigest, 'same-latent receipt mismatch'
name='f4' if a.mode=='generate' else 'exact'
dec=proc(['sh',wrapper,a.repo/'ace-music/native',vae,latent,f/name],f/(name+'.log'))
assert sha(latent)==latdigest
wall=time.monotonic()-start;r1=usage();s1=psnap()
pcmfile=f/name/'decoded.wav';planar=f/name/'decoded-planar.f32'
def readpcm(path):
 with wave.open(str(path)) as w:
  assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,numcodes*1920)
  return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')
pcm=readpcm(pcmfile);floats=np.fromfile(planar,dtype='<f4')
assert floats.size==numcodes*3840 and np.isfinite(floats).all()
di=timings(info,r'\[Long window\] start=(\d+) end=(\d+) overlap=(\d+) redo=(\d+) wall_s=([\d.]+) cpu_s=([\d.]+) cumulative_peak_rss_kib=(\d+) guest_ticks=(\d+) steal_ticks=(\d+)',('start','end','overlap','redo','wall_s','cpu_s','cumulative_peak_rss_kib','guest_ticks','steal_ticks'))
shapes=re.findall(r'\[DiT Ultra\] Prepared T=(\d+) P=(\d+) L=(\d+)',info)
solves=re.findall(r'\[DiT\] Generated: T=(\d+), (\d+) evaluations, (\d+) ms',info)
assert len(di)==len(shapes)==len(solves)>0, 'window instrumentation incomplete'
front=0
for q,(t,p,l),(st,ev,ms) in zip(di,shapes,solves):
 q.update(frames=q['end']-q['start'],novel_frames=q['end']-front,evals=int(ev),prompt_tokens=int(p),lyric_tokens=int(l),padded_frames=int(t),solver_wall_s=int(ms)/1000)
 assert q['frames']==int(t)==int(st)<=768 and q['start']==max(0,front-256) and q['overlap']==front-q['start'] and q['novel_frames']>0
 assert q['redo']<=q['overlap'] and q['evals']==16
 front=q['end']
assert front==numcodes
de=(f/(name+'.log')).read_text()
parts=timings(de,r'\[Long partition\] start=(\d+) end=(\d+) owned_start=(\d+) owned_end=(\d+) wall_s=([\d.]+) cpu_s=([\d.]+) cumulative_peak_rss_kib=(\d+) guest_ticks=(\d+) steal_ticks=(\d+)',('start','end','owned_start','owned_end','wall_s','cpu_s','cumulative_peak_rss_kib','guest_ticks','steal_ticks'))
front=0
for q in parts:
 assert q['owned_start']==front and q['start']<=front<q['owned_end']<=q['end']
 assert q['end']<=numcodes
 q.update(frames=q['end']-q['start'],novel_frames=q['owned_end']-front);front=q['owned_end']
assert front==numcodes and len(parts)>0
match=re.search(r'pass=0 frames=(\d+) wall=([\d.]+) prepare=([\d.]+) conv=([\d.]+) other=([\d.]+)',de)
assert match and int(match[1])==numcodes
data={'type':'actual original text request, explicit windowed latent generation + independent approximate F4 tiled decoder' if synth else 'exact VAE-v2 replay only of same completed 90-second request latent',
 'condition':{'original_request_sha256':sha(src),'requested_s':90,'plan_seed':42,'seed':42,'steps':15,'lm':'GGML Q5_K_M','dit':'native ultra2 all-on Q5_K_M','dit_mode':'windowed latent, max768, shared256, stride512; no streaming PCM crossfade','kernel_env':dict(common,**(f4flags if synth else exactflags)),'dit_kernel_env':ditflags,'vae_path':name,'vae_chunk':383,'vae_overlap':16,'workers':8,'app_binary_sha256':sha(a.build/'app/am-synth'),'vae_binary_sha256':sha(native)},
 'output_duration':{'requested_s':90,'actual_s':numcodes/25.,'generated_codes':numcodes,'returned_full_duration':numcodes==2250,'acoustic_stop_logged':bool(re.search(r'\[LM\] Music song 0: stop at step',info))},
 'synthesis_process':synth,'decoder_process':dec,'timing':{'wall_s':wall,'cpu_s':cpu(r1)-cpu(r0),'peak_child_rss_kib':r1.ru_maxrss,'guest_steal_pct':fraction((s1[0]-s0[0],s1[1]-s0[1]))},
 'dit_windows':di,'vae_partitions':parts,'decoder_pass':dict(zip(('frames','wall_s','prepare_s','conv_s','other_s'),(int(match[1]),*[float(v) for v in match.groups()[1:]]))),
 'scope':'Per-window/partition RSS is cumulative process high-water mark, not isolated window peak; guest steal is whole-VM counters, not process attribution.',
 'technical_pcm_checks':{'channels':2,'sample_rate':48000,'frames':numcodes*1920,'finite_float32':True,'pcm16_nonzero_samples':int(np.count_nonzero(pcm)),'pcm16_clipped_fraction':float(np.mean(np.abs(pcm.astype(np.int32))>=32767))}}
if synth:
 rows=collections.defaultdict(lambda:{'wall_s':0.,'cpu_s':0.,'calls':0})
 for n,wt,ct in re.findall(r'\[E2E stage\] (\w+) wall_s=([\d.]+) cpu_s=([\d.]+)',info):
  rows[n]['wall_s']+=float(wt);rows[n]['cpu_s']+=float(ct);rows[n]['calls']+=1
 assert set(rows)=={'Plan','Music','DiT'} and rows['DiT']['calls']==len(di)
 rows['Process / load / other']={k:synth[k]-sum(v[k] for v in rows.values()) for k in ('wall_s','cpu_s')}
 rows['VAE (process + format)']={k:dec[k] for k in ('wall_s','cpu_s')}
 data['stage']=dict(rows)
else:
 approx=readpcm(f/'f4/decoded.wav')
 approx_f=np.fromfile(f/'f4/decoded-planar.f32',dtype='<f4')
 assert approx_f.shape==floats.shape and np.isfinite(approx_f).all()
 diff=approx.astype(np.int32)-pcm.astype(np.int32);rms=float(np.sqrt(np.mean(diff.astype(np.float64)**2)))
 ref_rms=float(np.sqrt(np.mean(pcm.astype(np.float64)**2)))
 data['same_latent_approximate_vs_exact']={'latent_unchanged_during_replay':True,'compared_pcm16_samples':int(diff.size),'differing_samples':int(np.count_nonzero(diff)),'max_abs_lsb':int(np.max(abs(diff))),'pcm16_snr_db':20*math.log10(ref_rms/rms) if ref_rms and rms else None,'float32_bitwise_identical':bool(np.array_equal(approx_f.view(np.uint32),floats.view(np.uint32))),'float32_max_abs':float(np.max(abs(approx_f-floats))),'comparison':'same generated windowed latent, same 383/16 partition; no time/gain alignment or waveform reconstruction'}
a.results.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print(f'{name} completed: {numcodes/25:.2f}s; {len(di)} DiT windows; {len(parts)} decoder partitions; wall={wall:.3f}s; decoder={dec["wall_s"]:.3f}s',flush=True)
