#!/usr/bin/env python3
"""Full ACE implementation end-to-end, original 30s fixture; write ONLY numeric.json for publication.
Private directory must be new. Run underneath the vm-scaling monitor/lock; never share private byproducts.
Usage: run.py APP repo upstream native_decoder index private_directory numeric.json [--chunk 128] [--ggml-dit]
"""
import argparse, collections, hashlib, json, math, os, re, resource, subprocess, time, wave
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
for key in ('app','repo','up','native','index','private','results'): p.add_argument(key,type=lambda x:Path(x).resolve())
p.add_argument('--chunk',type=int,default=128)
p.add_argument('--ggml-dit',action='store_true');p.add_argument('--head',choices=['direct','default'],default='direct')
p.add_argument('--trim',choices=['owned','off'],default='owned')
p.add_argument('--native-dir',type=Path,help='directory containing index_gguf.py; defaults to repo/ace-music/native')
p.add_argument('--kernel-env', action='append',default=[],metavar='KEY=VALUE',help='allowlisted verified numeric/boolean kernel flag; recorded in result')
p.add_argument('--experimental-lm-index',type=Path,help='native LM is NOT bit-equivalent to GGML. A separate experiment, never the strict baseline.')
p.add_argument('--same-tile-planar-reference',type=Path,help='existing trusted reference with this exact latent and chunk/overlap schedule; stays private')
p.add_argument('--verified-dit-v1',action='store_true',help='expand the 19 exact-verified flags; requires matching ultra2 source')
p.add_argument('--final-stable-dit',action='store_true',help='tuned phase2 + verified SIMD cold weight pack, strict5 source; explicitly excludes the neutral Q5-fuse branch')
p.add_argument('--verified-strip512',action='store_true',help='use verified four-band in-place decoder at 383/16; requires current native VAE')
p.add_argument('--verified-arena1280',action='store_true',help='exact verified 383/16 + time512/freq80 arena/THP/native-final-fuse2; requires the corresponding VAE binary')
p.add_argument('--experimental-native-f4-reference',type=Path,help='private original full native run directory (plan, 727 codes, latent, strict PCM); compare after actual native free sampling ONLY, never a 30s GGML claim')
p.add_argument('--experimental-f4-refs',nargs=2,type=Path,metavar=('STRICT_383_F32','MATCHING_STANDALONE_F4_F32'),help='separate approximate F(4,3) experiment; requires both same-latent 383/16 refs and checks 1-LSB bound')
p.add_argument('--verified-lm-stream',action='store_true',help='experimental native LM v1 interleaved Q5/Q6; requires matched sidecar and known header snapshot')
a=p.parse_args()
if a.verified_dit_v1:
 if a.ggml_dit: raise SystemExit('verified native flags cannot select GGML')
 a.kernel_env+='DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_DIRECT_QPACK=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_SCAN_PAIR=1 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_TURN_ACC=1 DIT_TURN_M=8 DIT_TURN_KBLOCK=2 DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1'.split()
if a.final_stable_dit:
 if a.ggml_dit or a.verified_dit_v1:raise SystemExit('choose exactly one native DiT configuration')
 a.kernel_env+='DIT_TURN=2 DIT_PAIR=1 DIT_SCAN_VALUES=0 DIT_NORM_VECTOR=1 DIT_QUANT_FAST=1 DIT_NOZERO=1 DIT_FFN_FUSE=1 DIT_ATTN_BATCH=4 DIT_CACHE_BF_WINDOW=1 DIT_ROPE_CACHE=1 DIT_GDN_CONST=1 DIT_PANEL_ACC=1 DIT_PAIR_ACC=1 DIT_PAIR_KBLOCK=2 DIT_WEIGHT_PACK=1'.split()
if a.verified_strip512:
 if (a.chunk,a.head,a.trim)!=(383,'direct','off'):raise SystemExit('four-band profile requires --chunk 383 --head direct --trim off')
 a.kernel_env+='NATIVE_TAIL_STRIP=512 NATIVE_TAIL_FROM=4 NATIVE_INPLACE_PHASE=1'.split()
if a.verified_arena1280:
 if a.verified_strip512 or (a.chunk,a.head,a.trim)!=(383,'direct','off'):raise SystemExit('arena1280 requires --chunk 383 --head direct --trim off; do not duplicate older strip profile')
 a.kernel_env+='NATIVE_TAIL_STRIP=512 NATIVE_TAIL_FROM=4 NATIVE_INPLACE_PHASE=1 NATIVE_FREQ_STRIP=80 NATIVE_PACK_DIRECT=1 NATIVE_SHARE_PACKED=1 NATIVE_DROP_PACKED_WEIGHTS=1 NATIVE_ARENA_MIB=1280 NATIVE_ARENA_HUGE=1 NATIVE_FINAL_FUSE=2 NATIVE_POOL_MIB=0'.split()
if a.experimental_native_f4_reference:
 if a.experimental_f4_refs or not a.experimental_lm_index or not a.verified_lm_stream:raise SystemExit('native F4 requires separate prior-native reference, immutable interleaved native LM and no 30s-specific F4 references')
 if a.verified_strip512 or a.verified_arena1280 or a.same_tile_planar_reference or (a.chunk,a.head,a.trim)!=(383,'direct','off'):raise SystemExit('invalid mix of strict and approximate decoder profiles')
 for item in ['song.latent','unused.json','decode/decoded.wav','decode/decoded-planar.f32']:
  if not (a.experimental_native_f4_reference/item).is_file():raise SystemExit('existing native free-generation reference missing')
if a.experimental_f4_refs:
 if a.experimental_lm_index or a.verified_strip512 or a.verified_arena1280 or a.same_tile_planar_reference or (a.chunk,a.head,a.trim)!=(383,'direct','off'):raise SystemExit('approximate decoder is a separate original-GGML-LM experiment; do not mix strict decoder flags or refs')
 if not all(p.is_file() and p.stat().st_size==11520000 for p in a.experimental_f4_refs): raise SystemExit('two matching full-length float references required')
if a.experimental_f4_refs or a.experimental_native_f4_reference:
 a.kernel_env+='NATIVE_TAIL_STRIP=768 NATIVE_TAIL_FROM=2 NATIVE_INPLACE_PHASE=1 NATIVE_FREQ_STRIP=0 NATIVE_PACK_DIRECT=1 NATIVE_SHARE_PACKED=1 NATIVE_DROP_PACKED_WEIGHTS=1 NATIVE_ARENA_MIB=2560 NATIVE_ARENA_HUGE=1 NATIVE_FINAL_FUSE=2 NATIVE_POOL_MIB=0 NATIVE_WINO_BATCH=23456 NATIVE_WINO_PHASE=23456 NATIVE_WINO_VARIANT=f4 NATIVE_WINO_PHASE_VARIANT=f4 NATIVE_WINO_TILES=2048'.split()
if a.verified_lm_stream:
 if not a.experimental_lm_index:raise SystemExit('LM sidecar is required')
 a.kernel_env+='LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 LM_TILE=8 LM_TILE2=1 LM_STREAM=1'.split()
# Shared-VM coordinator may defer optional free-generation without holding the lock.
if a.experimental_lm_index and (Path(__file__).resolve().parent/'.pause-native-runs').is_file():
 print('Optional generation deferred; no inference started, no benchmark output created.',flush=True)
 raise SystemExit(75)
a.private.mkdir(mode=0o700,parents=True,exist_ok=False)
if a.results.exists(): raise SystemExit('numeric result already exists')
f=a.private
m=a.up/'models'
orig=a.up/'specialized-30s-15steps-128-16.wav'
src=a.repo/'ace-music/benchmarks/smoke-request.json'
assert src.read_bytes()==(a.up/'smoke-request.json').read_bytes(),'different original request bytes'
request=json.loads(src.read_text())
assert not request.get('music_tokens') and not request.get('plan') and not request.get('streaming',False),'full text request required, not replay'
lm=m/'ACE-Music-V1-Flash-lm-Q5_K_M.gguf';dit=m/'ACE-Music-V1-Flash-dit-Q5_K_M.gguf';vae=m/'ACE-Music-V1-Flash-decoder-F32.gguf'
for path in [orig,src,a.app,a.native,lm,dit,vae,orig.with_suffix('.json'),Path(str(orig)+'.latent.f32')]: assert path.is_file(),path.name
assert a.ggml_dit or a.index.is_file()
if a.experimental_lm_index:
 # Explicit accuracy boundary; sidecar is local trusted metadata, not a permission bypass.
 regen=subprocess.check_output([os.sys.executable,a.repo/'ace-music/lm/inspect.py',lm])
 assert regen==a.experimental_lm_index.read_bytes(),'LM sidecar is not from selected checkpoint'
env={k:v for k,v in os.environ.items() if not (k.startswith(('NATIVE_','DIT_','LM_','AM_','OMP_'))) }
env.update(OMP_NUM_THREADS='8',AM_CPU_THREADS='8',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',NATIVE_CHUNK=str(a.chunk),NATIVE_OVERLAP='16',NATIVE_BIN=str(a.native))
if not a.ggml_dit:env['AM_DIT_NATIVE_INDEX']=str(a.index)
if a.head=='direct':env['NATIVE_HEAD']='direct'
env['NATIVE_TRIM']=a.trim
allowed={'NATIVE_WINO_BATCH','NATIVE_WINO_PHASE','NATIVE_WINO_VARIANT','NATIVE_WINO_PHASE_VARIANT','NATIVE_WINO_TILES','DIT_FFN_Q5_FUSE','NATIVE_FREQ_STRIP','NATIVE_PACK_DIRECT','NATIVE_SHARE_PACKED','NATIVE_DROP_PACKED_WEIGHTS','NATIVE_FINAL_FUSE','NATIVE_ARENA_MIB','NATIVE_ARENA_HUGE','NATIVE_HUGE_ALLOC','NATIVE_POOL_MIB','DIT_WEIGHT_PACK','DIT_ATTN_HEADGROUP','DIT_GDN_FUSE','DIT_GDN_REVERSE','NATIVE_TAIL_STRIP','NATIVE_TAIL_FROM','NATIVE_TAIL_COMPACT','NATIVE_TAIL_INPLACE','NATIVE_INPLACE_PHASE','DIT_QUANT_FAST','DIT_NOZERO','DIT_DIRECT_QPACK','DIT_FFN_FUSE','DIT_ATTN_BATCH','DIT_SCAN_PAIR','DIT_CACHE_BF_WINDOW','DIT_ROPE_CACHE','DIT_GDN_CONST','DIT_PANEL_ACC','DIT_PAIR_ACC','DIT_PAIR_KBLOCK','DIT_TURN_ACC','DIT_TURN_M','DIT_TURN_KBLOCK','DIT_TURN','DIT_PAIR','DIT_SCAN_VALUES','DIT_NORM_VECTOR','LM_TILE','LM_TILE2','LM_NOZERO','LM_GROUPED','LM_PACKED','LM_STREAM','LM_STREAM_TILE8'}
kernel_env={}
for spec in a.kernel_env:
 k,sep,v=spec.partition('=')
 if k.startswith('NATIVE_WINO_') and not (a.experimental_f4_refs or a.experimental_native_f4_reference):raise SystemExit('approximate decoder flag requires its two explicit references')
 if k not in allowed or not sep or not (re.fullmatch(r'[0-9]{1,5}|on|off|parallel',v) or (k in ('NATIVE_WINO_VARIANT','NATIVE_WINO_PHASE_VARIANT') and v=='f4')): raise SystemExit('invalid kernel flag')
 if k in kernel_env: raise SystemExit('duplicate kernel flag')
 kernel_env[k]=v
env.update(kernel_env)
assert 'AM_NATIVE_LM_INDEX' not in env
if a.experimental_lm_index:
 assert a.experimental_lm_index.is_file()
 env.update(AM_NATIVE_LM_INDEX=str(a.experimental_lm_index.resolve()))
def psnap():
 row=list(map(int,open('/proc/stat').readline().split()[1:9]));return(row[7],sum(row))
def usage(): return resource.getrusage(resource.RUSAGE_CHILDREN)
def proc(cmd,log):
 s=psnap();r=usage();t=time.monotonic()
 # A cumulative RUSAGE_CHILDREN maximum after the second process is NOT its own peak.
 # wait4 supplies this Linux child's peak, including separately waited descendants (not an RSS sum).
 with (f/log).open('w') as o, subprocess.Popen(cmd,stdout=o,stderr=subprocess.STDOUT,env=env) as child:
  try:
   pid,status,stage_usage=os.wait4(child.pid,0)
   assert pid==child.pid
   rc=child.returncode=os.waitstatus_to_exitcode(status)
  except BaseException:
   child.kill();child.wait();raise
 elapsed=time.monotonic()-t;u=usage();b=psnap()
 if rc: raise RuntimeError(f'failed private stage {log}, status={rc}')
 return dict(wall_s=elapsed,peak_process_tree_rss_kib=stage_usage.ru_maxrss,fs_input_blocks=stage_usage.ru_inblock,fs_output_blocks=stage_usage.ru_oublock,cpu_s=u.ru_utime+u.ru_stime-r.ru_utime-r.ru_stime,user_cpu_s=u.ru_utime-r.ru_utime,system_cpu_s=u.ru_stime-r.ru_stime,minor_faults=u.ru_minflt-r.ru_minflt,major_faults=u.ru_majflt-r.ru_majflt,voluntary_ctx_switches=u.ru_nvcsw-r.ru_nvcsw,involuntary_ctx_switches=u.ru_nivcsw-r.ru_nivcsw,guest_steal_pct=100*(b[0]-s[0])/(b[1]-s[1]),guest_steal_ticks=b[0]-s[0],guest_total_ticks=b[1]-s[1])
s0=psnap();r0=usage();start=time.monotonic()
synth=proc([a.app,'--lm',lm,'--dit',dit,'--decoder',vae,'--device','CPU','--request',src,'--duration','30','--steps','15','--lm-seed','42','--seed','42','--low-vram','--vae-chunk','128','--vae-overlap','16','--latent-only','--latent',f/'song.latent','--out',f/'unused.wav'],'synth.log')
wrapper=a.repo/'ace-music/pipeline/decode-latent.sh'
dec=proc(['sh',wrapper,a.native_dir or a.repo/'ace-music/native',vae,f/'song.latent',f/'decode'],'decode.log')
wall=time.monotonic()-start;s1=psnap();r1=usage()
cpu=r1.ru_utime+r1.ru_stime-r0.ru_utime-r0.ru_stime
# Persist ONLY counters before acceptance checks. A later quality mismatch must not destroy timing evidence.
(f/'transport-metrics.json').write_text(json.dumps({'wall_s':wall,'cpu_s':cpu,'peak_rss_kib':r1.ru_maxrss,'synthesis_process':synth,'vae_process':dec,'guest_steal_pct':100*(s1[0]-s0[0])/(s1[1]-s0[1])},indent=2)+'\n')
# Validation excluded from all inference timers. Compare newly generated plan, codes, final latent and PCM.
info=(f/'synth.log').read_text()
assert ('[DiT Ultra] Native CPU backend' in info)==(not a.ggml_dit),'native backend selection mismatch'
assert ('[LM-native] experimental separated CPU bridge' in info)==bool(a.experimental_lm_index),'LM selection mismatch'
rows=collections.defaultdict(lambda:{'wall_s':0.,'cpu_s':0.,'calls':0})
for name,wall_s,cpu_s in re.findall(r'\[E2E stage\] (\w+) wall_s=([\d.]+) cpu_s=([\d.]+)',info):
 q=rows[name];q['wall_s']+=float(wall_s);q['cpu_s']+=float(cpu_s);q['calls']+=1
assert set(rows)=={'Plan','Music','DiT'} and rows['Music']['calls']==rows['DiT']['calls']==1,('incomplete stages',list(rows))
for name in ('Plan','Music'):
 stage_work=re.findall(r'\[LM\] '+name+r': (\d+) tokens over (\d+) songs, (\d+) steps,',info)
 assert len(stage_work)==rows[name]['calls']
 # "tokens" includes forced/prefix material; use steps for comparing sampled work.
 rows[name]['logged_tokens_per_call']=[int(tok) for tok,_,_ in stage_work]
 rows[name]['sample_steps_per_call']=[int(steps_) for _,_,steps_ in stage_work]
lm_detail={}
for m_ in re.finditer(r'\[E2E LM detail\] (Plan|Music) prefill_wall=([\d.]+) prefill_cpu=([\d.]+) eval_wall=([\d.]+) eval_cpu=([\d.]+) draw_wall=([\d.]+) draw_cpu=([\d.]+)',info):
 name,*values=m_.groups()
 labels=('prefill_wall','prefill_cpu','eval_wall','eval_cpu','draw_wall','draw_cpu')
 dest=lm_detail.setdefault(name,dict.fromkeys(labels,0.0))
 for k,v in zip(labels,values): dest[k]+=float(v)
rows['Process / load / other']={k:synth[k]-sum(v[k] for v in rows.values()) for k in ('wall_s','cpu_s')}
rows['VAE (process + format)']={k:dec[k] for k in ('wall_s','cpu_s')}
if 'guest_total_ticks' in synth:
 g={}
 for n,total,stolen in re.findall(r'\[E2E guest\] (\w+) total_ticks=(\d+) steal_ticks=(\d+)', info):
  pair=g.setdefault(n,[0,0]);pair[0]+=int(total);pair[1]+=int(stolen)
 if set(g)=={'Plan','Music','DiT'}:
  other=[synth['guest_total_ticks']-sum(v[0] for v in g.values()), synth['guest_steal_ticks']-sum(v[1] for v in g.values())]
  g['Process / load / other']=other
 g['VAE (process + format)']=[dec['guest_total_ticks'],dec['guest_steal_ticks']]
 for k,(total,stolen) in g.items():
  if total>0 and 0<=stolen<=total: rows[k]['guest_steal_pct']=100*stolen/total
a0=json.loads(orig.with_suffix('.json').read_text()); a1=json.loads((f/'unused.json').read_text())
tokens0=a0['music_tokens'].split(',');tokens1=a1['music_tokens'].split(',')
match=sum(x==y for x,y in zip(tokens0,tokens1)); first_diff=next((i for i,(x,y) in enumerate(zip(tokens0,tokens1)) if x!=y),None); plan_eq=a0['plan']==a1['plan']
latent0=np.fromfile(str(orig)+'.latent.f32',dtype='<f4'); latent1=np.fromfile(f/'song.latent',dtype='<f4')
assert latent0.shape==(96000,) and np.isfinite(latent1).all()
assert len(tokens1)>0 and latent1.size==len(tokens1)*128, 'generated code count must explain the actual latent'
if not a.experimental_lm_index:assert len(tokens1)==750 and latent1.shape==latent0.shape,'strict path must return exact 30s'
def pcm(path,expected):
 with wave.open(str(path)) as w:
  assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,expected)
  return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')
pcm0=pcm(orig,1440000);pcm1=pcm(f/'decode/decoded.wav',len(tokens1)*1920)
same_length=pcm0.shape==pcm1.shape
# Even if exact durations are equal, original-waveform error is not a quality score when codes/latent differ.
latbit=(latent0.tobytes()==latent1.tobytes())
err=(pcm1.astype(np.int32)-pcm0) if same_length and latbit else None
rms=float(np.sqrt(np.mean(err.astype('float64')**2))) if err is not None else None
snr=20*math.log10(float(np.sqrt(np.mean(pcm0.astype('float64')**2)))/rms) if rms else None
data={'type':'actual non-streaming text-to-PCM16 E2E; not replay','condition':{'request_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'lm':'native Q5_K_M (non-equivalent sampler path)' if a.experimental_lm_index else 'GGML Q5_K_M','dit':'GGML Q5_K_M' if a.ggml_dit else 'native ultra Q5_K_M','duration_s':30,'plan_seed':42,'seed':42,'steps':15,'dit_evaluations':16,'vae_chunk':a.chunk,'vae_overlap':16,'vae_head':a.head,'vae_trim':a.trim,'workers':8,'kernel_env':kernel_env,'synth_binary_sha256':hashlib.sha256(a.app.read_bytes()).hexdigest(),'vae_binary_sha256':hashlib.sha256(a.native.read_bytes()).hexdigest()},'e2e':{'wall_s':wall,'cpu_s':cpu,'peak_child_rss_kib':r1.ru_maxrss,'guest_steal_pct':100*(s1[0]-s0[0])/(s1[1]-s0[1]),'cpu_equivalents':cpu/wall},'stage':dict(rows),'lm_detail_s':lm_detail,'synthesis_process':synth,'vae_process':dec,'quality_vs_original_ggml':{'plan_identical':plan_eq,'tokens_original':len(tokens0),'tokens_generated':len(tokens1),'tokens_equal_same_pos':match,'first_divergent_acoustic_code_index':first_diff,'latent_bit_exact':latbit,'latent_max_abs':float(np.max(abs(latent1-latent0))) if same_length else None,'pcm16_exact_fraction':float(np.count_nonzero(err==0)/err.size) if err is not None else None,'pcm16_snr_db':snr,'pcm16_max_abs_lsb':int(np.max(abs(err))) if err is not None else None,'pcm16_total_samples':int(pcm1.size)}}
data['output_duration']={'requested_s':30,'actual_s':pcm1.size/(2*48000),'returned_full_requested_duration':len(tokens1)==750,'generated_codes':len(tokens1),'acoustic_stop_logged':bool(re.search(r'\[LM\] Music song 0: stop at step',info))}
if a.same_tile_planar_reference and not latbit:
 data['same_tile_float_pcm']={'schedule':f'{a.chunk}/16','same_input_as_reference':False,'bitwise_identical':None,'reason':'incoming latent differs; no same-latent comparison is applicable'}
if a.same_tile_planar_reference and latbit:
 # This metric means only a new-vs-reference decoder comparison when the incoming latent is identical.
 expected=a.same_tile_planar_reference
 actual=f/'decode/decoded-planar.f32'
 assert actual.stat().st_size==expected.stat().st_size==11520000
 def identical(a,b):
  with a.open('rb') as lhs,b.open('rb') as rhs:
   while True:
    x=lhs.read(1<<20);y=rhs.read(1<<20)
    if x!=y:return False
    if not x:return True
 data['same_tile_float_pcm']={'schedule':f'{a.chunk}/16','bytes':actual.stat().st_size,'same_input_as_reference':bool(latbit),'bitwise_identical':identical(actual,expected)}
if a.experimental_f4_refs:
 if not latbit:raise SystemExit('inapplicable approx waveform comparison: upstream latent differs')
 strict_ref,f4_ref=a.experimental_f4_refs;act=f/'decode/decoded-planar.f32'
 strictf=np.fromfile(strict_ref,dtype='<f4').reshape(2,-1);appf=np.fromfile(act,dtype='<f4').reshape(2,-1)
 assert strictf.shape==appf.shape==(2,1440000) and np.isfinite(appf).all()
 strict16=(np.clip(strictf.T,-1,1)*32767).astype('<i2').ravel()
 err=pcm1.astype(np.int32)-strict16.astype(np.int32);rms=float(np.sqrt(np.mean(err.astype(np.float64)**2)))
 q={'scope':'approximate F(4,3) 2048-tile-group vs strict 383/16 SAME latent; no gain/time alignment','float_bit_identical_to_strict_383':np.array_equal(appf.view(np.uint32),strictf.view(np.uint32)),'float_bit_identical_to_same_F4_standalone':act.read_bytes()==f4_ref.read_bytes(),'pcm16_compared_samples':int(err.size),'pcm16_differing_samples':int(np.count_nonzero(err)),'pcm16_max_abs_lsb':int(np.max(np.abs(err))),'pcm16_snr_db':float(20*np.log10(np.sqrt(np.mean(strict16.astype(np.float64)**2))/rms)) if rms else None,'float_max_abs':float(np.max(np.abs(appf-strictf)))}
 data['approximate_decoder_vs_strict']=q
 data['type']='actual full 30s text-to-PCM16 E2E; approximate VAE only, not a strict PCM match'
if a.experimental_native_f4_reference:
 refdir=a.experimental_native_f4_reference
 prev=json.loads((refdir/'unused.json').read_text());prev_codes=prev['music_tokens'].split(',')
 bytes_match=(f/'song.latent').read_bytes()==(refdir/'song.latent').read_bytes()
 proof={'scope':'against same historical native (free-sampled, not GGML) strict 383/16; prior reference opened only after actual generation','plan_exact':a1['plan']==prev['plan'],'current_codes':len(tokens1),'reference_codes':len(prev_codes),'codes_all_equal':tokens1==prev_codes,'latent_bit_exact':bytes_match,'latent_f32_elements':int(latent1.size),'output_s':len(tokens1)/25}
 if not (proof['plan_exact'] and proof['codes_all_equal'] and bytes_match and len(tokens1)==len(prev_codes)==727 and latent1.size==93056):raise SystemExit('native E2E sampled different text/code/latent; waveform comparison not applicable')
 rnative=pcm(refdir/'decode/decoded.wav',727*1920)
 ef=pcm1.astype(np.int32)-rnative.astype(np.int32);rr=float(np.sqrt(np.mean(ef.astype(np.float64)**2)))
 ac=np.fromfile(f/'decode/decoded-planar.f32',dtype='<f4');basef=np.fromfile(refdir/'decode/decoded-planar.f32',dtype='<f4')
 assert ac.shape==basef.shape==(727*1920*2,) and np.isfinite(ac).all()
 proof.update(float_pcm_bytes_compared=ac.nbytes,float_bit_exact_vs_native_strict=bool(np.array_equal(ac.view(np.uint32),basef.view(np.uint32))),pcm16_compared_samples=int(ef.size),pcm16_differing_samples=int(np.count_nonzero(ef)),pcm16_max_abs_lsb=int(np.max(np.abs(ef))),pcm16_snr_db=float(20*np.log10(np.sqrt(np.mean(rnative.astype(np.float64)**2))/rr)) if rr else None)
 data['same_native_f4_quality']=proof
 data['type']='actual 30s request to 29.08s native outcome; native free sampling + approximate VAE, not a GGML 30s equivalent'
a.results.parent.mkdir(parents=True,exist_ok=True)
a.results.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print(json.dumps(data['e2e'],sort_keys=True),flush=True)
if not a.experimental_lm_index and not (plan_eq and match==len(tokens0)==len(tokens1)==750 and latbit): raise SystemExit('completion succeeded; strict pre-decoder numeric gate FAILED (see numeric.json)')

if a.same_tile_planar_reference and latbit and not data['same_tile_float_pcm']['bitwise_identical']: raise SystemExit('same-tiling decoder parity gate failed')

if a.experimental_f4_refs and not (data['approximate_decoder_vs_strict']['float_bit_identical_to_same_F4_standalone'] and data['approximate_decoder_vs_strict']['pcm16_max_abs_lsb']<=1):raise SystemExit('approximation regression: standalone equality or strict-383 error bound not met')

if a.experimental_native_f4_reference and data['same_native_f4_quality']['pcm16_max_abs_lsb']>1:raise SystemExit('native 29.08s output exceeded the observed 1-LSB target; inspect measured numeric result before claiming the same error bound')
