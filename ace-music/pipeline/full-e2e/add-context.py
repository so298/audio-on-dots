#!/usr/bin/env python3
"""Post-process one successful run in place with numeric-only shape, clock and cost data.
python add-context.py metrics.json private-run-dir outer-monitor.json
"""
import json,re,sys,wave,math
import numpy as np
from pathlib import Path
p,private,monitor=map(Path,sys.argv[1:4]);d=json.loads(p.read_text());text=(private/'synth.log').read_text();m=json.loads(monitor.read_text());assert m['exit_code']==0
P,L,_=map(int,re.search(r'\[Render\] Conditions: prompt (\d+) tokens, lyric (\d+) tokens, (\d+) ms',text).groups())
T,E,_=map(int,re.search(r'\[DiT\] Generated: T=(\d+), (\d+) evaluations, (\d+) ms',text).groups())
prepared=re.search(r'\[DiT Ultra\] Prepared T=(\d+) P=(\d+) L=(\d+)',text)
# render_whole uses even padding; native logs the exact padded T it received.
tpad=int(prepared[1]) if prepared else T+(T%2)
if prepared: assert (int(prepared[2]),int(prepared[3]))==(P,L)
j=d['lm_detail_s']['Music'];steps=sum(d['stage']['Music']['sample_steps_per_call'])
tp=steps/j['eval_wall'];effective=steps/(d['stage']['Music']['wall_s']-j['prefill_wall'])
d['started_utc']=m['started_utc'];d['conditions_shape']={'audio_frames':T,'prompt_tokens':P,'lyric_tokens':L,'audio_padded_frames':tpad,'combined':P+L+tpad+2,'evaluations':E}
d['derived_from_shape_not_hardware_counters']={'lm_acoustic_serial_forward_calls':steps,'lm_acoustic_forward_only_tok_s':tp,'lm_acoustic_forward_only_logical_weight_GB_s':tp*1.342,'lm_acoustic_including_draw_excluding_prefill_tok_s':effective,'lm_acoustic_including_draw_excluding_prefill_logical_weight_GB_s':effective*1.342,'dit_backbone_matrix_nominal_GOP_s':2*1.373*(tpad+P+L+2)*E/d['stage']['DiT']['wall_s']}
# Older binaries did not collect /proc/stat at each substage. Never fill it by interpolation.
d['guest_steal_scope']='guest-wide tick differences; total, synthesis and VAE process available; per-substage only when present'
with wave.open(str(private/'decode/decoded.wav')) as w:
 n=w.getnframes();ch=w.getnchannels();hz=w.getframerate()
 assert (ch,hz,w.getsampwidth())==(2,48000,2) and n==d['quality_vs_original_ggml']['tokens_generated']*1920
 if d['condition']['lm']=='GGML Q5_K_M': assert n==1440000
 pcm=np.frombuffer(w.readframes(n),dtype='<i2').reshape(-1,ch).astype(np.float32)
rms=np.sqrt(np.mean((pcm.astype('float64')/32768.)**2,axis=0))
d['technical_pcm_checks']={'channels':ch,'frames':n,'rate_hz':hz,'stereo_rms_dbfs':[float(20*np.log10(a)) if a>0 else None for a in rms],'stereo_abs_peak_lsb':np.max(abs(pcm),axis=0).astype(int).tolist(),'at_or_above_32767_fraction':float(np.mean(abs(pcm)>=32767)),'scope':'format/non-silence/clipping indicators only, not a subjective music-quality evaluation'}
p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
