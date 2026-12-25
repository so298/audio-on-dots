#!/usr/bin/env python3
"""Fetch exact BF16 ranges needed by ACE-Music DSpark music-stage inference.
No model weights are embedded in source or delivered to version control.
Input embedding and output head use the existing target model table.
"""
import hashlib, json, os, pathlib, re, shutil, struct, subprocess, sys
ROOT='https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/24af681c6be59f85cca8213a898de2e0b854ea04/drafter/model.safetensors'
ROW0=248044;ROWS=32801
# Source directory contains only selected weights, metadata and verified hashes.
outdir=pathlib.Path(sys.argv[1]if len(sys.argv)>1 else 'draft-local')
outdir.mkdir(parents=True,exist_ok=True)
def fetch(start,end,path):
    expected=end-start+1
    hdr=outdir/'http-header.private'
    subprocess.run(['curl','-fLsS','--retry','2','--retry-all-errors','--connect-timeout','12','--max-time','180','--max-filesize',str(expected),'--range',f'{start}-{end}','-D',str(hdr),f'{ROOT}?download=true&r={start}','-o',str(path)],check=True)
    # Only exact HTTP206 Content-Range accepted; don't silently save entire checkpoint.
    h=hdr.read_text(errors='replace')
    m=re.findall(r'content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)',h,re.I)
    if not m or tuple(map(int,m[-1][:2]))!=(start,end)or path.stat().st_size!=expected:
        raise RuntimeError(f'wrong range {start}-{end}, bytes={path.stat().st_size}')
    return int(m[-1][2])
header=outdir/'header.bin'
full=fetch(0,65535,header);b=header.read_bytes();n=struct.unpack_from('<Q',b)[0]
assert n+8<=len(b)
d=json.loads(b[8:n+8]);base=n+8
header_sha=hashlib.sha256(b[:base]).hexdigest()
if header_sha!='a4971bbd820a505e2668a042d6dd2b7ab63ac2ab736a6e45b7ade852d869a900':raise SystemExit('unexpected pinned checkpoint header hash')
sel=[]
# Main contiguous region (all 5 layers + feature projection).
trunk=[k for k in d if k=='fc.weight'or k=='hidden_norm.weight'or k.startswith('layers.')]
trunk.sort(key=lambda k:d[k]['data_offsets'][0])
for k in trunk:
 z=d[k];a,b=z['data_offsets'];assert z['dtype']=='BF16'
 if sel:assert a==previous_end
 sel.append((k,a,b,z['shape']))
 previous_end=b
# Both Markov matrices are used only for a music-stage vocabulary window.
# No text-stage generation in this diagnostic.
for k in ['markov_head.markov_w1.weight','markov_head.markov_w2.weight']:
 z=d[k];a,b=z['data_offsets'];assert z['dtype']=='BF16'and z['shape']==[280845,256]
 sel.append((k,a+ROW0*512,a+(ROW0+ROWS)*512,[ROWS,256]))
k='norm.weight';z=d[k];a,b=z['data_offsets'];assert z['dtype']=='BF16';sel.append((k,a,b,z['shape']))
need=sum(b-a for k,a,b,s in sel)
free=shutil.disk_usage(outdir).free
print('selected bytes',need,'source bytes',full,'free bytes',free,flush=True)
if free < need+1024**3:raise SystemExit('reserved 1 GiB free disk margin; not downloading')
# Merge adjacent selected ranges into few spans; segment large span for bounded temp memory/disk.
spans=[]
for k,a,b,s in sel:
 if spans and spans[-1][1]==a:spans[-1]=(spans[-1][0],b)
 else:spans.append((a,b))
payload=outdir/'draft.bf16';index=outdir/'draft.idx';part=outdir/'range.part'
h=hashlib.sha256()
# Resume only at an independently verified whole HTTP206 segment boundary.
ends=[0]
for lo,hi in spans:
 for a in range(lo,hi,64*1024**2):ends.append(ends[-1]+min(hi,a+64*1024**2)-a)
resume=payload.stat().st_size if payload.exists() else 0
if resume not in ends:raise SystemExit('partial segment, remove or truncate to last completed verified boundary')
checkpoint=outdir/'resume.json'
if resume:
 if not checkpoint.exists():raise SystemExit('no verified resume metadata; use a new output directory')
 old=json.loads(checkpoint.read_text())
 if old['header_sha256']!=header_sha or old['completed_bytes']!=resume:raise SystemExit('resume source or size mismatch; use a new output directory')
 with payload.open('rb') as f:
  while c:=f.read(1024*1024):h.update(c)
 if h.hexdigest()!=old['partial_sha256']:raise SystemExit('resume data hash mismatch')
 print('resuming from',resume,flush=True)
index_pos=0
with payload.open('ab')as fd:
 for lo,hi in spans:
  for a in range(lo,hi,64*1024**2):
   end=min(hi,a+64*1024**2);index_pos+=end-a
   if index_pos<=resume:continue
   fetch(base+a,base+end-1,part)
   with part.open('rb')as f:
    while c:=f.read(1024*1024):fd.write(c);h.update(c)
   fd.flush();os.fsync(fd.fileno())
   ck_tmp=checkpoint.with_suffix('.tmp');ck_tmp.write_text(json.dumps({'header_sha256':header_sha,'completed_bytes':fd.tell(),'partial_sha256':h.hexdigest()})+'\n');ck_tmp.replace(checkpoint)
   print(f'bytes written {fd.tell()}/{need}',flush=True)
   part.unlink()
offset=0
with index.open('w')as f:
 for k,a,b,s in sel:
  # Bank expects GGML order (inner dimension first). Storage remains original contiguous row-major.
  f.write(f'{k} {offset} 30 '+' '.join(map(str,reversed(s)))+'\n')
  offset+=b-a
assert payload.stat().st_size==need==offset
if h.hexdigest()!='7c35c00e50c5b4fc807fc9adc4527e65fe3993cea3da1c2d4501aaa599f3fef9':raise SystemExit('selected payload SHA256 mismatch')
(outdir/'provenance.json').write_text(json.dumps({'source':ROOT,'source_bytes':full,'header_bytes':n,'selected_bytes':need,'source_header_sha256':hashlib.sha256(header.read_bytes()[:n+8]).hexdigest(),'selected_payload_sha256':h.hexdigest(),'row0':ROW0,'rows':ROWS,'tensors':[{'name':k,'source_byte_range':[base+a,base+b-1],'shape':s}for k,a,b,s in sel]},indent=2)+'\n')
print('complete selected draft bytes',need,'sha256',h.hexdigest())
