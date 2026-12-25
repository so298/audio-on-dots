#!/usr/bin/env python3
"""Run the fixed DiT graph under cooperative VM monitoring; source-only outputs."""
import argparse,os,subprocess,hashlib,json,time,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--root",type=Path,default=Path(".."))
p.add_argument("--rounds",type=int,default=2);p.add_argument("--runs",type=int,default=3)
p.add_argument("--monitor",type=Path,default=Path("../vm-bench/monitor.py"))
p.add_argument("--resume",action="store_true")
a=p.parse_args();root=a.root.resolve();monitor=a.monitor.resolve()
here=Path(__file__).resolve().parent
model=root/"acemusic-cpp/models/ACE-Music-V1-Flash-dit-Q5_K_M.gguf"
latent=root/"acemusic-cpp/specialized-30s-15steps-128-16.wav.latent.f32"
ref=root/"dit-opt-ultra/reference";strict=root/"dit-native/native-final";ultra=root/"dit-opt-ultra/native-final";idx=root/"dit-opt-ultra/model.idx"
for path in [model,latent,ref,strict,ultra,idx,monitor]:
 if not path.is_file():raise SystemExit(f"missing {path.name}")
# Fixed, balanced order; round 2 reverses round 1, including backend boundaries.
order=[(4,"ref"),(6,"strict"),(8,"ultra"),(6,"ref"),(8,"strict"),(4,"ultra"),(8,"ref"),(4,"strict"),(6,"ultra")]
(here/"logs").mkdir(exist_ok=True);(here/"raw").mkdir(exist_ok=True);(here/"results").mkdir(exist_ok=True)
hashes_path=here/"results/hashes.json"; hashes=json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
def hash_file(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(65536),b""):h.update(b)
 return h.hexdigest()
cfg={"T":750,"P":166,"L":12,"S":930,"flow_time":0.55,"runs":a.runs,"model":model.name,"latent_sha256":hash_file(latent),"model_bytes":model.stat().st_size,
     "round_order":order,"rounds":a.rounds,"binaries":{b:hash_file(f) for b,f in [("ref",ref),("strict",strict),("ultra",ultra)]},
     "thread_controls":{"OMP_DYNAMIC":"FALSE","OMP_PROC_BIND":"FALSE","OPENBLAS_NUM_THREADS":"1","OMP_PLACES":"unset","GOMP_SPINCOUNT":"unset","AM_CPU_THREADS":"thread count","OMP_NUM_THREADS":"thread count"},
     "ultra_env":{"DIT_SCAN_VALUES":"0","DIT_TURN":"2","DIT_PAIR":"1","DIT_NORM_VECTOR":"1"}}
(here/"results/config.json").write_text(json.dumps(cfg,indent=2)+"\n")
for r in range(a.rounds):
 for nth,backend in (order if r%2==0 else order[::-1]):
  label=f"r{r+1}-{backend}-{nth}"
  pre=here/"logs"/label;raw=here/"raw"/label;bounds=here/"logs"/(label+"-boundaries.json")
  if a.resume and pre.with_suffix(".json").exists() and label in hashes:
   meta=json.loads(pre.with_suffix(".json").read_text())
   if meta["exit_code"]==0:print("resume skip",label,flush=True);continue
  env=os.environ.copy()
  for k in list(env):
   if k.startswith("DIT_") or k in ("OMP_PLACES","GOMP_SPINCOUNT","OMP_WAIT_POLICY","AM_BLAS_LIB"):env.pop(k,None)
  env.update(OMP_NUM_THREADS=str(nth),AM_CPU_THREADS=str(nth),OMP_DYNAMIC="FALSE",OMP_PROC_BIND="FALSE",OPENBLAS_NUM_THREADS="1",DIT_TIME="0.55")
  if backend=="ultra":env.update(DIT_SCAN_VALUES="0",DIT_TURN="2",DIT_PAIR="1",DIT_NORM_VECTOR="1")
  # Own text towers on all backends. Input and model identical.
  args=[str(ref),str(model),str(latent),"750","166","12",str(nth),str(a.runs),str(raw)] if backend=="ref" else [str(strict if backend=="strict" else ultra),str(model),str(idx),str(latent),"750","166","12",str(nth),str(a.runs),str(raw),"-"]
  cmd=[sys.executable,str(monitor),label,str(pre),"--",sys.executable,str(here/"boundary.py"),str(bounds),"--"]+args
  print("trial",label,flush=True);rc=subprocess.run(cmd,env=env).returncode
  if rc!=0:
   print("FAILED",label,rc,flush=True);continue
  try:
   values={k:{"sha256":hash_file(Path(str(raw)+"."+k)),"bytes":Path(str(raw)+"."+k).stat().st_size} for k in ["prompt","lyric","vel"]}
   hashes[label]=values;hashes_path.write_text(json.dumps(hashes,indent=2)+"\n")
   # The raw tensors are unnecessary after exact cryptographic comparison.
   # Keep one reference in RAM/disk only if individual comparisons are needed;
   # hash and sizes already establish byte equality for this deterministic fixture.
   for k in ["prompt","lyric","vel"]:Path(str(raw)+"."+k).unlink()
   refkey=next(iter(hashes));same=all(values[k]==hashes[refkey][k] for k in values)
   print("exact vs",refkey,same,label,flush=True)
  except OSError as e:print("hash error",label,str(e),flush=True)
