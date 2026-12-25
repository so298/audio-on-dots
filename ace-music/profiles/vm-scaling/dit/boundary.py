#!/usr/bin/env python3
"""Observe velocity completion boundaries without acquiring the outer benchmark lock."""
import sys,subprocess,time,re,json,os
from pathlib import Path
if len(sys.argv)<4 or sys.argv[2]!='--':raise SystemExit("boundary.py OUTPUT_JSON -- COMMAND...")
out=Path(sys.argv[1])
HZ=os.sysconf("SC_CLK_TCK")
def cpus():
 r={}
 for line in open("/proc/stat"):
  if not line.startswith("cpu"):break
  name,*v=line.split();r[name]=list(map(int,v[:8]))
 return r
def sample(pid):
 try:
  fields=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
  ticks=[int(fields[11]),int(fields[12])]
 except (OSError,IndexError,ValueError):ticks=None
 return {"monotonic":time.monotonic(),"cpus":cpus(),"child_ticks":ticks}
def delta(a,b):
 rows={};elapsed=b["monotonic"]-a["monotonic"]
 for k,va in a["cpus"].items():
  if k not in b["cpus"]:continue
  v=[y-x for x,y in zip(va,b["cpus"][k])];n=sum(v)
  rows[k]={"ticks":v,"steal_pct":100*v[7]/n if n else None,
           "busy_excl_steal_pct":100*(n-v[3]-v[4]-v[7])/n if n else None}
 ticks=None if a["child_ticks"] is None or b["child_ticks"] is None else [y-x for x,y in zip(a["child_ticks"],b["child_ticks"])]
 return {"boundary_elapsed_s":elapsed,"child_user_cpu_s":None if ticks is None else ticks[0]/HZ,
         "child_system_cpu_s":None if ticks is None else ticks[1]/HZ,
         "child_cpu_equivalents":None if ticks is None else sum(ticks)/HZ/elapsed,
         "guest_cpu":rows}
p=subprocess.Popen(sys.argv[3:],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
# A cold measurement begins after graph/window allocation. Warm intervals measured
# between consecutive reported-completion boundaries. Not claimed cycle-accurate.
start=sample(p.pid);prev=start
records=[];first_marker=None
rx=re.compile(r"(reference|native) velocity (\d+) wall ([\d.]+)s(?: mat ([\d.]+)s calls (\d+))?")
for line in p.stdout:
 print(line,end="",flush=True)
 if line.startswith("[DiT] Graph:") or line.startswith("window prep "):
  first_marker=sample(p.pid)
 m=rx.search(line)
 if m:
  i=int(m[2]);end=sample(p.pid)
  begin=(first_marker or start) if i==0 else prev
  r=delta(begin,end)
  r.update(index=i,reported_velocity_s=float(m[3]),reported_mat_s=float(m[4]) if m[4] else None,
           cold=(i==0),begin_marker="graph/window" if i==0 and first_marker else "previous velocity" if i else "process start")
  records.append(r);prev=end
code=p.wait()
out.write_text(json.dumps({"clock_ticks_per_sec":HZ,"exit_code":code,"records":records},indent=2)+"\n")
sys.exit(code)
