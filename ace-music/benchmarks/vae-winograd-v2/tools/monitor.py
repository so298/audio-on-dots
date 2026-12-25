#!/usr/bin/env python3
"""Run one CPU benchmark under the cooperative lock, record guest CPU counters.
usage: python monitor.py label output_prefix -- command [args...]
No raw inputs, outputs, command-line secrets, or model weights recorded in metrics.
"""
import datetime, fcntl, json, os, resource, subprocess, sys, time
from pathlib import Path
if len(sys.argv)<5 or sys.argv[3]!="--":
    raise SystemExit(__doc__)
label,prefix=sys.argv[1:3]
p=Path(prefix);p.parent.mkdir(parents=True,exist_ok=True)
def snap():
    rows={}
    with open("/proc/stat") as f:
        for l in f:
            if not l.startswith("cpu"):break
            name,*v=l.split();rows[name]=list(map(int,v[:8]))
    return rows
def deltas(a,b):
    out={}
    for k,va in a.items():
        if k not in b:continue
        d=[vb-x for vb,x in zip(b[k],va)];total=sum(d)
        out[k]={"ticks":d,"total_ticks":total,
                "steal_pct":100*d[7]/total if total>0 else None,
                "busy_excl_steal_pct":100*(total-d[3]-d[4]-d[7])/total if total>0 else None}
    return out
with open("/tmp/ace-bench.lock","a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    a=snap();r0=resource.getrusage(resource.RUSAGE_CHILDREN);t0=time.monotonic()
    started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(str(p)+".log","w") as log:
        result=subprocess.run(sys.argv[4:],stdout=log,stderr=subprocess.STDOUT)
    elapsed=time.monotonic()-t0;r1=resource.getrusage(resource.RUSAGE_CHILDREN);b=snap()
    user=r1.ru_utime-r0.ru_utime;system=r1.ru_stime-r0.ru_stime
    data={"label":label,"started_utc":started,"wall_s":elapsed,
          "child_user_cpu_s":user,"child_system_cpu_s":system,
          "accounted_cpu_equivalents":(user+system)/elapsed,
          "peak_child_rss_kib":r1.ru_maxrss,"minor_page_faults":r1.ru_minflt-r0.ru_minflt,"major_page_faults":r1.ru_majflt-r0.ru_majflt,"exit_code":result.returncode,
          "affinity":sorted(os.sched_getaffinity(0)),"guest_cpu":deltas(a,b),
          "thread_env":{k:os.environ[k] for k in ["OMP_NUM_THREADS","AM_CPU_THREADS","OMP_DYNAMIC","OMP_PROC_BIND","OMP_PLACES","OPENBLAS_NUM_THREADS"] if k in os.environ}}
    Path(str(p)+".json").write_text(json.dumps(data,indent=2)+"\n")
    print(label, f"wall={elapsed:.3f}s cpu_equiv={data['accounted_cpu_equivalents']:.2f} steal={data['guest_cpu']['cpu']['steal_pct']:.2f}%",flush=True)
    sys.exit(result.returncode)
