"""Build an independent GGML CPU backend, reusing unmodified objects of the original cmake build.
The original tree and objects are read-only. Usage: python build-hook.py ../acemusic-cpp"""
from pathlib import Path
import json,shlex,subprocess,sys,os
here=Path(__file__).resolve().parent
src=Path(sys.argv[1] if len(sys.argv)>1 else '../acemusic-cpp').resolve()
build=src/'build'
objdir=here/'build'; objdir.mkdir(exist_ok=True)
entries=json.loads((build/'compile_commands.json').read_text()); e=next(x for x in entries if x['file'].endswith('/ggml-cpu/ops.cpp'))
old=Path(e['file']); orig=old.read_text()
if '#include "ace-simd-conv.hpp"' in orig:
 raise SystemExit('This upstream source is already patched. Use a normal CMake build or pass the original unpatched tree.')
target='    const int64_t space_per_patch   = knl_n * sizeof(float) + c_out * sizeof(float);'
idx=orig.index('static void ggml_compute_forward_conv_2d_impl')
orig=orig[:idx]+'#include "ace-simd-conv.hpp"\n'+orig[idx:]
idx=orig.index(target,idx)
orig=orig[:idx]+'''    if (ace_simd_conv(params,kernel,src,dst)) return;
'''+orig[idx:]
mod=objdir/'ops.cpp';mod.write_text(orig)
cmd=shlex.split(e['command']); obj=cmd[cmd.index('-o')+1]; cmd[cmd.index('-o')+1]=str(objdir/'ops.o');cmd[cmd.index(str(old))]=str(mod);cmd.extend(['-I'+str(here),'-Wno-uninitialized','-Wno-maybe-uninitialized'])
cwd=e['directory']
subprocess.run(cmd,cwd=cwd,check=True)
lc=Path(cwd)/'CMakeFiles/ggml-cpu.dir/link.txt'
cmd=[s for s in shlex.split(lc.read_text()) if not s.startswith('-Wl,--dependency-file=')];cmd[cmd.index(obj)]=str(objdir/'ops.o');cmd[cmd.index('-o')+1]=str(objdir/'libggml-cpu.so.1')
subprocess.run(cmd,cwd=cwd,check=True)
