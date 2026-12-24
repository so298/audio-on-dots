"""Install the SIMD hooks into a user-specified disposable source checkout (not executed by benchmark).
Commit pin: acemusic.cpp 53bc029db12cd8568658e71c077afa3a62274df2 with bundled ggml.
Idempotent; aborts instead of guessing anchors for unsupported revisions.
"""
from pathlib import Path
import argparse,shutil
ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);a=ap.parse_args()
h=Path(__file__).resolve().parent
adt=a.source/'src/backend.h'; ops=a.source/'ggml/src/ggml-cpu/ops.cpp'; s=ops.read_text();backend=adt.read_text()
include='#include "ace-simd-conv.hpp"'
scope='static void ggml_compute_forward_conv_2d_impl('
anchor='    const int64_t space_per_patch   = knl_n * sizeof(float) + c_out * sizeof(float);'
if include not in s:
 if s.count(scope)!=1 or s[s.index(scope):].count(anchor)<1:raise SystemExit('unexpected convolution source; no changes written')
 s=s.replace(scope,include+'\n'+scope,1)
 j=s.index(anchor,s.index(scope))
 s=s[:j]+'    if (ace_simd_conv(params,kernel,src,dst)) return;\n'+s[j:]
if 'AM_CPU_THREADS' not in backend:
 marker='static int backend_cpu_n_threads(void) {'
 if backend.count(marker)!=1:raise SystemExit('unexpected backend source; no changes written')
 backend='#include <cstdlib>\n'+backend.replace(marker,marker+'''
    if (const char* setting = std::getenv("AM_CPU_THREADS")) {
        int n = std::atoi(setting);
        if (n > 0 && n <= 64) return n;
    }''',1)
for ph in ('ace-simd-conv.hpp','final-direct.hpp'):
 shutil.copy2(h/ph,ops.parent/ph)
ops.write_text(s);adt.write_text(backend)
print('Installed optional ACE_SIMD backend in',a.source)
