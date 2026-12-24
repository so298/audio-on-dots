"""Assemble a clean source-only directory. No audio, weights, working Git checkout or binaries."""
from pathlib import Path
import argparse,shutil
p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();root=Path(__file__).resolve().parent
out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
for f in ('README.md','ace-simd-conv.hpp','final-direct.hpp','microbench.cpp','install-overlay.py','integration-hooks.patch','build-hook.py','run.py','filter-log.py','pcm-compare.py','.gitignore','package-source.py'):
 shutil.copy2(root/f,out/f)
for f in ['results/'+p.name for p in (root/'results').iterdir() if p.suffix in ('.txt','.json')]:
 (out/'results').mkdir(exist_ok=True);shutil.copy2(root/f,out/f)
