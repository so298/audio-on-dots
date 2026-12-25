#!/usr/bin/env python3
"""Sanitize path prefixes in raw logs; publish timing/CPU metadata, never IDs or logits."""
import pathlib,re,shutil,sys
runs=pathlib.Path(sys.argv[1]if len(sys.argv)>1 else 'runs');dest=pathlib.Path(sys.argv[2]if len(sys.argv)>2 else 'raw');dest.mkdir(parents=True,exist_ok=True)
for f in runs.glob('*.json'):
 label=f.stem
 if not re.fullmatch(r'(screen|long|policy)-r\d+-(native|ref)-\d+(?:-(default|passive))?',label):continue
 shutil.copyfile(f,dest/f.name)
 text=f.with_suffix('.log').read_text()
 # Only absolute VM mount prefixes are redacted. Numeric output unchanged.
 text=re.sub(r'/workspace/scratch/[a-zA-Z0-9]+/ace-music-test/', '<workspace>/',text)
 (dest/(label+'.log')).write_text(text)
 path=pathlib.Path(str(f.with_suffix('.f32'))+'.csv');shutil.copyfile(path,dest/(label+'.steps.csv'))
