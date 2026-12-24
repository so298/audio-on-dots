"""Summarize operation and block times from benchmark.sh's PROFILE_OPS=1 log."""
import argparse, collections,re
p=argparse.ArgumentParser();p.add_argument('timing_log');args=p.parse_args()
conv,wall=collections.defaultdict(float),collections.defaultdict(float)
for line in open(args.timing_log):
    m=re.match(r'(\S+) \d+ x \d+ -> \d+\s+([\d.]+)s\s+\[',line)
    if m:
        key=m[1].rsplit('.',1)[0] if '.' in m[1] else m[1]
        conv[key]+=float(m[2])
    m=re.match(r'block\s+(\S+)\s+-> [0-9x]+\s+([\d.]+)s',line)
    if m:wall[m[1]]+=float(m[2])
    if line.startswith('pass='):
        print(line.rstrip());print('name,conv_seconds,block_seconds_including_other')
        for k,v in conv.items():print(k,'%.6f'%v,('%.3f'%wall[k] if k in wall else ''),sep=',')
        conv.clear();wall.clear()
