"""Aggregate measured ABBA run timings and only numerical output identities."""
import re, json, csv, hashlib, pathlib, statistics
root=pathlib.Path('.')
def q(xs,p):
 s=sorted(xs);i=(len(s)-1)*p;j=int(i);return s[j]+(s[min(j+1,len(s)-1)]-s[j])*(i-j)
runs={}
for tag in ('old-A','pool-A','pool-B','old-B'):
 log=(root/'ultra-results'/f'long-{tag}.txt').read_text()
 m=re.search(r'prefill=234 ([\d.]+)s decode_steps=749 ([\d.]+)s \(([\d.]+) tok/s\)',log)
 assert m,tag
 timings=[float(row['forward_seconds'])for row in csv.DictReader((root/f'long-{tag}.f32.csv').open())]
 assert len(timings)==749
 with (root/f'long-{tag}.f32').open('rb')as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 rss=int(re.search(r'peak_rss_kib=(\d+)',log)[1])
 runs[tag]=dict(prefill_seconds=float(m[1]),decode_seconds=float(m[2]),tok_s=float(m[3]),rss_kib=rss,step_mean_ms=statistics.mean(timings)*1000,step_p50_ms=q(timings,.5)*1000,step_p95_ms=q(timings,.95)*1000,step_p99_ms=q(timings,.99)*1000,logit_sha256=h)
o=statistics.mean(r['tok_s']for k,r in runs.items()if k.startswith('old'))
c=statistics.mean(r['tok_s']for k,r in runs.items()if k.startswith('pool'))
prior=17.204
result=dict(runs=runs,old_mean_tok_s=o,pool_mean_tok_s=c,speedup=c/o,percent_change=(c/o-1)*100,prior_mean_tok_s=prior,goal_tok_s=prior*1.5,goal_achieved=c>=prior*1.5,all_outputs_identical=len({v['logit_sha256']for v in runs.values()})==1)
print(json.dumps(result,indent=2))
