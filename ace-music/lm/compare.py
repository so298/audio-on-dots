"""Compare teacher-forced logits at exactly matched IDs and vocabulary rows."""
import argparse,json,numpy as np
p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('candidate');p.add_argument('--rows',type=int,default=32801);p.add_argument('--temp',type=float,default=1.);a=p.parse_args()
x=np.fromfile(a.base,'<f4').reshape(-1,a.rows).astype(np.float64);y=np.fromfile(a.candidate,'<f4').reshape(-1,a.rows).astype(np.float64)
assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
def softmax(x): z=np.exp((x-x.max())/a.temp);return z/z.sum()
m=[]
for i,(u,v) in enumerate(zip(x,y)):
 top_u=np.argsort(u)[-100:];top_v=np.argsort(v)[-100:];p1,q1=softmax(u),softmax(v)
 # full unmasked window, not necessarily stage sampling distribution
 tv=.5*np.abs(p1-q1).sum()
 m.append(dict(step=i,pearson=float(np.corrcoef(u,v)[0,1]),rmse=float(np.sqrt(np.mean((u-v)**2))),max_abs=float(np.max(np.abs(u-v))),top1=int(u.argmax()==v.argmax()),top100_common=len(set(top_u)&set(top_v)),total_variation=float(tv)))
summary={}
for key in ['pearson','rmse','max_abs','top100_common','total_variation']:
 z=[r[key] for r in m];summary[key]={'mean':float(np.mean(z)),'min':float(min(z)),'max':float(max(z))}
summary['top1_matches']=sum(r['top1'] for r in m);summary['evaluations']=len(m);summary['vocab_rows']=a.rows;summary['softmax_temperature']=a.temp
print(json.dumps({'summary':summary,'per_step':m},indent=2))
