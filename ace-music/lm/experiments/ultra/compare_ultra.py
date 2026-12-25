"""Numerical comparisons only. Accept matched full replay or a prefix of longer ref."""
import argparse, hashlib, json, numpy as np
p=argparse.ArgumentParser()
p.add_argument('reference');p.add_argument('candidate');p.add_argument('--rows',type=int,default=32801);p.add_argument('--native-reference')
a=p.parse_args()
def x(path):
 v=np.memmap(path,dtype='<f4',mode='r'); assert len(v)%a.rows==0;return v.reshape(-1,a.rows)
z=x(a.candidate);r=x(a.reference);assert len(r)>=len(z);r=r[:len(z)]
if a.native_reference:
 n=x(a.native_reference);assert len(n)>=len(z);n=n[:len(z)]
 ident=np.array_equal(n,z)
else:ident=None
met=[]
for u,v in zip(r,z):
 u=u.astype('float64');v=v.astype('float64');assert np.isfinite(u).all() and np.isfinite(v).all()
 topu=np.argpartition(u,-100)[-100:];topv=np.argpartition(v,-100)[-100:]
 p1=np.exp(u-u.max());p1/=p1.sum();p2=np.exp(v-v.max());p2/=p2.sum()
 met.append((np.corrcoef(u,v)[0,1],np.sqrt(np.mean((u-v)**2)),np.max(np.abs(u-v)),float(np.argmax(u)==np.argmax(v)),len(set(topu)&set(topv)),.5*np.abs(p1-p2).sum()))
m=np.array(met);cols=['pearson','rmse','max_abs','top1','top100_common','softmax_tv']
o={k:{'mean':float(m[:,i].mean()),'min':float(m[:,i].min()),'max':float(m[:,i].max())}for i,k in enumerate(cols)}
o.update(evaluations=len(z),rows=a.rows,top1_matches=int(m[:,3].sum()),bit_identical_vs_native=ident)
print(json.dumps(o,indent=2))
