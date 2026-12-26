import numpy as np
import scipy.linalg as la
import scipy.special as sp
import scipy.sparse as sparse
import scipy.sparse.linalg as sla
import os,json,sys,time,multiprocessing as mp
pc=4904
id=int(sys.argv[1]);sm=len(sys.argv)>3
def sample(j):
 rng=np.random.default_rng([pc,id,j])
 return j,work(j,rng)
def finish(n):
 fn=sys.argv[2]
 def dump():
  with open(fn+'.part','w') as f:json.dump(dict(pc=pc,task=id,target=n,samples=rows),f,allow_nan=False,default=lambda x:x.tolist())
  os.replace(fn+'.part',fn)
 rows={};last=time.time()
 if sm:
  j,y=sample(0); rows[j]=y
 else:
  with mp.get_context('fork').Pool(min(n,{4355:8,5460:32,4490:48,1965:16,2612:16}.get(pc,128))) as pool:
   for j,y in pool.imap_unordered(sample,range(n),chunksize=1):
    rows[j]=y
    if len(rows)==1 or time.time()-last>600:dump();last=time.time()
 dump()
def work(j,rng):
 N=64 if sm else 2048
 gamma=10**(-7+4*(j%32)/31);rho=10**(1+(j//32)*2/31)
 # synthetic levels per allowed intermediate J in +/-64 local spacings
 d=(rng.random((N,128))-.5)*128/rho
 J=rng.choice([.5,1.5,2.5],d.shape)
 m=rng.normal(size=d.shape)*rng.normal(size=d.shape)/np.sqrt(2*J+1)
 f=m/(d+.5j*gamma)
 coh=abs(np.sum(f,axis=1))**2;inc=np.sum(abs(f)**2,axis=1)
 error=[.0,.0001,.001,.01][id]
 d1=d+error*rng.normal(size=d.shape)
 pert=abs(np.sum(m/(d1+.5j*gamma),axis=1))**2
 def q(x):return np.percentile(x,[5,25,50,75,95,99])
 return dict(rho=rho,gamma=gamma,error=error,coherent=q(coh),incoherent=q(inc),fractional_change=q(pert/coh-1),required_normalization=q(2899/coh))
finish(1024)
