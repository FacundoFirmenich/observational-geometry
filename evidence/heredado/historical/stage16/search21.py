# Deterministic design search, not observational data or Monte Carlo inference.
import itertools as it, numpy as np
from parent_transport import PAIRS,LOOK,SYM,IDX
from scipy.linalg import qr
from pathlib import Path
D=list(it.combinations_with_replacement(range(4),2)); DI={p:i for i,p in enumerate(D)}
z=np.load('probe.npz');B=z['B'];B6=np.zeros((10,6,6,126)); bb=B.reshape(10,21,126)
for k,(i,j) in enumerate(SYM):B6[:,i,j]=B6[:,j,i]=bb[:,k]
weight=np.array([1 if a==b else 2 for a,b in D]); gram=np.einsum('a,abci,abcj->ij',weight,B6,B6); O=np.linalg.inv(np.linalg.cholesky(gram).T);B6o=B6@O
V=[v for v in it.product(range(-1,2),repeat=4) if sum(x*x for x in v[1:])>v[0]**2 and next((x for x in v if x),0)>0]
W=np.array([[v[a]*v[b]*(1 if a==b else 2) for a,b in D] for v in V]); Wn=W/np.array([sum(x*x for x in v[1:])-v[0]**2 for v in V])[:,None]
planes={}
for frame,base in enumerate([[(0,0,0,1,0,0),(0,0,0,0,1,0),(0,0,0,0,0,1)],[(0,0,0,2,0,0),(0,0,-1,0,2,0),(0,1,0,0,0,2)],[(0,0,1,2,0,0),(0,0,0,0,2,0),(-1,0,0,0,0,2)]]):
 for coeff in it.product(range(-1,2),repeat=3):
  if next((x for x in coeff if x),0)<=0:continue
  p=np.array(coeff)@np.array(base);p=p//int(np.gcd.reduce(p));p=p if next(x for x in p if x)>0 else -p;planes[tuple(map(int,p))]=frame
P=list(planes);Pn=np.array(P)/np.sqrt([sum(x*x for x in p[3:])-sum(x*x for x in p[:3]) for p in P])[:,None]
M=np.einsum('va,abci,pc->vpbi',Wn,B6o,Pn).reshape(-1,6,126)
# fixed RNG only for exploring choices of admissible planes. No random physical tensors.
rng=np.random.default_rng(20261124); best=(-1,0); found=None
# seek full-rank 21 pairs; random groups or iterative removal from full 24 design.
for i in range(1000):
 sel=rng.choice(len(M),21,replace=False);s=np.linalg.svd(M[sel].reshape(-1,126),compute_uv=False);r=np.sum(s>1e-9);key=(r,s[r-1]);
 if key>best:best=key;print(i,key,flush=True)
 if r==126:found=sel;break
if found is None:
 # greedy block with randomized volume selection to avoid poor final rank.
 for trial in range(120):
  Z=np.eye(126);sel=[];remaining=np.ones(len(M),bool)
  for k in range(21):
   r=M@Z;s=np.linalg.svd(r,compute_uv=False);ranks=(s>1e-9).sum(axis=1);ranks[~remaining]=-1;mx=ranks.max();
   if mx<min(6,Z.shape[1]):break
   ids=np.where(ranks==mx)[0]; order=ids[np.argsort(s[ids,mx-1])[-min(30,len(ids)):]]; j=rng.choice(order);sel.append(j);remaining[j]=False
   _,sv,Vh=np.linalg.svd(r[j],full_matrices=True);Z=Z@Vh[mx:].T
  if len(sel)==21 and not Z.shape[1]:found=np.array(sel);print('greedy success',trial,flush=True);break
if found is not None:
 print('found',found,flush=True);np.savez('design21.npz',v=np.array([V[i//len(P)] for i in found]),p=np.array([P[i%len(P)] for i in found]));
else: print('no full 21 found',flush=True)
