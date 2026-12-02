import itertools as it, numpy as np, sympy as sp
from parent_transport import PAIRS,LOOK,SYM,IDX
from scipy.linalg import qr
D=list(it.combinations_with_replacement(range(4),2)); DI={p:i for i,p in enumerate(D)}
rows=[]; meta=[]
for a,b in D:
    r=[0]*210
    for i in range(3):r[21*DI[a,b]+IDX[i,i+3]]=1
    rows.append(r);meta.append(('alg',a,b))
for a in range(4):
 for b,c,d in it.combinations(range(4),3):
  for k,(i,j) in enumerate(PAIRS):
   r=[0]*210
   for e,f,g in [(b,c,d),(c,d,b),(d,b,c)]:
    l,t=LOOK[f,g];r[21*DI[tuple(sorted((a,e)))]+IDX[tuple(sorted((k,l)))]]+=t
   rows.append(r);meta.append(('diff',a,b,c,d,k))
Q=sp.Matrix(rows); B=sp.Matrix.hstack(*Q.nullspace()); assert B.shape==(210,126) and Q*B==sp.zeros(len(rows),126)
print('constraints',Q.shape,'nullity',B.shape,flush=True)
Bnp=np.array(B,float); B6=np.zeros((10,6,6,126)); bb=Bnp.reshape(10,21,126)
for k,(i,j) in enumerate(SYM):B6[:,i,j]=B6[:,j,i]=bb[:,k]
weight=np.array([1 if a==b else 2 for a,b in D]); gram=np.einsum('a,abci,abcj->ij',weight,B6,B6); O=np.linalg.inv(np.linalg.cholesky(gram).T)
B6o=B6@O
V=[]
for v in it.product(range(-1,2),repeat=4):
 if sum(x*x for x in v[1:])<=v[0]**2 or next((x for x in v if x),0)<0:continue
 V.append(v)
# raw normalized directional Hessian rows
W=np.array([[v[a]*v[b]*(1 if a==b else 2) for a,b in D] for v in V]); Wn=W/np.array([sum(x*x for x in v[1:])-v[0]**2 for v in V])[:,None]
Mfull=np.einsum('va,abci->vbci',Wn,B6o).reshape(len(V),36,126)
# full C directions use greedy rank
sel=[]; cur=np.zeros((0,126));
for i in range(10):
 best=None
 for j in range(len(V)):
  if j in sel:continue
  ss=np.linalg.svd(np.concatenate((cur,Mfull[j])),compute_uv=False);rr=(ss>1e-9).sum(); key=(rr,ss[rr-1])
  if best is None or key>best[0]:best=(key,j)
 j=best[1];sel.append(j);cur=np.concatenate((cur,Mfull[j]));print('dir',i+1,V[j],best[0],flush=True)
 if best[0][0]==126:break
# candidate planes from previous stage 3 frames. matrices given basis combinations integer.
from parent_transport import ETA
planes={}
for frame,base in enumerate([[(0,0,0,1,0,0),(0,0,0,0,1,0),(0,0,0,0,0,1)],[(0,0,0,2,0,0),(0,0,-1,0,2,0),(0,1,0,0,0,2)],[(0,0,1,2,0,0),(0,0,0,0,2,0),(-1,0,0,0,0,2)]]):
 for coeff in it.product(range(-1,2),repeat=3):
  if next((x for x in coeff if x),0)<=0:continue
  p=np.array(coeff)@np.array(base);g=int(np.gcd.reduce(p));p=p//g
  if next(x for x in p if x)<0:p=-p
  p=tuple(map(int,p)); area=sum(x*x for x in p[3:])-sum(x*x for x in p[:3]); assert area>0 and sum(p[i]*p[i+3] for i in range(3))==0
  planes[p]=frame
P=list(planes); Pn=np.array(P)/np.sqrt([sum(x*x for x in p[3:])-sum(x*x for x in p[:3]) for p in P])[:,None]
M=np.einsum('va,abci,pc->vpbi',Wn,B6o,Pn).reshape(-1,6,126)
print('candidate counts',len(V),len(P),len(M),flush=True)
# greedy block score via minimum eigenvalue residual in current nullspace. Use rank preference, maximize volume/min singular. 126 dims.
selp=[]; Z=np.eye(126); remaining=np.ones(len(M),bool)
for k in range(30):
 r=M@Z; s=np.linalg.svd(r,compute_uv=False); ranks=(s>1e-9).sum(axis=1); ranks[~remaining]=-1
 mx=ranks.max(); choices=np.where(ranks==mx)[0]; scores=s[choices,mx-1]; j=choices[np.argmax(scores)];selp.append(j);remaining[j]=False
 _,sv,Vh=np.linalg.svd(r[j],full_matrices=True);Z=Z@Vh[mx:].T
 print('pair',k+1,'rank',126-Z.shape[1], 'v,p',V[j//len(P)],P[j%len(P)],flush=True)
 if not Z.shape[1]:break
np.savez('probe.npz',Q=np.array(Q,int),B=np.array(B,int),dir_design=np.array([V[i] for i in sel]),pair_v=np.array([V[i//len(P)] for i in selp]),pair_p=np.array([P[i%len(P)] for i in selp]))
# check basis integral (important)
assert all(x.q==1 for x in B)
