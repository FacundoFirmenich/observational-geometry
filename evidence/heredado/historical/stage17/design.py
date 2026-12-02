import itertools as it, math, json, csv
import numpy as np
import sympy as sp
from pathlib import Path
from collections import Counter
PAIRS=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
LOOK={z:(i,1) for i,z in enumerate(PAIRS)}|{z[::-1]:(i,-1) for i,z in enumerate(PAIRS)}
SYM=list(it.combinations_with_replacement(range(6),2));IDX={p:i for i,p in enumerate(SYM)}
D=list(it.combinations_with_replacement(range(4),3));DI={p:i for i,p in enumerate(D)}
def norm2(v):return sum(x*x for x in v[1:])-v[0]**2
def area2(p):return sum(x*x for x in p[3:])-sum(x*x for x in p[:3])
def constraints():
 rows=[]
 for a in D:
  r=np.zeros(420,dtype=np.int64)
  for i in range(3):r[21*DI[a]+IDX[i,i+3]]=1
  rows.append(r)
 for a in it.combinations_with_replacement(range(4),2):
  for b,c,d in it.combinations(range(4),3):
   for k in range(6):
    r=np.zeros(420,dtype=np.int64)
    for e,f,g in [(b,c,d),(c,d,b),(d,b,c)]:
     l,t=LOOK[f,g];r[21*DI[tuple(sorted((*a,e)))]+IDX[tuple(sorted((k,l)))]]+=t
    rows.append(r)
 return np.array(rows)
def rank_mod(A,p):
 a=np.array(A,dtype=np.int64).copy()%p;m,n=a.shape;r=0;cols=[];piv=[];ids=list(range(m));det=1
 for j in range(n):
  k=np.flatnonzero(a[r:,j]);
  if not len(k):continue
  k=int(k[0])+r
  if k!=r:a[[r,k]]=a[[k,r]];ids[r],ids[k]=ids[k],ids[r];det=-det
  v=int(a[r,j]);det=det*v%p;a[r]=a[r]*pow(v,-1,p)%p
  a[r+1:]=(a[r+1:]-a[r+1:,j,None]*a[r])%p
  cols.append(j);piv.append(ids[r]);r+=1
  if r==m:break
 return {'rank':r,'prime':p,'pivot_rows':piv,'pivot_columns':cols,'det_mod_p':int(det%p) if m==n and r==m else None}
def mult(t):return math.factorial(len(t))//math.prod(math.factorial(c) for c in Counter(t).values())
def raw(v,p=None):
 w=np.array([mult(a)*math.prod(v[i] for i in a) for a in D],dtype=np.int64)
 if p is None:return np.kron(w[None,:],np.eye(21,dtype=np.int64))
 M=np.zeros((6,21),dtype=np.int64)
 for i in range(6):
  for j in range(6):M[i,IDX[tuple(sorted((i,j)))]]+=p[j]
 return np.kron(w[None,:],M)
def main():
 Q=constraints(); S=sp.Matrix(Q);B0=S.nullspace();B=np.array(sp.Matrix.hstack(*[v*sp.ilcm(*[x.q for x in v]) for v in B0]),dtype=np.int64);assert B.shape==(420,224) and not np.any(Q@B)
 print('Q,B',Q.shape,B.shape,flush=True)
 weights=np.array([mult(a)*(1 if i==j else 2) for a in D for i,j in SYM]);G=(B.T*weights)@B;O=np.linalg.inv(np.linalg.cholesky(G).T);Z=B@O
 V=[v for v in it.product(range(-2,3),repeat=4) if norm2(v)>0 and math.gcd(*v)==1 and next((x for x in v if x),0)>0]
 frames=np.array([[1,0,0,0],[2,1,0,0],[2,0,1,0]])
 planes={}
 for frame,base in enumerate([[(0,0,0,1,0,0),(0,0,0,0,1,0),(0,0,0,0,0,1)],[(0,0,0,2,0,0),(0,0,-1,0,2,0),(0,1,0,0,0,2)],[(0,0,1,2,0,0),(0,0,0,0,2,0),(-1,0,0,0,0,2)]]):
  for coeff in it.product(range(-1,2),repeat=3):
   if next((x for x in coeff if x),0)<=0:continue
   p=np.array(coeff)@np.array(base);p=p//math.gcd(*map(int,p));p=p if next(x for x in p if x)>0 else -p;p=tuple(map(int,p))
   assert area2(p)>0 and sum(p[i]*p[i+3] for i in range(3))==0
   mat=np.zeros((4,4),int)
   for x,(a,b) in zip(p,PAIRS):mat[a,b]=x;mat[b,a]=-x
   assert not np.any(mat@np.diag([-1,1,1,1])@frames[frame]);planes[p]=frame
 P=list(planes)
 Dn=np.array([raw(v)@Z/norm2(v)**1.5 for v in V]);W=np.array([mult(a)*math.prod(v[i] for i in a)/norm2(v)**1.5 for v in V for a in D]).reshape(len(V),20)
 ZZ=np.zeros((20,6,6,224));Zr=Z.reshape(20,21,224)
 for k,(i,j) in enumerate(SYM):ZZ[:,i,j]=ZZ[:,j,i]=Zr[:,k]
 PN=np.array(P)/np.sqrt([area2(p) for p in P])[:,None]
 M=np.einsum('va,abci,pc->vpbi',W,ZZ,PN,optimize=True).reshape(-1,6,224)
 print('candidates',len(V),len(P),len(M),flush=True)
 rng=np.random.default_rng(20261124)
 def random_search(A,n,trials):
  best=(-1,0);out=None
  for t in range(trials):
   ids=rng.choice(len(A),n,replace=False);s=np.linalg.svd(A[ids].reshape(-1,224),compute_uv=False);r=int(sum(s>1e-8));key=(r,float(s[r-1]));
   if key>best:best=key;print('search',n,t,best,flush=True)
   if r==224:return ids,t+1
  return None,trials
 vd,vt=random_search(Dn,12,200)
 pd,pt=random_search(M,38,500)
 if vd is None or pd is None:
  print('failure',vd,pd,flush=True)
  raise SystemExit(1)
 print('FOUND',vt,pt,flush=True)
 sel=list(pd); logs=[]
 for n in range(38,65):
  L=M[sel].reshape(-1,224);_,s,Vh=np.linalg.svd(L,full_matrices=False); logs.append([len(sel),float(s[0]/s[-1]),float(1/s[-1]),float(s[-1])]);
  if n==64:break
  gain=np.sum((M@Vh[-4:].T)**2,axis=(1,2));gain[sel]=-1;sel.append(int(np.argmax(gain)))
 Vd=np.array([V[i] for i in vd]);Vp=np.array([V[i//len(P)] for i in sel]);Pp=np.array([P[i%len(P)] for i in sel]);
 MD=np.concatenate([raw(v)@B for v in Vd]);MP=np.concatenate([raw(v,p)@B for v,p in zip(Vp,Pp)])
 result={'dimensions':{'Q':list(Q.shape),'B':list(B.shape)},'candidate_counts':[len(V),len(P),len(M)],'search_trials':[vt,pt],'directions':Vd.tolist(),'pairs':[{'v':v.tolist(),'p':p.tolist(),'frame':planes[tuple(p)]} for v,p in zip(Vp,Pp)],'ranks':{},'condition_directions':float(np.linalg.cond(Dn[vd].reshape(-1,224))),'condition_pairs':logs}
 for prime in [1000003,1000033]:
  a=rank_mod(Q,prime);b=rank_mod(B,prime);c=rank_mod(MD,prime);d=rank_mod(MP[:38*6],prime);assert a['rank']==196 and b['rank']==c['rank']==d['rank']==224
  result['ranks'][str(prime)]={'Q':a,'B':b,'directions':c,'pairs38':d,'directions_prefix':[rank_mod(MD[:21*k],prime)['rank'] for k in range(1,13)],'pairs_prefix':[rank_mod(MP[:6*k],prime)['rank'] for k in [1,10,20,30,37,38,48,64]]}
 np.savez_compressed('matrices.npz',Q=Q,B=B,Vd=Vd,Vp=Vp,Pp=Pp,MD=MD,MP=MP)
 Path('certificate.json').write_text(json.dumps(result,indent=2)+'\n')
 with open('conditioning.csv','w') as f:
  w=csv.writer(f);w.writerow(['pairs','condition','inverse_norm','sigma_min']);w.writerows(logs)
 print('summary',result['condition_directions'],logs[0],logs[-1],result['ranks']['1000003']['directions_prefix'],flush=True)
if __name__=='__main__':main()
