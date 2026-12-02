#!/usr/bin/env python3
"""Stage 16: exact rank certificates, second curvature jet, Schwarzschild transport.
Mathematical calculations on an exact metric; no simulated observational data.
"""
import argparse,itertools as it,json,csv,math,time
from pathlib import Path
import numpy as np, sympy as sp
import parent_transport as pt
D=list(it.combinations_with_replacement(range(4),2)); DI={p:i for i,p in enumerate(D)}
PAIRS,LOOK,SYM,IDX=pt.PAIRS,pt.LOOK,pt.SYM,pt.IDX
P_MOD=1000003

def rank_mod(A,p=P_MOD):
 a=np.array(A,dtype=np.int64).copy()%p; m,n=a.shape; r=0;det=1;cols=[]; ids=list(range(m));pivrows=[]
 for j in range(n):
  k=np.flatnonzero(a[r:,j]);
  if not len(k):continue
  k=int(k[0])+r
  if k!=r:a[[r,k]]=a[[k,r]];ids[r],ids[k]=ids[k],ids[r];det=-det
  v=int(a[r,j]);det=(det*v)%p;a[r]=(a[r]*pow(v,-1,p))%p
  a[r+1:]=(a[r+1:]-a[r+1:,j,None]*a[r])%p
  cols.append(j);pivrows.append(ids[r]);r+=1
  if r==m:break
 return dict(rank=r,determinant_mod_p=int(det%p) if m==n and r==m else None,pivot_columns=cols,pivot_rows=pivrows,prime=p)

def constraints():
 rows=[];meta=[]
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
 return sp.Matrix(rows),meta

def pack(S):return np.array([S[a,b,i,j] for a,b in D for i,j in SYM])
def unpack(c):
 T=np.zeros((4,4,6,6));q=np.array(c).reshape(10,21)
 for k,(a,b) in enumerate(D):
  for l,(i,j) in enumerate(SYM):T[a,b,i,j]=T[b,a,i,j]=T[a,b,j,i]=T[b,a,j,i]=q[k,l]
 return T

def matrix_raw(v,p=None):
 w=[v[a]*v[b]*(1 if a==b else 2) for a,b in D];O=np.zeros((21 if p is None else 6,210),dtype=np.int64)
 for a,t in enumerate(w):
  if p is None:O[:,21*a:21*a+21]=t*np.eye(21,dtype=np.int64)
  else:
   for i in range(6):
    for j in range(6):O[i,21*a+IDX[tuple(sorted((i,j)))]]+=t*p[j]
 return O

def norm2(v):return sum(x*x for x in v[1:])-v[0]**2
def area2(p):return sum(x*x for x in p[3:])-sum(x*x for x in p[:3])

def cert(out):
 Q,meta=constraints();B=sp.Matrix.hstack(*Q.nullspace());assert B.shape==(210,126);assert Q*B==sp.zeros(106,126);assert all(x.q==1 for x in B)
 Qn=np.array(Q,int);Bn=np.array(B,int);certQ=rank_mod(Qn);assert certQ['rank']==84 and sp.isprime(P_MOD)
 old=np.load('probe.npz');new=np.load('design21.npz');vs=old['dir_design'];vp=new['v'];ps=new['p'];assert len(vs)==7 and len(vp)==21
 Odir=np.concatenate([matrix_raw(v) for v in vs]);O=np.concatenate([matrix_raw(v,p) for v,p in zip(vp,ps)]);M=O@Bn;certM=rank_mod(M);assert certM['rank']==126
 certDir=rank_mod(Odir@Bn);assert certDir['rank']==126
 ranks=[]
 for k in range(1,8):ranks.append(dict(directions=k,rank=rank_mod(Odir[:21*k]@Bn)['rank']))
 # validate physical domains and actual frame membership in integer coordinates
 frames=[sp.Matrix(u) for u in [(1,0,0,0),(2,1,0,0),(2,0,1,0)]];g=sp.diag(-1,1,1,1);des=[]
 for v in vs:assert norm2(v)>0
 for k,(v,p) in enumerate(zip(vp,ps),1):
  P=sp.zeros(4)
  for x,(a,b) in zip(p,PAIRS):P[a,b]=int(x);P[b,a]=-int(x)
  fr=[i for i,u in enumerate(frames) if P*g*u==sp.zeros(4,1)]
  assert norm2(v)>0 and area2(p)>0 and sum(p[j]*p[j+3] for j in range(3))==0 and fr
  des.append(dict(pair=k,v=v.tolist(),p=p.tolist(),v_norm2=int(norm2(v)),p_area2=int(area2(p)),rest_frames=fr))
 # Frobenius norm in fixed tetrad; multiplicities for derivative & curvature pair symmetry.
 w=np.array([(1 if a==b else 2)*(1 if i==j else 2) for a,b in D for i,j in SYM]);Bf=Bn.astype(float);G=(Bf.T*w)@Bf;orth=np.linalg.inv(np.linalg.cholesky(G).T);Z=Bf@orth
 scales=np.array([norm2(v)*math.sqrt(area2(p)) for v,p in zip(vp,ps)]);On=O/np.repeat(scales,6)[:,None];L=On@Z;ss=np.linalg.svd(L,compute_uv=False)
 # supplement with old 24-pair search design; keep all original 21
 vp2=np.concatenate([vp,old['pair_v']]);ps2=np.concatenate([ps,old['pair_p']]);sel=[];seen=set()
 for i,(v,p) in enumerate(zip(vp2,ps2)):
  key=(tuple(v),tuple(p));
  if key not in seen:sel.append(i);seen.add(key)
 vp2=vp2[sel];ps2=ps2[sel];O2=np.concatenate([matrix_raw(v,p)/(norm2(v)*math.sqrt(area2(p))) for v,p in zip(vp2,ps2)]);L2=O2@Z;ss2=np.linalg.svd(L2,compute_uv=False)
 data=dict(constraints=Qn.tolist(),kernel_basis=Bn.tolist(),constraints_certificate=certQ,design_certificate=certM,seven_direction_certificate=certDir,directions=vs.tolist(),direction_ranks=ranks,design=des,determinant_mod_prime=certM['determinant_mod_p'],condition_21=float(ss[0]/ss[-1]),inverse_norm_21=float(1/ss[-1]),redundant_pairs=len(vp2),condition_redundant=float(ss2[0]/ss2[-1]),inverse_norm_redundant=float(1/ss2[-1]),redundant_design=[{'v':v.tolist(),'p':p.tolist()} for v,p in zip(vp2,ps2)])
 (out/'certificate.json').write_text(json.dumps(data,indent=2)+'\n');print('CERT',len(vp2),data['determinant_mod_prime'],data['condition_21'],data['condition_redundant'],ranks,flush=True)
 return Q,meta,Z,[(vp,ps,On,L),(vp2,ps2,O2,L2)]

def analytic_truth():
 # independent analytic differentiation of the static tetrad's spin connection
 x=pt.BASE;r=x[1];th=x[2];f=1-2/r;fp=2/r**2;g=1/(r*r*np.sqrt(f));k=np.sqrt(f)/r;t=np.cos(th)/(r*np.sin(th));T=pt.tetrad(x);C=pt.exact_C(x)
 A=np.zeros((4,4,4));Ar=A.copy();At=A.copy()
 A[0,0,1]=A[0,1,0]=g;Ar[0]=A[0]*(-2/r-fp/(2*f))
 A[2,2,1]=k;A[2,1,2]=-k;Ar[2]=A[2]*(fp/(2*f)-1/r)
 A[3,3,1]=k;A[3,1,3]=-k;Ar[3]=A[3]*(fp/(2*f)-1/r)
 A[3,3,2]=t;A[3,2,3]=-t;Ar[3,3,2]=-t/r;Ar[3,2,3]=t/r;At[3,3,2]=-1/(r*np.sin(th)**2);At[3,2,3]=-At[3,3,2]
 W=np.array([pt.wedge_action(a) for a in A]);Wr=np.array([pt.wedge_action(a) for a in Ar]);Wt=np.array([pt.wedge_action(a) for a in At]);q=np.array([0.,-3*k,0,0]);qr=q*(fp/(2*f)-1/r);Cr=-3*C/r
 deriv=np.array([q[b]*C-W[b].T@C-C@W[b] for b in range(4)]);assert np.max(abs(deriv-pt.truth_derivative(x)))<1e-17
 Dr=np.array([qr[b]*C+q[b]*Cr-Wr[b].T@C-W[b].T@Cr-Cr@W[b]-C@Wr[b] for b in range(4)]);Dt=np.array([-Wt[b].T@C-C@Wt[b] for b in range(4)])
 H=np.zeros((4,4,6,6))
 for a in range(4):
  for b in range(4):H[a,b]=T[1,a]*Dr[b]+T[2,a]*Dt[b]-np.einsum('c,cij->ij',A[a,:,b],deriv)-W[a].T@deriv[b]-deriv[b]@W[a]
 return C,H

def commutators(C):
 K=np.zeros((4,4,6,6))
 for a,b in it.combinations(range(4),2):
  P=np.zeros(6);j,s=LOOK[a,b];P[j]=s;G=pt.endomorphism(C,P);W=pt.wedge_action(G);K[a,b]=-W.T@C-C@W;K[b,a]=-K[a,b]
 return K

def affine(Q,meta,K):
 rhs=[]
 for item in meta:
  if item[0]=='alg':rhs.append(0.)
  else:
   _,a,b,c,d,k=item;v=0.
   for e,f,g in [(b,c,d),(c,d,b),(d,b,c)]:l,s=LOOK[f,g];v+=s*K[a,e,k,l]/2
   rhs.append(-v)
 Qn=np.array(Q,float);rhs=np.array(rhs);c0=np.linalg.lstsq(Qn,rhs,rcond=1e-12)[0];assert np.max(abs(Qn@c0-rhs))<1e-14
 return c0,rhs

def experiment(out,Q,meta,Z,designs,rtol):
 C,H=analytic_truth();K=commutators(C);assert np.max(abs(H-H.swapaxes(0,1)-K))<1e-16, (np.max(abs(H-H.swapaxes(0,1)-K)),np.max(abs(H-H.swapaxes(0,1)+K)))
 S=(H+H.swapaxes(0,1))/2;c0,rhs=affine(Q,meta,K);assert np.max(abs(np.array(Q,float)@pack(S)-rhs))<1e-16
 # explicit demonstration that imposing homogeneous constraints is false at nonzero curvature
 homogeneous_res=float(np.linalg.norm(np.array(Q,float)@pack(S)));print('AFFINE',np.linalg.norm(K),homogeneous_res,flush=True)
 (out/'analytic_truth.json').write_text(json.dumps(dict(C=C.tolist(),second_derivative=H.tolist(),commutator=K.tolist(),affine_rhs=rhs.tolist(),norm_H=float(np.linalg.norm(H)),norm_commutator=float(np.linalg.norm(K)),homogeneous_residual=homogeneous_res),indent=2)+'\n')
 # The curvature at the base is assumed calibrated by stage 14. No Hessian truth in inversion.
 rows=[];pre={};cache={};
 for h in [.4,.2,.1,.05,.025,.0125]:
  for vraw,praw,On,L in designs:
   n=len(vraw);ys=[];ya=[];yn=[];maxlor=0.
   for v,p in zip(vraw,praw):
    key=(h,tuple(v),tuple(p));
    if key not in cache:
     vn=v/math.sqrt(norm2(v));pn=p/math.sqrt(area2(p));u,w=pt.simple_plane(pn);xp,Tp=pt.geodesic(vn,h,rtol);xm,Tm=pt.geodesic(vn,-h,rtol);T=pt.tetrad(pt.BASE)
     rp,ep=pt.reading(xp,Tp,h,u,w,rtol);rm,em=pt.reading(xm,Tm,h,u,w,rtol);r0,e0=pt.reading(pt.BASE,T,h,u,w,rtol)
     y=(rp+rm-2*r0)/(h*h);a=(pt.pullback_C(xp,Tp)+pt.pullback_C(xm,Tm)-2*C)@pn/(h*h);bad=(pt.exact_C(xp)+pt.exact_C(xm)-2*C)@pn/(h*h);cache[key]=(y,a,bad,max(ep,em,e0))
    y,a,bad,l=cache[key];ys.extend(y);ya.extend(a);yn.extend(bad);maxlor=max(l,maxlor)
   for mode,vec in [('finite_holonomies',ys),('exact_R_with_transport',ya),('incorrect_static_frames',yn)]:
    coeff=c0+Z@np.linalg.lstsq(L,np.array(vec)-On@c0,rcond=1e-12)[0];rec=unpack(coeff)+K/2
    err=np.linalg.norm(rec-H)/np.linalg.norm(H);rows.append(dict(h=h,pairs=n,mode=mode,relative_error=err,ratio=pre.get((n,mode),err)/err,max_lorentz_residual=maxlor));pre[n,mode]=err
   print('H',h,n,rows[-3]['relative_error'],flush=True)
 pt.write_csv(out/'convergence.csv',rows)
 # verify exact directional readings invert S (separate from finite transport)
 for v,p,On,L in designs:
  got=c0+Z@np.linalg.lstsq(L,On@(pack(S)-c0),rcond=1e-12)[0];assert np.linalg.norm(got-pack(S))/np.linalg.norm(pack(S))<1e-9

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='run1');ap.add_argument('--rtol',type=float,default=2e-13);ap.add_argument('--algebra-only',action='store_true');a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=True);Q,meta,Z,des=cert(out);
 if not a.algebra_only:experiment(out,Q,meta,Z,des,a.rtol)
if __name__=='__main__':main()
