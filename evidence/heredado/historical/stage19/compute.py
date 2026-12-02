"""Angular tomography certificates. Mathematical configurations, no empirical or surrogate data."""
import itertools as it, json, csv, sys
from pathlib import Path
import numpy as np
import sympy as S
from sympy.polys.matrices import DomainMatrix
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
pairs=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
eta=np.diag([-1,1,1,1])
def wedge(u,v):return [u[i]*v[j]-u[j]*v[i] for i,j in pairs]
basis=[]
for i in range(6):
 for j in range(i,6):
  if (i,j)==(2,5):continue
  C=S.zeros(6);C[i,j]=C[j,i]=1
  if (i,j) in [(0,3),(1,4)]:C[2,5]=C[5,2]=-1
  basis.append(C)
flatC=S.diag(-1,-1,-1,1,1,1)
D=sorted(set(it.permutations([1,1,0]))|set(it.permutations([1,-1,0]))|set(it.permutations([-1,-1,0])))
N=np.array(D)/np.sqrt(2)
stf=[np.diag([1.,-1.,0])/np.sqrt(2),np.diag([1.,1.,-2.])/np.sqrt(6)]
for i,j in [(0,1),(0,2),(1,2)]:
 A=np.zeros((3,3));A[i,j]=A[j,i]=1/np.sqrt(2);stf.append(A)
stf=np.array(stf)
def screen(n):
 e=np.eye(3)[np.argmin(abs(n))];e=e-n*(e@n);e/=np.linalg.norm(e)
 return e,np.cross(n,e)
def features(n):
 a,b=screen(n);m=(a+1j*b)/np.sqrt(2)
 r=np.r_[1,np.sqrt(3)*n,np.sqrt(15/2)*np.einsum('i,aij,j->a',n,stf,n)]
 z=2*np.einsum('i,aij,j->a',m,stf,m);w=np.r_[z,-1j*z]*np.sqrt(5)/2
 return r,np.stack([w.real,w.imag])
def op(ns,weights=None):
 if weights is None:weights=np.ones(len(ns))/len(ns)
 f=[features(n) for n in ns]
 return np.array([np.sqrt(w)*v[0] for w,v in zip(weights,f)]),np.concatenate([np.sqrt(w)*v[1] for w,v in zip(weights,f)])
def spectra(ns,weights=None):
 R,W=op(ns,weights);er=np.linalg.eigvalsh(R.T@R);ew=np.linalg.eigvalsh(W.T@W)
 def cond(e):return float(np.sqrt(e[-1]/e[0])) if e[0]>1e-12 else None
 return dict(N=len(ns),ranks=[int(np.linalg.matrix_rank(R)),int(np.linalg.matrix_rank(W))],ricci_eigen=er.tolist(),weyl_eigen=ew.tolist(),ricci_cond=cond(er),weyl_cond=cond(ew),joint_cond=cond(np.r_[min(er[0],ew[0]),max(er[-1],ew[-1])]))
def rr(d):
 x,y,z=d;return [1,x,y,z,x*x-z*z,y*y-z*z,x*y,x*z,y*z]
exactR=S.Matrix([rr(d) for d in D]);records=[]
for inds in it.combinations(range(12),9):
 det=int(exactR[list(inds),:].det(method='domain-ge'));r=spectra(N[list(inds)])
 assert bool(det)==(r['ranks'][0]==9)
 records.append(dict(indices=' '.join(str(i+1) for i in inds),det=det,**{k:r[k] for k in ['ricci_cond','weyl_cond','joint_cond']}))
def table(name,rows):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
valid=[r for r in records if r['det']];best=min(valid,key=lambda r:(r['joint_cond'],r['indices']));inds=[int(x)-1 for x in best['indices'].split()]
table('nine_subsets.csv',records)
def rows_exact(d):
 a=S.eye(3)[:,d.index(0)];b=S.Matrix(d).cross(a);k=S.Matrix([S.sqrt(2),*d]);a=S.Matrix([0,*a]);b=S.Matrix([0,*b]);p=S.Matrix(wedge(k,a));q=S.Matrix(wedge(k,b))
 return [[S.expand((u.T*C*v)[0]) for C in basis] for u,v in [(p,p),(q,q),(p,q)]]
A=S.Matrix([row for i in inds for row in rows_exact(D[i])]);K=S.QQ.algebraic_field(S.sqrt(2))
def rank_exact(M):return DomainMatrix.from_Matrix(M).convert_to(K).rank()
rank9=rank_exact(A);rank12=rank_exact(S.Matrix([row for d in D for row in rows_exact(d)]));rank20=rank_exact(A.col_join(S.Matrix([[C[0,0] for C in basis]])))
assert (rank9,rank12,rank20)==(19,19,20)
kcoeff=S.Matrix([flatC[i,j] for i in range(6) for j in range(i,6) if (i,j)!=(2,5)])
assert A*kcoeff==S.zeros(27,1)
(OUT/'direct_matrix_9.txt').write_text(str(A)+'\n');(OUT/'scalar_kernel.txt').write_text(str(kcoeff.T)+'\n')
weyl5=[]
for ii in it.combinations(range(12),5):
 r=spectra(N[list(ii)]);assert r['ranks'][1]==10
 weyl5.append({'indices':' '.join(str(i+1) for i in ii),'weyl_cond':r['weyl_cond']})
wbest=min(weyl5,key=lambda r:(r['weyl_cond'],r['indices']));table('five_weyl_subsets.csv',weyl5)
pairs_count={str(x):0 for x in [-2,-1,0,1]}
for a,b in it.combinations(D,2):pairs_count[str(sum(i*j for i,j in zip(a,b)))]+=1
phi=(1+np.sqrt(5))/2;ico=np.array([(0,a,b*phi) for a,b in it.product([-1,1],repeat=2)]+[(b*phi,0,a) for a,b in it.product([-1,1],repeat=2)]+[(a,b*phi,0) for a,b in it.product([-1,1],repeat=2)])/np.sqrt(1+phi*phi)
axes=np.r_[np.eye(3),-np.eye(3)];weighted=np.r_[axes,N];weights=np.r_[np.full(6,1/30),np.full(12,1/15)]
designs={'nine_UMI':spectra(N[inds]),'twelve_UMI':spectra(N),'twelve_icosahedron':spectra(ico),'eighteen_weighted':spectra(weighted,weights),'six_axes':spectra(axes)}
for key in ['twelve_icosahedron','eighteen_weighted']:
 for part in ['ricci_eigen','weyl_eigen']:assert np.max(np.abs(np.array(designs[key][part])-1))<1e-12
# Exact moments through order 4.
def moment(ds,exps,norm2):
 if any(e%2 for e in exps):return S.Integer(0)
 return sum(S.prod(S.sympify(d[i])**e for i,e in enumerate(exps)) for d in ds)/len(ds)/norm2**S.Rational(sum(exps),2)
def sph(exps):
 if any(e%2 for e in exps):return S.Integer(0)
 return S.prod(S.factorial2(e-1) for e in exps)/S.factorial2(sum(exps)+1)
ph=(1+S.sqrt(5))/2;ic=[(0,a,b*ph) for a,b in it.product([-1,1],repeat=2)]+[(b*ph,0,a) for a,b in it.product([-1,1],repeat=2)]+[(a,b*ph,0) for a,b in it.product([-1,1],repeat=2)]
count=0
for exps in it.product(range(5),repeat=3):
 if sum(exps)>4:continue
 assert moment(axes.astype(int),exps,S.Integer(1))/5+4*moment(D,exps,S.Integer(2))/5==sph(exps)
 assert S.simplify(moment(ic,exps,1+ph**2)-sph(exps))==0
 count+=1
z=S.symbols('z');a,b,c,d,e=S.symbols('a b c d e');Q=S.Matrix([[a,c,d],[c,b,e],[d,e,-a-b]]);v=S.Matrix([1-z*z,S.I*(1+z*z),-2*z]);poly=S.Poly(S.expand((v.T*Q*v)[0]),z)
coeff=[a-b+2*S.I*c,-4*(d+S.I*e),-6*(a+b),4*(d-S.I*e),a-b-2*S.I*c]
assert all(S.simplify(poly.nth(i)-coeff[i])==0 for i in range(5))
summary=dict(directions=D,best9=best,valid9=len(valid),rank9=rank9,rank12=rank12,rank_plus_timelike=rank20,best5=wbest,pair_dot_times2_counts=pairs_count,designs=designs,moments_checked_each_design=count,quartic_coefficients_verified=5)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
