"""Independent Riemann contraction and exact metric differentiation; no data simulation."""
import sys,json,csv,itertools as it
from pathlib import Path
import numpy as np
import sympy as S
OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=True,parents=True)
prior=json.loads((OUT/'summary.json').read_text())
D=prior['directions']; N=np.array(D)/np.sqrt(2); inds=[int(i)-1 for i in prior['best9']['indices'].split()];N9=N[inds]
pairs=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)];eta=np.diag([-1,1,1,1]);g6=np.diag([-1,-1,-1,1,1,1])
def wedge(u,v):return np.array([u[i]*v[j]-u[j]*v[i] for i,j in pairs])
def from_C(C):
 R=np.zeros((4,4,4,4))
 for i,(a,b) in enumerate(pairs):
  for j,(c,d) in enumerate(pairs):
   R[a,b,c,d]=R[b,a,d,c]=C[i,j];R[b,a,c,d]=R[a,b,d,c]=-C[i,j]
 return R
def to_C(R):return np.array([[R[a,b,c,d] for c,d in pairs] for a,b in pairs])
def kulkarni(A,B):return np.einsum('ac,bd->abcd',A,B)-np.einsum('ad,bc->abcd',A,B)-np.einsum('bc,ad->abcd',A,B)+np.einsum('bd,ac->abcd',A,B)
def decomp(C):
 R=from_C(C);Ric=np.einsum('ac,abcd->bd',eta,R);sc=np.sum(eta*Ric);S0=Ric-sc*eta/4
 W=C-to_C(kulkarni(eta,S0)/2)-sc*g6/12
 return S0,sc,W
# orthonormal independent Ricci/Weyl bases, directly construct full R tensor.
stf=[np.diag([1.,-1.,0])/np.sqrt(2),np.diag([1.,1.,-2.])/np.sqrt(6)]
for i,j in [(0,1),(0,2),(1,2)]:
 A=np.zeros((3,3));A[i,j]=A[j,i]=1/np.sqrt(2);stf.append(A)
rs=[]
A=np.diag([.75,.25,.25,.25]);rs.append(A)
for i in range(1,4):
 A=np.zeros((4,4));A[0,i]=A[i,0]=np.sqrt(3)/2;rs.append(A)
for Q in stf:
 A=np.zeros((4,4));A[1:,1:]=np.sqrt(15/2)*Q;rs.append(A)
zero=np.zeros((3,3));bs=[to_C(kulkarni(eta,R)/2) for R in rs]+[np.block([[Q,zero],[zero,-Q]]) for Q in stf]+[np.block([[zero,Q],[Q,zero]]) for Q in stf]
# For matrix observations we contract directly four indices rather than use stereographic basis.
def read(C,n):
 e=np.eye(3)[np.argmin(abs(n))];e=e-n*(e@n);e/=np.linalg.norm(e);f=np.cross(n,e);k=np.r_[1,n];scr=np.array([np.r_[0,e],np.r_[0,f]])
 J=np.einsum('ai,j,bk,l,ijkl->ab',scr,k,scr,k,from_C(C));return np.array([np.trace(J),np.sqrt(5)/2*(J[0,0]-J[1,1])/2,np.sqrt(5)/2*J[0,1]])
def opt(C,ns):return np.concatenate([read(C,n) for n in ns])/np.sqrt(len(ns))
A=np.column_stack([opt(C,N9) for C in bs]);A20=np.vstack([np.c_[A,np.zeros(len(A))],np.array([C[0,0] for C in bs]+[-1.])]);assert np.linalg.matrix_rank(A)==19 and np.linalg.matrix_rank(A20)==20
# All basis vectors verified, plus scalar and physical cases below.
assert np.linalg.norm(opt(g6,N9))<1e-14
assert np.linalg.norm(np.linalg.pinv(A20)@A20-np.eye(20))<1e-13
# Curvatures from known exact metrics; also independently differentiate Kottler, FLRW, Jacobs.
t,r,th,ph,M,L=S.symbols('t r theta phi M Lambda',positive=True);f=1-2*M/r-L*r**2/3
Kott=S.diag(S.diff(f,r,2)/2,S.diff(f,r)/(2*r),S.diff(f,r)/(2*r),(1-f)/r**2,-S.diff(f,r)/(2*r),-S.diff(f,r)/(2*r))
def verify_metric(G,frame,coords,C):
 inv=G.inv();Gamma=[[[S.simplify(sum(inv[a,l]*(S.diff(G[l,c],coords[b])+S.diff(G[l,b],coords[c])-S.diff(G[b,c],coords[l]))/2 for l in range(4))) for c in range(4)] for b in range(4)] for a in range(4)]
 for i,(a,b) in enumerate(pairs):
  for j,(c,d) in enumerate(pairs):
   R=G[a,a]*(S.diff(Gamma[a][d][b],coords[c])-S.diff(Gamma[a][c][b],coords[d])+sum(Gamma[a][c][m]*Gamma[m][d][b]-Gamma[a][d][m]*Gamma[m][c][b] for m in range(4)))
   assert S.simplify(R*frame[a]*frame[b]*frame[c]*frame[d]-C[i,j])==0,(i,j)
 return 36
count=verify_metric(S.diag(-f,1/f,r*r,r*r*S.sin(th)**2),[1/S.sqrt(f),S.sqrt(f),1/r,1/(r*S.sin(th))],[t,r,th,ph],Kott)
def BianchiI(ps):
 a=[t**p for p in ps];C=S.diag(*[p*(1-p)/t**2 for p in ps],ps[1]*ps[2]/t**2,ps[2]*ps[0]/t**2,ps[0]*ps[1]/t**2)
 verify_metric(S.diag(-1,*[x*x for x in a]),[1,*[1/x for x in a]],[t,r,th,ph],C)
 return np.array(C.subs(t,1),float)
EdS=BianchiI([S.Rational(2,3)]*3);Jacobs=BianchiI([S.Rational(1,2),S.Rational(1,3),S.Rational(1,6)]);count+=72
# M=1,r=8 in geometrized units; Lambda chosen 1/1000 to illustrate scalar freedom at same M,r.
def kot(m,l):return np.array(Kott.subs({M:m,r:8,L:l}),float)
Sch=kot(1,0);K=kot(1,S.Rational(1,1000));dS=kot(0,S.Rational(1,1000));flat=np.zeros((6,6))
assert np.max(abs(opt(Sch,N)-opt(K,N)))<1e-15
assert np.max(abs(opt(dS,N)-opt(flat,N)))<1e-15
# Rational rotation and boost of the physical tetrad; no new curvature source.
boost=np.eye(4);boost[0,0]=boost[1,1]=1.25;boost[0,1]=boost[1,0]=.75;rot=np.eye(4);rot[1:3,1:3]=[[.6,-.8],[.8,.6]];T=boost@rot
assert np.max(abs(T.T@eta@T-eta))<1e-15
P=np.column_stack([wedge(T[:,i],T[:,j]) for i,j in pairs])
cases=[('Minkowski',flat),('Schwarzschild',Sch),('Kottler',K),('de Sitter',dS),('Einstein-de Sitter',EdS),('Jacobs stiff fluid',Jacobs),('Jacobs rotated and boosted',P.T@Jacobs@P),('Kottler rotated and boosted',P.T@K@P)]
rows=[]
for name,C in cases:
 y=opt(C,N9);co=np.linalg.lstsq(A,y,rcond=None)[0];rec=sum((x*b for x,b in zip(co,bs)),np.zeros((6,6)));S0,sc,W=decomp(C);S1,_,W1=decomp(rec);cs=rec[0,0]-C[0,0];final=rec+cs*g6
 err=np.linalg.norm(final-C);assert err<1e-12
 rows.append(dict(name=name,scalar=sc,recovered_scalar=12*cs,optical_norm=np.linalg.norm(y),ricci_error=np.linalg.norm(S1-S0),weyl_error=np.linalg.norm(W1-W),full_error=err))
with (OUT/'physical_checks.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Verify exact cuboctahedron frame Gram without numerical SVD.
J=S.I;st=[S.diag(1,-1,0)/S.sqrt(2),S.diag(1,1,-2)/S.sqrt(6)]
for i,j in [(0,1),(0,2),(1,2)]:
 B=S.zeros(3);B[i,j]=B[j,i]=1/S.sqrt(2);st.append(B)
R=[];W=[]
for d in D:
 n=S.Matrix(d)/S.sqrt(2);a=S.eye(3)[:,d.index(0)];b=n.cross(a);m=(a+J*b)/S.sqrt(2)
 R.append([1,*[S.sqrt(3)*x for x in n],*[S.sqrt(S.Rational(15,2))*(n.T*Q*n)[0] for Q in st]])
 z=[S.expand(S.sqrt(5)*(m.T*Q*m)[0]) for Q in st];v=z+[-J*x for x in z];W.extend([[S.re(x) for x in v],[S.im(x) for x in v]])
R=S.Matrix(R);W=S.Matrix(W);GR=(R.T*R/12).applyfunc(S.simplify);GW=(W.T*W/12).applyfunc(S.simplify)
assert GR==S.diag(1,1,1,1,S.Rational(5,8),S.Rational(5,8),*[S.Rational(5,4)]*3)
assert GW==S.diag(S.Rational(15,16),S.Rational(15,16),*[S.Rational(25,24)]*3,S.Rational(15,16),S.Rational(15,16),*[S.Rational(25,24)]*3)
(OUT/'cubo_exact_gram.txt').write_text('Ricci:\n'+str(GR)+'\nWeyl:\n'+str(GW)+'\n')
# Check polynomial multipliers with direct projections using all exact metric cases and exact angular basis
result=dict(metric_components_exact=count,physical_cases=len(rows),max_full_error=max(r['full_error'] for r in rows),max_ricci_error=max(r['ricci_error'] for r in rows),max_weyl_error=max(r['weyl_error'] for r in rows),max_scalar_error=max(abs(r['scalar']-r['recovered_scalar']) for r in rows),Sch_Kottler_optical_delta=float(np.linalg.norm(opt(Sch,N)-opt(K,N))),Minkowski_deSitter_optical_delta=float(np.linalg.norm(opt(flat,N)-opt(dS,N))),Gram_cubo_exact=True,all_basis_inverse_error=float(np.linalg.norm(np.linalg.pinv(A20)@A20-np.eye(20))))
(OUT/'physical_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
