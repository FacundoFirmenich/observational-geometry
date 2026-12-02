"""Exact vacuum sandwich waves: third-jet stencil and distributed-observation counterexample.
Profiles are explicitly defined solutions, not generated observational data.
"""
import argparse, math, json,csv
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.special import roots_legendre
from scipy.integrate import solve_ivp,quad
from scipy.linalg import expm, logm
from design import PAIRS,D,SYM,norm2,area2,raw,mult
from parent_transport import simple_plane
ETA=np.diag([-1.,1.,1.,1.]);du=np.array([1,0,0,-1])/np.sqrt(2);dx=np.array([0,1,0,0]);dy=np.array([0,0,1,0])
a=np.array([du[i]*dx[j]-du[j]*dx[i] for i,j in PAIRS]);b=np.array([du[i]*dy[j]-du[j]*dy[i] for i,j in PAIRS]);Cunit=-np.outer(a,a)+np.outer(b,b)
def bump(t):
 t=np.asarray(t);v=np.zeros_like(t,dtype=float);mask=(t>0)&(t<1);w=t[mask];v[mask]=np.exp(1-1/(4*w*(1-w)));return v
# odd profile about center, with integral identically zero, |F| <=1 in L=1 units.
def F(t):return (2*np.asarray(t)-1)*bump(t)
def exact_profile_deriv(t,k):
 u=sp.symbols('u');f=(2*u-1)*sp.exp(1-1/(4*u*(1-u)));return float(sp.diff(f,u,k).subs(u,sp.Rational(str(t))).evalf(50))
def norm(s):return np.sqrt(np.dot(s*s,weights))
weights=np.array([mult(q)*(1 if i==j else 2) for q in D for i,j in SYM])
def jets(out,nodes):
 z=np.load('matrices.npz');B=z['B'];Q=z['Q'];V=z['Vp'];P=z['Pp'];G=(B.T*weights)@B;Z=B@np.linalg.inv(np.linalg.cholesky(G).T)
 u0=.37;truth=np.array([exact_profile_deriv(u0,3)*math.prod(du[i] for i in q)*Cunit[i,j] for q in D for i,j in SYM]);assert np.linalg.norm(Q@truth)<1e-12
 normV=np.array([norm2(v)**.5 for v in V]);normP=np.array([area2(p)**.5 for p in P]);vn=V/normV[:,None];pn=P/normP[:,None];sides=[simple_plane(p) for p in pn];x,w=roots_legendre(nodes);x=x/2;w=w/2
 # The plane wave curvature basis du wedge dx, du wedge dy is parallel. The log holonomy for a centered coordinate parallelogram is precisely its flux (Abelian null rotations).
 def reading(u,h,i):
  a,b=sides[i];vals=F(u+h*((a@du)*x[:,None]+(b@du)*x[None,:]));return (w@vals@w)*(Cunit@pn[i])
 On=np.concatenate([raw(v,p)/(nv**3*np_) for v,p,nv,np_ in zip(V,P,normV,normP)]);L=On@Z
 rows=[];prev={};invs={n:np.linalg.pinv(L[:6*n],rcond=1e-13) for n in [38,48,64]}
 for h in [.04,.02,.01,.005,.0025,.00125,.000625,.0003125]:
  holo=[];direct=[]
  for i,v in enumerate(vn):
   k=du@v;us=[u0+j*h*k for j in [2,1,-1,-2]];ys=[reading(t,h,i) for t in us];ys0=[F(t)*(Cunit@pn[i]) for t in us]
   holo.extend((ys[0]-2*ys[1]+2*ys[2]-ys[3])/(2*h**3));direct.extend((ys0[0]-2*ys0[1]+2*ys0[2]-ys0[3])/(2*h**3))
  for n in [38,48,64]:
   for kind,y in [('exact_centered_loop_flux',holo),('point_curvature_stencil',direct),('exact_third_jet',On@truth)]:
    rec=Z@(invs[n]@np.array(y[:6*n]));err=norm(rec-truth)/norm(truth);key=(kind,n);rows.append(dict(h=h,pairs=n,mode=kind,relative_error=err,ratio=prev.get(key,err)/err if err else 0));prev[key]=err
 with (out/'jet_convergence.csv').open('w') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
 return {'u0':u0,'F_derivatives':[exact_profile_deriv(u0,k) for k in range(4)],'truth_norm':float(norm(truth)),'Q_residual':float(np.max(abs(Q@truth))),'nodes':nodes}
def ricci_symbolic():
 u,v,x,y=sp.symbols('u v x y');coords=[u,v,x,y];f=sp.Function('F')(u);g=sp.Matrix([[f*(x*x-y*y),-1,0,0],[-1,0,0,0],[0,0,1,0],[0,0,0,1]]);gi=g.inv();Gamma=np.empty((4,4,4),dtype=object)
 for a,b,c in __import__('itertools').product(range(4),repeat=3):Gamma[a,b,c]=sp.simplify(sum(gi[a,j]*(sp.diff(g[j,c],coords[b])+sp.diff(g[j,b],coords[c])-sp.diff(g[b,c],coords[j]))/2 for j in range(4)))
 R=np.empty((4,4,4,4),dtype=object)
 for a,b,c,d in __import__('itertools').product(range(4),repeat=4):R[a,b,c,d]=sp.simplify(sp.diff(Gamma[a,d,b],coords[c])-sp.diff(Gamma[a,c,b],coords[d])+sum(Gamma[a,c,j]*Gamma[j,d,b]-Gamma[a,d,j]*Gamma[j,c,b] for j in range(4)))
 Ric=sp.Matrix(4,4,lambda i,j:sp.simplify(sum(R[a,i,a,j] for a in range(4))));assert Ric==sp.zeros(4);assert R[2,0,0,2]==f and R[3,0,0,3]==-f
 # du, du^dx, du^dy parallel (connection action on covariant forms)
 for a in range(4):
  for b in range(4): assert Gamma[0,a,b]==0
  for j in [2,3]:
   A=sp.zeros(4);A[0,j]=1;A[j,0]=-1
   for b in range(4):
    for c in range(4): assert sp.simplify(sum(Gamma[k,a,b]*A[k,c]+Gamma[k,a,c]*A[b,k] for k in range(4)))==0
 return {'Ricci':str(Ric),'R_uxux':str(-f),'R_uyuy':str(f),'parallel_forms':True}
def ribbons(out,rtol):
 rows=[]
 for name,f in [('flat',lambda t:0.),('positive',bump),('zero_mean',F)]:
  integral=quad(f,0,1,epsabs=1e-13,epsrel=1e-13)[0]
  def jac(t,z):
   X=z.reshape(2,2,2);out=np.empty_like(X)
   for i,s in enumerate([1,-1]):out[i]=np.array([[0.,1.],[s*f(t),0.]])@X[i]
   return out.ravel()
  sol=solve_ivp(jac,(0,1),np.tile(np.eye(2),(2,1,1)).ravel(),rtol=rtol,atol=rtol/10,method='DOP853',dense_output=True);J=sol.y[:,-1].reshape(2,2,2);assert np.max(abs(np.linalg.det(J)-1))<1e-10
  tt=np.linspace(0,1,1001);j=sol.sol(tt).reshape(2,2,2,-1);rat=j[:,1,0]/j[:,0,0];theta=float(np.sum(J[:,1,0]/J[:,0,0]));ray=quad(lambda t:float(np.sum((sol.sol(t).reshape(2,2,2)[:,1,0]/sol.sol(t).reshape(2,2,2)[:,0,0])**2)),0,1,epsabs=1e-12,epsrel=1e-11)[0];assert abs(theta+ray)<1e-9
  # independent transport around rectangular ribbon in (u,x), y=0, v=0. Both endpoints flat.
  def gamma(t,x):
   z=np.zeros((4,4,4));ff=float(f(t));eps=1e-6
   # analytic F' by explicit bump derivative (valid interior)
   if 0<t<1 and name!='flat':
    bp=float(bump(t))*(1-2*t)/(4*t*t*(1-t)**2);fp=bp if name=='positive' else 2*float(bump(t))+(2*t-1)*bp
   else:fp=0.
   z[2,0,0]=-ff*x;z[1,0,0]=-fp*x*x/2;z[1,0,2]=z[1,2,0]=-ff*x
   return z
  width=.5;corners=np.array([[0.,0,0,0],[1,0,0,0],[1,0,width,0],[0,0,width,0],[0,0,0,0]]);H=np.eye(4)
  for A,B in zip(corners[:-1],corners[1:]):
   d=B-A
   def ode(t,m):
    q=A+t*d;return (-np.einsum('abc,b->ac',gamma(q[0],q[2]),d)@m.reshape(4,4)).ravel()
   res=solve_ivp(ode,(0,1),H.ravel(),rtol=rtol,atol=rtol/10,method='DOP853');H=res.y[:,-1].reshape(4,4)
  # R^x_{uux}=F, R^v_{xux}=F. H = exp(-width * integral * null rotation).
  N=np.zeros((4,4));N[2,0]=N[1,2]=1;expected=expm(-width*integral*N);err=np.max(abs(H-expected));assert err<1e-9,(H,expected,err)
  rows.append(dict(profile=name,integral=integral,holonomy_identity_error=float(np.linalg.norm(H-np.eye(4))),holonomy_flux_residual=float(err),x_end=J[0,0,0],y_end=J[1,0,0],xprime_end=J[0,1,0],yprime_end=J[1,1,0],theta_end=theta,raychaudhuri_residual=theta+ray,min_separation=float(np.min(j[:,0,0])),jacobi_determinant_error=float(np.max(abs(np.linalg.det(J)-1))),transfer_x=J[0].tolist(),transfer_y=J[1].tolist()))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='run1');ap.add_argument('--nodes',type=int,default=24);ap.add_argument('--rtol',type=float,default=2e-12);o=ap.parse_args();out=Path(o.out);out.mkdir(exist_ok=True)
 result={'symbolic':ricci_symbolic(),'jet':jets(out,o.nodes),'ribbons':ribbons(out,o.rtol)};(out/'wave.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
