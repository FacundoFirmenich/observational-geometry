#!/usr/bin/env python3
"""Independent exact regression checks of the focused manuscript.
The universal theorems use their written proofs. Finite checks do not prove
universal analytic or geometric statements by sampling.
"""
from pathlib import Path
import itertools as it
import json, math, sys
import sympy as s
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
checks=[]
def check(name, expr):
    if isinstance(expr,s.MatrixBase): ok=all(s.simplify(e)==0 for e in expr)
    else: ok=s.simplify(expr)==0
    if not ok: raise AssertionError((name,expr))
    checks.append(name)
def require(name, value):
    if not bool(value):raise AssertionError(name)
    checks.append(name)
# E15: directly reconstruct the first-order constraint and response matrices.
P=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
L={z:(i,1) for i,z in enumerate(P)}|{z[::-1]:(i,-1) for i,z in enumerate(P)}
S=list(it.combinations_with_replacement(range(6),2));IX={z:i for i,z in enumerate(S)}
Q=[]
for a in range(4):
 r=[0]*84
 for i in range(3):r[21*a+IX[i,i+3]]=1
 Q.append(r)
for a,b,c in it.combinations(range(4),3):
 for i in range(6):
  r=[0]*84
  for e,f,g in [(a,b,c),(b,c,a),(c,a,b)]:
   j,sg=L[f,g];r[21*e+IX[tuple(sorted((i,j)))]]+=sg
  Q.append(r)
Q=s.Matrix(Q); B=s.Matrix.hstack(*Q.nullspace())
require('E15 rank and kernel dimension',B.shape==(84,60));check('E15 exact kernel',Q*B)
des=json.loads((ROOT/'certificates/stage15/run1/exact_system.json').read_text())
# Actual ordered design as archived and printed in Appendix H.
pairs=[((0,1,0,0),(1,0,0,0,1,-2)),((0,0,1,0),(0,0,0,1,0,0)),((0,0,0,1),(0,0,1,0,-2,0)),((1,1,1,0),(0,1,-1,0,2,2)),((1,-1,0,1),(0,0,1,2,1,0)),((1,0,-1,-1),(0,1,0,0,0,2)),((1,-1,0,-1),(0,0,0,1,-1,0)),((1,-1,1,0),(0,0,0,0,0,1)),((1,0,-1,1),(1,0,0,0,1,-2)),((1,1,-1,-1),(0,0,0,1,1,-1))]
eta=s.diag(-1,1,1,1)
frames=[s.Matrix(u) for u in [(1,0,0,0),(2,1,0,0),(2,0,1,0)]]
blocks=[]
for i,(v,p) in enumerate(pairs):
 require(f'E15 direction {i+1} spacelike',sum(x*x for x in v[1:])>v[0]**2)
 require(f'E15 plane {i+1} simple/spacelike',sum(p[k]*p[k+3] for k in range(3))==0 and sum(x*x for x in p[3:])>sum(x*x for x in p[:3]))
 F=s.zeros(4)
 for x,(a,b) in zip(p,P):F[a,b]=x;F[b,a]=-x
 require(f'E15 plane {i+1} frame admissibility',any(F*eta*u==s.zeros(4,1) for u in frames))
 M=s.zeros(6,84)
 for a in range(4):
  for i0 in range(6):
   for j0 in range(6):M[i0,21*a+IX[tuple(sorted((i0,j0)))]]+=v[a]*p[j0]
 blocks.append(M*B)
D=s.Matrix.vstack(*blocks);require('E15 full rank and determinant magnitude',abs(D.det(method='domain-ge'))==abs(s.Integer(des['determinant'])))
# Stored basis and inverse are checked separately, including exact rational inverse.
B0=s.Matrix(des['basis']);D0=s.Matrix(des['matrix']);I0=s.Matrix(des['inverse'])
check('E15 archived kernel',s.Matrix(des['constraints'])*B0)
check('E15 archived right inverse',D0*I0-s.eye(60));check('E15 archived left inverse',I0*D0-s.eye(60))
# All-order rank/count polynomial identities, not an all-order proof by test.
j=s.symbols('j', integer=True, nonnegative=True);N=(j+1)*(j+4)*(j+5);r=3*(j+3)**2-8
check('all-order polynomial count',10*(j+5)*(j+4)*(j+3)/6-4*(j+6)*(j+5)*(j+4)/6-N)
check('all-order kernel polynomial',N-r-(j**3+7*j*j+11*j+1));check('trace plus shear count',(j+3)**2+2*(j+1)*(j+5)-r)
# E22: independently calculate Ricci from the conformal Christoffel symbols
# for an axis-aligned null line (rotationally equivalent to any n0).
t,x,y,z=s.symbols('t x y z',real=True);alpha,c=s.symbols('alpha c',real=True);X=(t,x,y,z)
def conformal_ricci(f):
 df=[s.diff(f,a) for a in X];dg=eta*s.Matrix(df)
 Gamma=[[[int(a==b)*df[d]+int(a==d)*df[b]-eta[b,d]*dg[a] for d in range(4)]for b in range(4)]for a in range(4)]
 return s.Matrix(4,4,lambda b,d:s.simplify(sum(s.diff(Gamma[a][b][d],X[a])-s.diff(Gamma[a][b][a],X[d])+sum(Gamma[a][a][e]*Gamma[e][b][d]-Gamma[a][d][e]*Gamma[e][b][a] for e in range(4)) for a in range(4))))
u=z-t;R0=conformal_ricci(alpha*t);R1=conformal_ricci(alpha*t+c*u*u/2)
origin={t:0,x:0,y:0,z:0};L0=R0.subs(origin);L1=R1.subs(origin)
check('E22 direct background Ricci',L0-s.diag(0,2*alpha**2,2*alpha**2,2*alpha**2))
ell=s.Matrix([-1,0,0,1]);check('E22 Ricci difference',L1-L0+2*c*ell*ell.T)
sc0=s.trace(eta*L0);sc1=s.trace(eta*L1)
check('E22 equal nonzero scalar',sc1-sc0);check('E22 scalar background',sc0-6*alpha**2)
check('E22 background invariant',s.trace((eta*L0)**2)-sc0**2/3)
check('E22 invariant difference',s.trace((eta*L1)**2)-sc1**2/3+8*c*alpha**2)
q=s.symbols('q',real=True);k=s.Matrix([1,0,0,q]);check('E22 directional trace polynomial',(k.T*(L1-L0)*k)[0]+2*c*(1-q)**2)
th=s.symbols('theta',real=True);f=(1-s.cos(th))**2;check('E22 quartic sensitivity',s.series(f,th,0,8).removeO()-th**4/4+th**6/24)
check('E22 U aperture',f.subs(th,s.pi/6)-(7-4*s.sqrt(3))/4);check('E22 antipodal ratio',4/f.subs(th,s.pi/6)-(112+64*s.sqrt(3)))
# Exact representative of the finite-ray construction, not a proof by enumeration.
ns=[s.Matrix(n) for n in [(1,0,0),(0,1,0),(0,0,1)]];P0=s.prod((-t+n.dot(s.Matrix([x,y,z])))**2 for n in ns)
p={t:0,x:1,y:2,z:3};eps=s.symbols('epsilon',real=True);omega=eps*P0/(2*P0.subs(p))*(-t+x-1)**2
for i,n in enumerate(ns):
 v=s.symbols('v',real=True);line=dict(zip(X,[v,*[v*a for a in n]]))
 check(f'E22 finite ray {i+1} value',omega.subs(line));check(f'E22 finite ray {i+1} gradient',s.Matrix([s.diff(omega,a).subs(line) for a in X]))
check('E22 off-ray witness value',omega.subs(p));check('E22 off-ray witness gradient',s.Matrix([s.diff(omega,a).subs(p) for a in X]));ell=s.Matrix([-1,1,0,0]);check('E22 off-ray Hessian',s.hessian(omega,X).subs(p)-eps*ell*ell.T)
result={'status':'PASS','checks':len(checks),'names':checks,'scope':'Exact finite checks of E15 and conformal E22 formulae; original E22 verifier not executed; analytic proofs remain required.'}
path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'verification/cqg_additions_results.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
