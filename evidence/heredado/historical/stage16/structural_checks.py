"""Independent arithmetic certificates and exact vacuum pp-wave verification."""
import json,itertools as it,math
from pathlib import Path
import numpy as np,sympy as s
from stage16 import rank_mod,matrix_raw
p=Path('run1');j=json.loads((p/'certificate.json').read_text());Q=np.array(j['constraints'],dtype=np.int64);B=np.array(j['kernel_basis'],dtype=np.int64)
assert not np.any(Q@B);prime=1000033;assert s.isprime(prime)
O=np.concatenate([matrix_raw(np.array(x['v']),np.array(x['p'])) for x in j['design']]);Od=np.concatenate([matrix_raw(np.array(v)) for v in j['directions']]);cert={k:rank_mod(a,prime) for k,a in [('constraints',Q),('basis',B),('21_pairs',O@B),('7_directions',Od@B)]};assert [a['rank'] for a in cert.values()]==[84,126,126,126]
# Normal tensor dimension count (degree m=k+2). Surjectivity proven in report.
dim=[]
for k in range(9):
 m=k+2;d=10*math.comb(m+3,3)-4*math.comb(m+4,3);assert d==(k+1)*(k+4)*(k+5);dim.append(dict(k=k,new_components=d,total=sum((j+1)*(j+4)*(j+5) for j in range(k+1)),count_lower_bound=math.ceil(d/6)))
# verify normal-tensor surjectivity formula on each monomial vector in degree 5 (m=4)
x=s.symbols('x0:4');n=0
for powers in it.product(range(6),repeat=4):
 if sum(powers)!=5:continue
 for k in range(4):
  w=s.zeros(4,1);w[k]=s.prod(z**a for z,a in zip(x,powers));f=(s.Matrix(x).T*w)[0];h=(w.jacobian(x)+w.jacobian(x).T)/4-s.hessian(f,x)/20
  assert all(s.expand(z)==0 for z in h*s.Matrix(x)-w);n+=1
assert n==224
# Exact Brinkmann metric with arbitrary smooth profile; no matter model imposed.
u,v,x,y=s.symbols('u v x y',real=True);F=s.Function('F')(u);coords=[u,v,x,y];g=s.Matrix([[F*(x*x-y*y),-1,0,0],[-1,0,0,0],[0,0,1,0],[0,0,0,1]]);gi=g.inv()
G=s.MutableDenseNDimArray.zeros(4,4,4)
for a,b,c in it.product(range(4),repeat=3):G[a,b,c]=s.simplify(sum(gi[a,l]*(s.diff(g[l,c],coords[b])+s.diff(g[l,b],coords[c])-s.diff(g[b,c],coords[l]))/2 for l in range(4)))
R=s.MutableDenseNDimArray.zeros(4,4,4,4)
for a,b,c,d in it.product(range(4),repeat=4):R[a,b,c,d]=s.simplify(s.diff(G[a,d,b],coords[c])-s.diff(G[a,c,b],coords[d])+sum(G[a,c,k]*G[k,d,b]-G[a,d,k]*G[k,c,b] for k in range(4)))
Ric=s.Matrix(4,4,lambda b,d:s.simplify(sum(R[a,b,a,d] for a in range(4))));assert Ric==s.zeros(4)
Rlow=s.MutableDenseNDimArray.zeros(4,4,4,4)
for a,b,c,d in it.product(range(4),repeat=4):Rlow[a,b,c,d]=s.simplify(sum(g[a,k]*R[k,b,c,d] for k in range(4)))
assert Rlow[0,2,0,2]==-F and Rlow[0,3,0,3]==F
# Additional scalar invariant R_abcd R^abcd vanishes for this wave; R nonzero for F != 0.
nonzero=[(idx,Rlow[idx]) for idx in it.product(range(4),repeat=4) if Rlow[idx]!=0];I=s.simplify(sum(a*b*s.prod(gi[i,j] for i,j in zip(idx,jdx)) for idx,a in nonzero for jdx,b in nonzero));assert I==0
# Optimize bound for second derivative, independent sizes.
a,b,c,delta,h,d=s.symbols('A B C delta h d',positive=True);E=a*h*h+b*d*d+c*delta/(h*h*d*d);hopt=(b*c*delta/a**2)**s.Rational(1,6);dopt=s.sqrt(a/b)*hopt
assert s.simplify(s.diff(E,h).subs({h:hopt,d:dopt}))==0;assert s.simplify(s.diff(E,d).subs({h:hopt,d:dopt}))==0
res=dict(second_prime=prime,certificates=cert,normal_tensor_dimensions=dim,normal_tensor_monomials_verified=n,pp_wave=dict(metric=str(g),ricci=str(Ric),nonzero_lower_curvature=[{'indices':idx,'value':str(val)} for idx,val in nonzero],kretschmann=str(I)),resolution=dict(hopt=str(hopt),dopt=str(dopt)))
Path('structural.json').write_text(json.dumps(res,indent=2)+'\n');print('OK second prime, 224 normal tensor monomials, pp-wave vacuum, resolution stationary conditions')
