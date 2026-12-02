"""Exact FLRW affine-optical twins; second-jet affine/Bianchi check."""
import json,itertools as it
from pathlib import Path
import sympy as s
import numpy as np
from CERTIFY_STAGE21 import P,L,S,I,D,DI,constraints,integer_kernel,obs,modrank,primes
ROOT=Path(__file__).resolve().parent
q=s.symbols('q',positive=True);lam=s.Rational(3,5)*(1-q**5)
daff=lambda f:s.diff(f,q)/(-3*q**4)
# Past-directed affine parameter, a(0)=1 at the receiving observer.
Y=q**2;Z=3*q**2*(1-q);r=s.Rational(4,3)/q**10
assert s.simplify(Y*daff(Z)-daff(Y)*Z)==1
for f in (Y,Z):assert s.simplify(daff(daff(f))+r*f/2)==0
# Pinney's solution, curvature k_sp=B0-H0^2, B0=4/9.
models=[(Y,s.Rational(0)),(q**2*s.sqrt(2*q*q-5*q+4),s.Rational(7,36))]
g=s.diag(-1,1,1,1);u=s.Matrix([-1,0,0,0]);proj=g+u*u.T
G=s.diag(-1,-1,-1,1,1,1)

def U(x,y):
    return s.Matrix(6,6,lambda i,j: x[P[i][0]]*y[P[j][0]]*g[P[i][1],P[j][1]]-x[P[i][0]]*y[P[j][1]]*g[P[i][1],P[j][0]]-x[P[i][1]]*y[P[j][0]]*g[P[i][0],P[j][1]]+x[P[i][1]]*y[P[j][1]]*g[P[i][0],P[j][0]])

Q,meta=constraints();B=integer_kernel(Q);assert B.shape==(210,126)
cert=json.loads((ROOT/'certificate.json').read_text());A=s.Matrix.vstack(*[s.Matrix(obs(tuple(d)))*B for d in cert['directions']]);T=s.Matrix.vstack(*[s.Matrix(obs(tuple(d),tuple(v)))*B for d,v in cert['extra_pairs']]);M=A.col_join(T)
# Compute exact curvature action on both pairs of tensor indices.
def curvature_commutator(C,a,b):
    i,sg=L[a,b] if a!=b else (0,0)
    form=s.zeros(4)
    for j,(c,d) in enumerate(P):form[c,d]=sg*C[j,i];form[d,c]=-sg*C[j,i]
    R=g*form;W=s.zeros(6);eye=s.eye(4)
    for j,(c,d) in enumerate(P):
        V=R[:,c]*eye[:,d].T+eye[:,c]*R[:,d].T;V=V-V.T
        for l,(e,f) in enumerate(P):W[l,j]=V[e,f]
    return -W.T*C-C*W

# solve modular system exactly and independently of the physical reference.
def rat_mod(z,p):return (int(z.p)%p)*pow(int(z.q),-1,p)%p

def solve_mod(A,b,p):
    a=np.column_stack((np.array(A,dtype=np.int64)%p,np.array(b,dtype=np.int64)%p));n=A.shape[1];m=A.shape[0];rank=0
    for j in range(n):
        k=rank+int(np.flatnonzero(a[rank:,j])[0]);a[[rank,k]]=a[[k,rank]];a[rank]=a[rank]*pow(int(a[rank,j]),-1,p)%p
        for i in range(m):
            if i!=rank:a[i]=(a[i]-a[i,j]*a[rank])%p
        rank+=1
    assert rank==n and np.array_equal(a[:n,:n],np.eye(n,dtype=np.int64)) and not np.any(a[n:,-1]);return a[:n,-1]

zjets=[];rows=[];refC=None;s0=None;rawjets=[];mat=np.array(M,dtype=np.int64)
for a,ksp in models:
    assert s.simplify(daff(daff(a))+r*a/2-ksp/a**3)==0
    dt=lambda f:s.simplify(a*s.diff(f,q)/(3*q**4));H=-daff(a);h=s.simplify(H.subs(q,1));hd=s.simplify(dt(H).subs(q,1));aa=s.simplify(dt(H)+H**2);bb=s.simplify(H**2+ksp/a**2);dd=s.simplify(bb-aa)
    val=lambda f:s.simplify(f.subs(q,1));b0,d0=val(bb),val(dd);b1,b2=val(dt(bb)),val(dt(dt(bb)));d1,d2=val(dt(dd)),val(dt(dt(dd)))
    C=b0*G+d0*U(u,u)
    if refC is None:refC=C
    else:assert C==refC
    N=[h*proj[i,:].T for i in range(4)];Up=[U(n,u)+U(u,n) for n in N];U0=U(u,u);R2={}
    for i,j in it.product(range(4),repeat=2):
        nn=s.Matrix([-u[i]*hd*proj[j,k]+h*h*(proj[i,j]*u[k]+u[j]*proj[i,k]) for k in range(4)])
        uu=U(nn,u)+U(u,nn)+U(N[i],N[j])+U(N[j],N[i]);R2[i,j]=(u[i]*u[j]*b2-h*b1*proj[i,j])*G+(u[i]*u[j]*d2-h*d1*proj[i,j])*U0-d1*(u[i]*Up[j]+u[j]*Up[i])+d0*uu
    K={(i,j):curvature_commutator(C,i,j) for i,j in it.product(range(4),repeat=2)}
    assert all(R2[i,j]-R2[j,i]==K[i,j] for i,j in K)
    # Affine right-hand side computed solely from R, not from the unknown Hessian.
    rhs=[]
    for m in meta:
        if m is None:rhs.append(s.Integer(0));continue
        a0,b,c,d,i=m;v=0
        for e,f,g0 in [(b,c,d),(c,d,b),(d,b,c)]:j,sg=L[f,g0];v+=sg*K[a0,e][i,j]/2
        rhs.append(-v)
    rhs=s.Matrix(rhs);ss=s.Matrix([((R2[i,j]+R2[j,i])/2)[k,l] for i,j in D for k,l in S]);assert Q*ss==rhs
    if s0 is None:
        sol,params=Q.gauss_jordan_solve(rhs);s0=sol.subs({x:0 for x in params});assert Q*s0==rhs
    else:assert Q*s0==rhs
    coeff=B.gauss_jordan_solve(ss-s0)[0];assert B*coeff==ss-s0;zjets.append(coeff);rawjets.append(ss)
    for p in primes:
        vv=np.array([rat_mod(x,p) for x in coeff],dtype=np.int64);yy=np.array([rat_mod(x,p) for x in M*coeff],dtype=np.int64);assert np.array_equal(solve_mod(mat,yy,p),vv)
    # scalar optical invariance and independent redshift at q=4/5
    at=s.Rational(4,5);rho=3*bb;p_eff=-2*aa-bb
    assert s.simplify(2*dd/a**2-r)==0
    data={'H0':str(h),'spatial_curvature':str(ksp),'a3_proper_time':str(val(dt(dt(dt(a))))),'a4_proper_time':str(val(dt(dt(dt(dt(a)))))),'R0':str(val(6*(aa+bb))),'r0':str(val(r)),'r_affine_first_past':str(val(daff(r))),'r_affine_second':str(val(daff(daff(r)))),'scalar_Hessian_tt':str(val(dt(dt(6*(aa+bb))))),'redshift_q_4_5_exact':str(s.simplify(1/a.subs(q,at)-1)),'redshift_q_4_5_decimal':float((1/a.subs(q,at)-1).evalf()),'rho_q_4_5':str(s.simplify(rho.subs(q,at))),'pressure_q_4_5':str(s.simplify(p_eff.subs(q,at))),'affine_rhs_nonzero':rhs!=s.zeros(106,1)};rows.append(data);print(data,flush=True)
assert zjets[0]!=zjets[1] and A*(zjets[0]-zjets[1])==s.zeros(A.rows,1)
assert M*(zjets[0]-zjets[1])!=s.zeros(M.rows,1)
result={'models':rows,'past_affine_length_q_4_5':str(lam.subs(q,s.Rational(4,5))),'common_angular_Jacobi_distance_q_4_5':str(Z.subs(q,s.Rational(4,5))),'common_optical_trace_all_orders':True,'second_jet_homogeneous_difference_in_kernel':True,'affine_second_jet_modular_reconstructions':4,'scalar_hessian_tt_different':rows[0]['scalar_Hessian_tt']!=rows[1]['scalar_Hessian_tt']}
(ROOT/'flrw.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
