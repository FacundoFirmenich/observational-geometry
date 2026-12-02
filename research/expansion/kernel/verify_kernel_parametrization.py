#!/usr/bin/env python3
"""Exact finite checks of a homogeneous full-kernel parametrization.

The general classification and nonlinear fibre equivalence are proved in
KERNEL_PROOF.md. This program checks dimensions/maps through order three,
a genuinely nonconformal first-jet example, and a nonflat-background optical
profile by direct Christoffel/curvature evaluation.
"""
from pathlib import Path
import argparse, hashlib, itertools, json, math, platform, sys, time
import sympy as sp
from sympy.polys.matrices import DomainMatrix

X=sp.symbols('t x y z', real=True)
eta=sp.diag(-1,1,1,1)
vec=sp.Matrix(X); cov=eta*vec; Q=(vec.T*cov)[0]
PAIRS=list(itertools.combinations_with_replacement(range(4),2))

def exponents(degree):
    if degree<0: return []
    return [(a,b,c,degree-a-b-c) for a in range(degree+1)
            for b in range(degree-a+1) for c in range(degree-a-b+1)]

def mono(p): return sp.prod(x**a for x,a in zip(X,p))

def coeffs(expr, powers):
    p=sp.Poly(sp.expand(expr),*X)
    terms=p.as_dict()
    return [terms.get(e,sp.S.Zero) for e in powers]

def matrix_rank(A): return DomainMatrix.from_Matrix(A).rank()

def phi(A,f):
    u=A*vec
    return Q*A-cov*u.T-u*cov.T+f*cov*cov.T

def flat_first_curvature(h):
    return {(a,b,c,d):sp.expand((sp.diff(h[a,d],X[b],X[c])+
             sp.diff(h[b,c],X[a],X[d])-sp.diff(h[a,c],X[b],X[d])-
             sp.diff(h[b,d],X[a],X[c]))/2)
            for a,b,c,d in itertools.product(range(4),repeat=4)}

def check_order(j):
    powers=exponents(j); higher=exponents(j+2); d=len(powers)
    C=sp.zeros(len(higher),11*d)
    H=sp.zeros(10*len(higher),11*d)
    for idx,(a,b) in enumerate(PAIRS):
        for pidx,p in enumerate(powers):
            column=idx*d+pidx; A=sp.zeros(4); A[a,b]=mono(p);A[b,a]=mono(p)
            c=(vec.T*A*vec)[0]; h=phi(A,0)
            C[:,column]=sp.Matrix(coeffs(c,higher))
            H[:,column]=sp.Matrix([u for r,s in PAIRS for u in coeffs(h[r,s],higher)])
    for pidx,p in enumerate(powers):
        f=mono(p);column=10*d+pidx
        C[:,column]=sp.Matrix(coeffs(-Q*f,higher))
        H[:,column]=sp.Matrix([u for a,b in PAIRS for u in coeffs(f*cov[a]*cov[b],higher)])
    assert matrix_rank(C)==len(higher)
    basis=C.nullspace();B=sp.Matrix.hstack(*basis)
    assert C*B==sp.zeros(C.rows,B.cols)
    image=H*B; rank=matrix_rank(image)
    gauge_powers=exponents(j-1);G=sp.zeros(11*d,4*len(gauge_powers))
    for a in range(4):
        for pidx,p in enumerate(gauge_powers):
            v=sp.zeros(4,1);v[a]=mono(p)
            A=cov*v.T+v*cov.T;f=2*(v.T*vec)[0]
            G[:,a*len(gauge_powers)+pidx]=sp.Matrix(
                [u for r,s in PAIRS for u in coeffs(A[r,s],powers)]+coeffs(f,powers))
    assert C*G==sp.zeros(C.rows,G.cols)
    assert H*G==sp.zeros(H.rows,G.cols)
    gauge_rank=matrix_rank(G) if G.cols else 0
    assert gauge_rank==4*len(gauge_powers)
    normal_powers=exponents(j+3)
    R=sp.zeros(4*len(normal_powers),10*len(higher))
    index={p:i for i,p in enumerate(normal_powers)}
    for i,(a,b) in enumerate(PAIRS):
        for k,p in enumerate(higher):
            q=list(p);q[b]+=1;R[a*len(normal_powers)+index[tuple(q)],i*len(higher)+k]+=1
            if a!=b:
                q=list(p);q[a]+=1;R[b*len(normal_powers)+index[tuple(q)],i*len(higher)+k]+=1
    assert R*image==sp.zeros(R.rows,image.cols)
    expected=j**3+7*j*j+11*j+1
    assert rank==expected
    assert B.cols-gauge_rank==expected
    return {'j':j,'parameter_ambient_dimension':11*d,'divisibility_constraint_rank':len(higher),
            'admissible_parameter_dimension':B.cols,'gauge_dimension':gauge_rank,
            'image_rank_exact':rank,'expected_optical_kernel_dimension':expected,
            'radial_identity_exact':True,'gauge_annihilated_exactly':True,
            'coefficient_domain':'Q'}

def example():
    A=sp.zeros(4);A[0,1]=A[1,0]=X[2];A[0,2]=A[2,0]=-X[1]
    assert (vec.T*A*vec)[0]==0
    h=sp.simplify(phi(A,0));assert (h*vec).applyfunc(sp.expand)==sp.zeros(4,1)
    R=flat_first_curvature(h)
    Ric=sp.Matrix(4,4,lambda b,d:sp.expand(sum(eta[a,a]*R[a,b,a,d] for a in range(4))))
    sc=sp.expand(sum(eta[a,a]*Ric[a,a] for a in range(4)))
    C={}
    for a,b,c,d in itertools.product(range(4),repeat=4):
        C[a,b,c,d]=sp.expand(R[a,b,c,d]-(eta[a,c]*Ric[b,d]-eta[a,d]*Ric[b,c]
                           -eta[b,c]*Ric[a,d]+eta[b,d]*Ric[a,c])/2+
                            sc*(eta[a,c]*eta[b,d]-eta[a,d]*eta[b,c])/6)
    nonzero=[]
    for inds,c in C.items():
        for e in range(4):
            val=sp.diff(c,X[e]).subs(dict.fromkeys(X,0))
            if val!=0: nonzero.append({'component':list(inds),'derivative':e,'value':str(val)})
    assert nonzero
    return h,{'A_01':'y','A_02':'-x','other_A_components':'zero except symmetry',
              'A_XX_exactly_zero':True,'nonzero_first_Weyl_jet_components':nonzero[:8],
              'linearized_Ricci':[[str(v) for v in Ric.row(i)] for i in range(4)],
              'linearized_scalar':str(sc)}

def ray_curvature(g,k,lam):
    sub={x:lam*k[i] for i,x in enumerate(X)}
    G=g.subs(sub);inv=sp.simplify(G.inv())
    dg=[g.diff(x).subs(sub) for x in X]
    ddg=[[g.diff(x,y).subs(sub) for y in X] for x in X]
    dinv=[-inv*dg[a]*inv for a in range(4)]
    first=[[[sp.expand((dg[b][a,c]+dg[c][a,b]-dg[a][b,c])/2)
             for c in range(4)] for b in range(4)] for a in range(4)]
    Gamma=[[[sum(inv[a,e]*first[e][b][c] for e in range(4))
             for c in range(4)] for b in range(4)] for a in range(4)]
    def dGamma(a,b,c,r):
        return sum(dinv[r][a,e]*first[e][b][c]+inv[a,e]*(
            ddg[r][b][e,c]+ddg[r][c][e,b]-ddg[r][e][b,c])/2 for e in range(4))
    def R(a,b,c,d):
        return sum(G[a,e]*(dGamma(e,d,b,c)-dGamma(e,c,b,d)+
                sum(Gamma[e][c][f]*Gamma[f][d][b]-Gamma[e][d][f]*Gamma[f][c][b]
                    for f in range(4))) for e in range(4))
    screen=[2,3]
    tidal=sp.Matrix(2,2,lambda ai,bi:sp.cancel(sum(k[b]*k[d]*R(screen[ai],b,screen[bi],d)
                  for b in range(4) for d in range(4) if k[b]!=0 and k[d]!=0)))
    return tidal,sp.Matrix([[G[a,b] for b in screen] for a in screen])

def nonflat_check(h):
    lam=sp.symbols('lambda',real=True)
    w=sp.Matrix([X[2],0,-X[0],0]);base=eta+w*w.T;k=[1,1,0,0]
    tidal0,gram0=ray_curvature(base,k,lam)
    tidal1,gram1=ray_curvature(base+h,k,lam)
    assert sp.simplify(gram1-gram0)==sp.zeros(2)
    assert sp.simplify(tidal1-tidal0)==sp.zeros(2)
    expected=sp.diag(-(3+2*lam**2)/(1+lam**2),0)
    assert sp.simplify(tidal0-expected)==sp.zeros(2)
    J=sp.diag(-(3+2*lam**2)/(1+lam**2)**2,0)
    D=sp.diag(lam*sp.sqrt(1+lam**2),lam)
    assert sp.simplify(D.diff(lam,2)+J*D)==sp.zeros(2)
    return {'background':'eta + w tensor w, w=(y,0,-t,0)',
            'perturbation':'The cubic h from A_01=y, A_02=-x',
            'ray':'X=lambda(1,1,0,0)',
            'screen_Gram':str(gram0),'coordinate_tidal_matrix':str(tidal0),
            'parallel_screen_tidal_matrix':str(J),'Jacobi_matrix':str(D),
            'both_metrics_direct_curvature_equal_exactly':True,'Jacobi_equation_exact':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-file',required=True);args=p.parse_args()
    out=Path(args.output_file)
    if out.exists():raise SystemExit('Refusing to overwrite result')
    started=time.perf_counter()
    rows=[check_order(j) for j in range(4)]
    h,e=example();n=nonflat_check(h)
    result={'assertion_tested':'Exhaustive exact parameter, gauge and normal-map ranks for j=0..3; explicit nonconformal Weyl first jet; direct finite-curvature equality along one nonflat analytic example.',
            'status':'PASS','orders':rows,'nonconformal_example':e,'nonflat_background_check':n,
            'non_claims':['Finite ranks alone do not prove the all-order classification.','One exact metric example alone does not prove universal optical-fibre equivalence.'],
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'software':{'Python':platform.python_version(),'SymPy':sp.__version__},
            'elapsed_seconds':time.perf_counter()-started}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'ranks':[r['image_rank_exact'] for r in rows],
                      'example_first_Weyl_jet':e['nonzero_first_Weyl_jet_components'][0],
                      'elapsed_seconds':result['elapsed_seconds']},indent=2))
if __name__=='__main__':main()
