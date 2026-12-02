"""Independent exact checks of the added conformal-parameter passage in v7.

Checks all homogeneous monomials at j=0,1,2,3 and the specified j=2 Weyl
counterexample. These are formal polynomial identities, not synthetic data.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import json

import sympy as sp

X=sp.Matrix(sp.symbols('X0:4'))
g=sp.diag(-1,1,1,1)
xi=g*X
Q=(X.T*g*X)[0]
EPS=(-1,1,1,1)


def expand_matrix(M):
    return M.applyfunc(sp.expand)


def check_parameter(P,j):
    m=j+2
    f=sp.expand(Q*P)
    H=2*f*g
    Hf=sp.hessian(f,X)
    A=sp.Rational(2,m*(m+1))*(m*(m-1)*P*g+Hf)
    fA=sp.Rational(4*(m-1),m+1)*P
    assert sp.expand((X.T*A*X)[0]-Q*fA)==0
    alpha=A*X
    Phi=expand_matrix(Q*A-xi*alpha.T-alpha*xi.T+fA*xi*xi.T)
    w=H*X
    p=(X.T*H*X)[0]
    N=expand_matrix(H-sp.Matrix(4,4,lambda a,b:(sp.diff(w[b],X[a])+sp.diff(w[a],X[b]))/m)
                    +sp.hessian(p,X)/(m*(m+1)))
    assert Phi==N
    assert expand_matrix(N*X)==sp.zeros(4,1)
    z=w/m-sp.Matrix([sp.diff(p,x) for x in X])/(2*m*(m+1))
    gauge=sp.Matrix(4,4,lambda a,b:sp.diff(z[b],X[a])+sp.diff(z[a],X[b]))
    assert expand_matrix(H-N-gauge)==sp.zeros(4)
    return N,H,gauge


def linear_riemann(H):
    return {(a,b,c,d):sp.expand((sp.diff(H[a,d],X[b],X[c])+sp.diff(H[b,c],X[a],X[d])
        -sp.diff(H[a,c],X[b],X[d])-sp.diff(H[b,d],X[a],X[c]))/2)
        for a,b,c,d in product(range(4),repeat=4)}


def linear_weyl(H):
    R=linear_riemann(H)
    Ric=sp.Matrix(4,4,lambda b,d:sum(EPS[a]*R[a,b,a,d] for a in range(4)))
    scalar=sp.trace(g*Ric)
    S=Ric-scalar*g/4
    C={}
    for a,b,c,d in product(range(4),repeat=4):
        wedge=g[a,c]*S[b,d]+g[b,d]*S[a,c]-g[a,d]*S[b,c]-g[b,c]*S[a,d]
        G=g[a,c]*g[b,d]-g[a,d]*g[b,c]
        C[a,b,c,d]=sp.expand(R[a,b,c,d]-wedge/2-scalar*G/12)
    return C


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True,
                        help='Manuscript root containing EN/integration/optical_fibre_extension.tex.')
    parser.add_argument('--output',type=Path,required=True,
                        help='Destination JSON file for the new execution receipt.')
    args=parser.parse_args()
    source=args.source_root.resolve()/'EN/integration/optical_fibre_extension.tex'
    cases=[]
    for j in range(4):
        count=0
        for mu in product(range(j+1),repeat=4):
            if sum(mu)!=j:
                continue
            P=sp.prod(X[a]**mu[a] for a in range(4))
            N,H,gauge=check_parameter(P,j)
            # At the two smallest orders verify all curvature slots as well.
            if j<=1:
                assert all(v==0 for v in linear_riemann(gauge).values())
            count+=1
        cases.append({'j':j,'all_homogeneous_monomials':count,'A_membership_exact':True,
                      'normal_representative_identity_exact':True,'radial_identity_exact':True,
                      'removed_term_is_symmetric_derivative_exact':True,
                      'all_256_gauge_curvature_components_checked':bool(j<=1)})
    P=X[0]**2
    simple=expand_matrix(P*(Q*g-xi*xi.T))
    C=linear_weyl(simple)
    asserted=-X[1]**2/6+X[2]**2/3-X[3]**2/6
    assert sp.expand(C[0,2,0,2]-asserted)==0
    assert sp.diff(C[0,2,0,2],X[1],2)==sp.Rational(-1,3)
    normal,H,gauge=check_parameter(P,2)
    assert all(v==0 for v in linear_weyl(normal).values())
    assert all(v==0 for v in linear_riemann(gauge).values())
    result={'status':'PASS in the stated exact finite ranges; general algebra reviewed separately.',
            'proof_source': 'Reserved in the private manuscript; finite mathematical check only.',
            'script_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
            'arithmetic':'exact rational polynomial algebra','randomness_used':False,
            'manuscript_modified':False,'cases':cases,
            'counterexample_j2_P_X0_squared':{'C_linear_0202':str(C[0,2,0,2]),
                'partial_1_squared_at_zero':str(sp.diff(C[0,2,0,2],X[1],2)),
                'A_conf_normal_representative_all_Weyl_components_zero':True,
                'removed_gauge_all_Riemann_components_zero':True},
            'software':{'sympy':sp.__version__}}
    target=args.output.resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':result['status'],'output':str(target),'homogeneous_monomials':sum(c['all_homogeneous_monomials'] for c in cases),
                      'counterexample':result['counterexample_j2_P_X0_squared']},ensure_ascii=False))


if __name__=='__main__':
    main()
