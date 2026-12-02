"""Focused independent exact checks of the finite/ordered reconstruction chains.

This verifies formal polynomial and tensor identities, not simulated data.
Finite ranges do not replace the universal proofs reviewed in AUDIT_NORMAS_ES.md.
The manuscript source is read-only throughout.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations, product
from math import comb, factorial
from pathlib import Path
import argparse
import json

import numpy as np
import sympy as sp

EPS = (-1, 1, 1, 1)


def index3(j):
    return sorted((a for a in product(range(j + 1), repeat=3) if sum(a) <= j),
                  key=lambda a: (sum(a), a))


def weight(mu):
    return factorial(sum(mu)) // sp.prod(factorial(k) for k in mu)


def temporal(j, rho):
    ix = index3(j)
    mus = [(j - sum(a),) + a for a in ix]
    ws = list(map(weight, mus))
    h = rho / (j + 1)
    # Direct tensor evaluation, independent of the Stirling formula for K.
    E = sp.Matrix([[ws[c] * sp.prod((h * a[k]) ** g[k] for k in range(3))
                    for c, g in enumerate(ix)] for a in ix])
    B = E.inv()
    V = sp.Matrix([[sp.prod(comb(a[k], b[k]) if a[k] >= b[k] else 0
                            for k in range(3)) for b in ix] for a in ix])
    K = B * V
    assert E * B == B * E == sp.eye(len(ix))
    assert E * K == V
    c = [[sp.Integer(0)] * (j + 1) for _ in range(j + 1)]
    c[0][0] = 1
    for s in range(1, j + 1):
        for r in range(1, s + 1):
            c[s][r] = c[s-1][r-1] + (s-1) * c[s-1][r]
    R = [h**(-r) / comb(j, r) * sum(sp.Rational(2**s, factorial(s)) * c[s][r]
                                   for s in range(r, j + 1)) for r in range(j + 1)]
    for row, g in enumerate(ix):
        assert sum(abs(v) for v in B.row(row)) == R[sum(g)]
        for col, a in enumerate(ix):
            assert (-1)**(sum(g)+sum(a)) * B[row, col] >= 0
    b_inf = max(sum(abs(v) for v in B.row(row)) for row in range(len(ix)))
    k_inf = max(sum(abs(v) for v in K.row(row)) for row in range(len(ix)))
    assert max(sum(abs(v) for v in V.inv().row(row)) for row in range(len(ix))) == 2**j
    if rho == sp.Rational(1, 2):
        assert k_inf == sp.Rational((2*(j+1))**j, factorial(j))
        assert b_inf == sp.Rational((4*(j+1))**j, factorial(j))
    W = sp.diag(*ws)
    sign = sp.Matrix([(-1)**sum(a) for a in ix])
    S2 = (sign.T * B.T * W * B * sign)[0]
    assert S2 == sum(comb(j, r) * 3**r * R[r]**2 for r in range(j+1))
    numeric = lambda M: float(np.sqrt(np.linalg.eigvalsh(np.array(M, dtype=float))[-1]))
    return {
        'j': j, 'rho': str(rho), 'dimension': len(ix),
        'direct_evaluation_inverse_and_newton_conversion_exact': True,
        'row_sums_and_signs_all_entries_exact': True,
        'K_infinity': str(k_inf), 'B_infinity': str(b_inf),
        'row_sums': list(map(str, R)), 'S_squared': str(S2),
        'norms_display_only_float64': {'B_2': numeric(B.T*B), 'weighted_B_2': numeric(B.T*W*B)},
        'all_derivative_weights_equal_one': bool(W == sp.eye(len(ix))),
    }


def bianchi(j):
    ix = [(j-sum(g),) + g for g in index3(j)]
    loc = {mu: k for k, mu in enumerate(ix)}
    ws = list(map(weight, ix))
    d = len(ix)
    H = sp.zeros(d, 16*d)
    # Input-first polynomial action 4/j epsilon_a x_b partial_a.
    for col, nu in enumerate(ix):
        for a, b in product(range(4), repeat=2):
            if not nu[a]:
                continue
            mu = list(nu)
            mu[a] -= 1
            mu[b] += 1
            row = loc[tuple(mu)]
            H[row, 16*col+4*a+b] = sp.Rational(4*EPS[a]*nu[a]*ws[col], j*ws[row])
    P = sp.Matrix(16, 16, lambda r, s:
        sp.Rational(int(r//4 == s//4 and r%4 == s%4) + int(r//4 == s%4 and r%4 == s//4), 2)
        - sp.Rational(EPS[r//4]*EPS[s//4]*int(r//4 == r%4 and s//4 == s%4), 4))
    assert P.T == P and P*P == P and P.rank() == 9
    W = sp.diag(*ws)
    Winv = sp.diag(*(sp.Rational(1,v) for v in ws))
    ambient = H*sp.kronecker_product(Winv, sp.eye(16))*H.T*W
    assert ambient == 16*(1+sp.Rational(3,j))*sp.eye(d)
    gram = H*sp.kronecker_product(Winv, P)*H.T*W
    lam = sp.Symbol('lambda')
    spectrum = {4+sp.Rational(32,j)+sp.Rational(32*k*(j-k+1),j*j): (j-2*k+1)**2
                for k in range(j//2+1)}
    assert sp.Poly(gram.charpoly(lam).as_expr() - sp.prod((lam-v)**m for v,m in spectrum.items()), lam).is_zero
    expected = 12+sp.Rational(48,j)-sp.Rational(24*(j%2),j*j)
    assert max(spectrum) == expected
    return {'j':j, 'all_ambient_Gram_entries_exact':True, 'STF_characteristic_polynomial_exact':True,
            'ambient_norm_squared':str(16*(1+sp.Rational(3,j))),
            'STF_norm_squared':str(expected), 'Rec_norm_squared':str(1+expected/12)}


def kulkarni_nomizu():
    positions = list(product(range(4), repeat=4))
    ploc = {p:i for i,p in enumerate(positions)}
    g = sp.diag(*EPS)
    twoforms = []
    for a,b in combinations(range(4),2):
        v = sp.zeros(4)
        v[a,b],v[b,a] = 1,-1
        twoforms.append(v)
    curvature_cols = []
    for p in range(6):
        for q in range(p,6):
            curvature_cols.append(sp.Matrix([twoforms[p][a,b]*twoforms[q][c,d]
                + (twoforms[q][a,b]*twoforms[p][c,d] if p!=q else 0)
                for a,b,c,d in positions]))
    pairspace = sp.Matrix.hstack(*curvature_cols)
    cyclic = sp.Matrix([[v[ploc[a,b,c,d]]+v[ploc[a,c,d,b]]+v[ploc[a,d,b,c]]
                         for v in curvature_cols] for a,b,c,d in positions])
    assert cyclic.rank() == 1
    Rbasis = pairspace * sp.Matrix.hstack(*cyclic.nullspace())
    assert Rbasis.rank() == 20
    def ric(R):
        return sp.Matrix(4,4,lambda b,d:sum(EPS[a]*R[ploc[a,b,a,d]] for a in range(4)))
    def kn(S):
        return sp.Matrix([g[a,c]*S[b,d]+g[b,d]*S[a,c]-g[a,d]*S[b,c]-g[b,c]*S[a,d]
                          for a,b,c,d in positions])
    sym=[]
    for a in range(4):
        for b in range(a,4):
            S=sp.zeros(4)
            S[a,b]=S[b,a]=1
            sym.append(S)
    Scols=sp.Matrix.hstack(*(sp.Matrix(list(S)) for S in sym))
    KNcols=sp.Matrix.hstack(*(kn(S) for S in sym))
    Riccols=sp.Matrix.hstack(*(sp.Matrix(list(ric(Rbasis[:,i]))) for i in range(20)))
    assert Rbasis.T*KNcols == 4*Riccols.T*Scols
    for S in sym:
        tr=sp.trace(g*S)
        assert ric(kn(S)) == 2*S+tr*g
        assert (kn(S).T*kn(S))[0] == 8*sum(v*v for v in S)+4*tr*tr
    G=sp.Matrix([g[a,c]*g[b,d]-g[a,d]*g[b,c] for a,b,c,d in positions])
    assert (G.T*G)[0] == 24 and ric(G) == 3*g
    assert kn(g) == 2*G
    stf=[S for S in sym if sp.trace(g*S)==0]
    for a in range(1,4):
        S=sp.zeros(4)
        S[0,0]=S[a,a]=1
        stf.append(S)
    assert len(stf)==9
    C=sp.Matrix.hstack(*(kn(S)/2 for S in stf))
    S0=sp.Matrix.hstack(*(sp.Matrix(list(S)) for S in stf))
    assert C.T*C == 2*S0.T*S0 and G.T*C == sp.zeros(1,9)
    return {'all_algebraic_curvature_basis_dimension':20, 'symmetric_two_tensor_basis_dimension':10,
            'adjoint_identity_all_200_basis_pairs_exact':True, 'Ricci_contraction_identity_exact':True,
            'STF_right_inverse_Gram_exact':True, 'G_squared_norm':24, 'g_wedge_g_equals_2G':True}


def conformal_derivative():
    X=sp.symbols('X0:4')
    Q=-X[0]**2+sum(x*x for x in X[1:])
    rays=[(1,1,0,0),(1,-1,0,0),(1,0,1,0)]
    ell=X[3]
    cases=[]
    for j in range(1,5):
        f=Q*ell**j
        for k in rays:
            first=sum(k[a]*sp.diff(f,X[a]) for a in range(4))
            second=sp.expand(sum(k[a]*sp.diff(first,X[a]) for a in range(4)))
            assert second==0
        assert sp.hessian(f,X)!=sp.zeros(4)
        cases.append({'j':j,'all_three_directional_second_derivatives_identically_zero':True,
                      'Hessian_not_identically_zero':True})
    t,qx,b,qk,lx,lk=sp.symbols('t qx b qk lx lk')
    for j in range(1,5):
        shift=(qx+2*t*b+t*t*qk)*(lx+t*lk)**j
        assert sp.diff(shift,t,2).subs({qk:0,lk:0}).expand()==0
    return {'finite_examples':cases,'shift_identity_verified_as_polynomial_at_orders_1_to_4':True,
            'universal_argument':'For Q(k)=ell(k)=0, f(X+t k)=(Q(X)+2t g(X,k))ell(X)^j is affine in t for every X.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True,
                        help='Manuscript root containing EN/integration and EN/layout.')
    parser.add_argument('--output', type=Path, required=True,
                        help='Destination JSON file for the new execution receipt.')
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    sources=['EN/integration/finite_complement.tex','EN/integration/physical_completion.tex',
             'EN/integration/fixed_ray_minimum.tex','EN/integration/data_contract.tex',
             'EN/layout/appendix_null.tex','EN/integration/full_cone.tex',
             'EN/integration/relativistic_jets.tex','EN/integration/master_notation.tex','EN/paper.tex']
    result={'primary_source_root':str(source_root),'proof_review_is_separate_from_finite_checks':True,
            'arithmetic':'Exact rational arithmetic except explicitly labelled float64 norm displays.',
            'randomness_used':False,'manuscript_modified':False,
            'proof_sources': 'Reserved in the private manuscript; finite mathematical check only.',
            'temporal':[temporal(j,rho) for j in range(1,5) for rho in (sp.Rational(1,2),sp.Integer(1))],
            'bianchi':[bianchi(j) for j in range(1,5)],
            'kulkarni_nomizu':kulkarni_nomizu(),'conformal':conformal_derivative(),
            'software':{'sympy':sp.__version__,'numpy':np.__version__}}
    result['script_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
    result['status']='PASS in the stated finite ranges; universal proofs reviewed separately.'
    target=args.output.resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':result['status'],'output':str(target),'temporal_cases':8,
                      'bianchi_orders':[1,2,3,4],'curvature_basis_pairs':200},ensure_ascii=False))


if __name__=='__main__':
    main()
