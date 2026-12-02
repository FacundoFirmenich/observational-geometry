#!/usr/bin/env python3
"""Deterministic finite consistency checks for proved sampling/Jacobi identities.

The input functions are exact harmonic basis elements and formal noncommuting
curvature symbols. They are mathematical test objects, not measured or simulated
astronomical observations. The all-order claims are established by the TeX proofs;
this bounded verifier checks conventions, normalization and low-order identities.
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp


@lru_cache(None)
def wigner_terms(ell: int, a: int, b: int):
    """Exact factorial expansion of d^ell_{a,b}(theta), in c=cos(theta/2), s=sin(theta/2)."""
    norm = sp.sqrt(math.factorial(ell+a)*math.factorial(ell-a)
                   *math.factorial(ell+b)*math.factorial(ell-b))
    terms = []
    for t in range(2*ell+1):
        args = (ell+b-t, t, a-b+t, ell-a-t)
        if min(args) < 0:
            continue
        ce, se = 2*ell+b-a-2*t, a-b+2*t
        assert ce >= 0 and se >= 0 and ce+se == 2*ell
        coeff = (-1)**(a-b+t)*norm/sp.prod(math.factorial(v) for v in args)
        terms.append((ce, se, coeff))
    return tuple(terms)


def exact_polar_orthogonality(max_ell=5):
    """Check every same-m polar product for spin 0 and 2, ell,ell' <= max_ell.

    Different m are handled in the proof by exact finite Fourier orthogonality.
    No pair in the specified same-m upper triangle is skipped.
    """
    x = sp.Symbol('x', real=True)
    count = 0
    for spin in (0, 2):
        for m in range(-max_ell, max_ell+1):
            degrees = range(max(abs(m), spin), max_ell+1)
            for ell in degrees:
                for other in range(ell, max_ell+1):
                    product = sp.Integer(0)
                    for c1,s1,a1 in wigner_terms(ell,m,-spin):
                        for c2,s2,a2 in wigner_terms(other,m,-spin):
                            assert (c1+c2)%2 == 0 and (s1+s2)%2 == 0
                            product += (a1*a2*(1+x)**((c1+c2)//2)
                                        *(1-x)**((s1+s2)//2)/2**(ell+other))
                    product = sp.Poly(sp.expand(product),x)
                    assert product.degree() <= ell+other
                    # Exact monomial integration, independent of Gaussian nodes.
                    integral = sp.Integer(0)
                    for (degree,),coef in product.terms():
                        if degree%2 == 0:
                            integral += coef/sp.Integer(degree+1)
                    integral = sp.simplify(integral*sp.sqrt((2*ell+1)*(2*other+1)))
                    assert integral == (1 if ell == other else 0), (spin,m,ell,other,integral)
                    count += 1
    return {'spin_values':[0,2], 'ell_max':max_ell,
            'same_m_pairs_checked':count, 'arithmetic':'exact symbolic',
            'assertion':'polar products have polynomial degree <= ell+ell_prime and normalized inner product delta'}


def numeric_gram_checks():
    rows=[]
    for L in range(2,9):
        x,alpha=np.polynomial.legendre.leggauss(L+1)
        N=2*L+1
        phi=2*np.pi*np.arange(N)/N
        weights=np.repeat(alpha/(2*N),N)
        assert np.min(weights)>0 and abs(np.sum(weights)-1)<1e-14
        coshalf=np.repeat(np.sqrt((1+x)/2),N)
        sinhalf=np.repeat(np.sqrt((1-x)/2),N)
        phis=np.tile(phi,L+1)
        entry={'j':L-2,'L':L,'nodes':(L+1)*N}
        for spin in (0,2):
            columns=[]
            for ell in range(spin,L+1):
                for m in range(-ell,ell+1):
                    val=sum(float(coef)*coshalf**ce*sinhalf**se
                            for ce,se,coef in wigner_terms(ell,m,-spin))
                    columns.append(np.sqrt(2*ell+1)*val*np.exp(1j*m*phis))
            B=np.stack(columns,axis=1)
            A=np.sqrt(weights)[:,None]*B
            gram=A.conj().T@A
            defect=float(np.max(np.abs(gram-np.eye(gram.shape[0]))))
            eigen=np.linalg.eigvalsh(gram)
            condition=float(np.sqrt(eigen[-1]/eigen[0]))
            assert defect < 5e-11, (L,spin,defect)
            entry[f'spin_{spin}']={'complex_columns':len(columns),
                                  'max_abs_gram_defect':defect,
                                  'condition_2':condition}
        rows.append(entry)
    return rows


def jacobi_formal_checks(jmax=5):
    lam=sp.Symbol('lambda',real=True)
    T=sp.symbols(f'T0:{jmax+2}',commutative=False)
    D=[sp.Integer(0),sp.Integer(1)]
    for q in range(jmax+2):
        D.append(sp.expand(-sum(sp.binomial(q,a)*T[a]*D[q-a] for a in range(q+1))))
    expected={3:-T[0],4:-2*T[1],5:-3*T[2]+T[0]**2,
              6:-4*T[3]+4*T[1]*T[0]+2*T[0]*T[1],
              7:-5*T[4]+10*T[2]*T[0]+10*T[1]**2+3*T[0]*T[2]-T[0]**3}
    for q,value in expected.items():
        assert sp.expand(D[q]-value)==0
    ds=sum(D[q]*lam**q/sp.factorial(q) for q in range(len(D)))
    ts=sum(T[a]*lam**a/sp.factorial(a) for a in range(len(T)))
    residual=sp.expand(sp.diff(ds,lam,2)+ts*ds)
    for q in range(jmax+2):
        assert sp.expand(residual.coeff(lam,q))==0
    for j in range(jmax+1):
        remainder=sp.expand(-sum(sp.binomial(j+1,a)*T[a]*D[j+1-a] for a in range(j)))
        assert sp.expand(D[j+3]+(j+1)*T[j]-remainder)==0
    # Symmetric exact matrices exhibit why replacing the ordered terms by
    # 6*T0*T1 at order six is incorrect in general.
    T0=sp.Matrix([[1,1],[1,0]])
    T1=sp.Matrix([[0,1],[1,2]])
    ordered=4*T1*T0+2*T0*T1
    wrong=6*T0*T1
    assert ordered != wrong
    return {'j_min':0,'j_max':jmax,'arithmetic':'noncommutative symbolic',
            'explicit_D3_to_D7':{str(k):str(v) for k,v in expected.items()},
            'ode_coefficients_checked':jmax+2,
            'noncommuting_order_countercheck':(ordered-wrong).tolist()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result={'exact_polar':exact_polar_orthogonality(),
            'numerical_gram':numeric_gram_checks(),
            'jacobi':jacobi_formal_checks(),
            'interpretation':'Finite consistency checks only; see uniform_sampling_EN.tex and jacobi_bridge_EN.tex for universal proofs.',
            'randomness_used':False}
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,default=str)+'\n')
    print(json.dumps({'status':'passed','exact_polar_pairs':result['exact_polar']['same_m_pairs_checked'],
                      'gram_band_limits':[2,8],'jacobi_j':[0,5]}))


if __name__=='__main__':
    main()
