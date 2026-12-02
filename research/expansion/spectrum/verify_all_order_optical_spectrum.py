#!/usr/bin/env python3
"""Finite discriminating checks for the separately proved optical spectrum.

No fitted constants, random trials, simulated observations, or extrapolations.
Exact identities use QQ; numerical acquisition matrices use IEEE binary64.
"""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import platform

import numpy as np
import sympy as sp


def trace_eigenvalue(L, ell):
    if ell > L:
        return sp.S.Zero
    return sp.Rational(2 ** (L - 1) * math.factorial(L) ** 2,
                       math.factorial(L - ell) * math.factorial(L + ell + 1))


def shear_eigenvalue(L, ell):
    if ell > L:
        return sp.S.Zero
    return sp.Rational(2) ** (L - 3) * math.factorial(L - 2) * math.factorial(L + 2) / (
        math.factorial(L - ell) * math.factorial(L + ell + 1))


def predicted_spectrum(j):
    L = j + 2
    spectrum = Counter()
    for ell in range(L + 1):
        spectrum[trace_eigenvalue(L, ell)] += 2 * ell + 1
    for ell in range(2, L + 1):
        spectrum[shear_eigenvalue(L, ell)] += 2 * (2 * ell + 1)
    return spectrum


def exact_integral(poly, x):
    poly = sp.Poly(sp.expand(poly), x, domain=sp.QQ)
    return sum(coef * sp.Rational(1 - (-1) ** (power + 1), power + 1)
               for (power,), coef in poly.terms())


def check_integrals():
    x = sp.Symbol('x')
    checks = 0
    for L in range(2, 11):
        for ell in range(L + 3):
            measured = exact_integral((1 + x) ** L * sp.legendre(ell, x), x) / 4
            assert measured == trace_eigenvalue(L, ell), (L, ell, measured)
            checks += 1
        for ell in range(2, L + 3):
            k = ell - 2
            d22 = (1 + x) ** 2 * sp.jacobi(k, 0, 4, x) / 4
            expanded = sum((-1) ** a * sp.binomial(k, a) * sp.binomial(k + 4, a)
                           * ((1 + x) / 2) ** (ell - a)
                           * ((1 - x) / 2) ** a for a in range(k + 1))
            assert sp.expand(d22 - expanded) == 0
            measured = exact_integral((1 + x) ** L * d22, x) / 16
            assert measured == shear_eigenvalue(L, ell), (L, ell, measured)
            checks += 2
    for ell in range(2, 9):
        for other in range(2, 9):
            product = (1 + x) ** 4 * sp.jacobi(ell - 2, 0, 4, x) * sp.jacobi(other - 2, 0, 4, x) / 16
            assert exact_integral(product, x) / 2 == (sp.Rational(1, 2 * ell + 1) if ell == other else 0)
            checks += 1
    return {'status': 'PASS', 'coefficient_domain': 'QQ', 'L_range': [2, 10],
            'ell_tested_through': 'L+2, including two degrees beyond each band',
            'wigner_jacobi_identity': True, 'spin_orthogonality_ell_range': [2, 8],
            'exact_identity_count': checks}


def check_generic_bianchi():
    alpha = sp.symbols('a0:4')
    beta = sp.symbols('b0:4')
    gamma = sp.symbols('c0:4')
    wb = [[beta[a] * alpha[b] - beta[b] * alpha[a] for b in range(4)] for a in range(4)]
    wc = [[gamma[a] * alpha[b] - gamma[b] * alpha[a] for b in range(4)] for a in range(4)]
    R = {(a, b, c, d): sp.expand((wb[a][b] * wc[c][d] + wc[a][b] * wb[c][d]) / 8)
         for a, b, c, d in itertools.product(range(4), repeat=4)}
    for a, b, c, d in itertools.product(range(4), repeat=4):
        assert sp.expand(R[a,b,c,d] + R[a,c,d,b] + R[a,d,b,c]) == 0
        assert R[a,b,c,d] == R[c,d,a,b]
        assert R[a,b,c,d] == -R[b,a,c,d]
    for i, a, b, c, d in itertools.product(range(4), repeat=5):
        assert sp.expand(alpha[i] * R[a,b,c,d] + alpha[a] * R[b,i,c,d]
                         + alpha[b] * R[i,a,c,d]) == 0
    return {'status': 'PASS', 'coefficient_domain': 'QQ[a0..a3,b0..b3,c0..c3]',
            'algebraic_bianchi_components': 256, 'differential_bianchi_components': 1024,
            'pair_and_antisymmetry_components': 512,
            'scope': 'Symbolic generic evaluation tensor; tensoring further symmetric alpha factors preserves these identities.'}


def symbolic_channels(alpha, b1, b2):
    def wedge(beta):
        return sp.Matrix(4,4, lambda a,b: beta[a]*alpha[b]-beta[b]*alpha[a])
    w1, w2 = wedge(b1), wedge(b2)
    def tensor(w, v):
        return sp.Matrix([sp.expand(w[a,b]*v[c,d]) for a,b,c,d in itertools.product(range(4),repeat=4)])
    E11 = tensor(w1,w1) / 4
    E22 = tensor(w2,w2) / 4
    E12 = (tensor(w1,w2)+tensor(w2,w1)) / 8
    return sp.Matrix.hstack(E11+E22,(E11-E22)/2,E12)


def check_meridional_kernel():
    c, s = sp.symbols('c s')
    north = symbolic_channels([1,0,0,1],[0,1,0,0],[0,0,1,0])
    meridian = symbolic_channels([1,s,0,c],[0,c,0,-s],[0,0,1,0])
    raw = north.T * meridian
    expected = sp.diag((1+c)**2/2,(1+c)**2/8,(1+c)**2/8)
    for entry in raw-expected:
        assert sp.Poly(sp.expand(entry),s).rem(sp.Poly(s*s+c*c-1,s)).as_expr() == 0
    return {'status': 'PASS', 'coefficient_domain': 'QQ[c,s]/(c^2+s^2-1)',
            'kernel': 'diag((1+c)^2/2,(1+c)^2/8,(1+c)^2/8)',
            'all_order_derivative_factor': '(1+c)^j', 'entries_checked': 9}


def check_baseline():
    baseline = json.loads(Path('baseline_optical_spectrum.json').read_text())
    rows = []
    for record in baseline['orders']:
        j = record['j']
        certified = Counter({sp.Rational(row['squared_singular_value']): row['multiplicity']
                             for row in record['exact_spectrum_certificate']['squared_singular_values_with_multiplicities']
                             if sp.Rational(row['squared_singular_value']) != 0})
        assert certified == predicted_spectrum(j), (j, certified, predicted_spectrum(j))
        rows.append({'j':j,'all_exact_eigenvalues_and_multiplicities_agree': True,
                     'exact_nonzero_multiplicity': sum(certified.values())})
    return {'status':'PASS','baseline_status':baseline['status'],'orders':rows,
            'scope':'Comparison with previously certified rational pencil spectra; the formula was derived independently.'}


def numerical_channels(n):
    # Oriented meridional frame, nonsingular at all Gauss--Legendre latitudes.
    rho = np.hypot(n[0],n[1])
    e1 = np.array([n[2]*n[0]/rho,n[2]*n[1]/rho,-rho])
    e2 = np.array([-n[1]/rho,n[0]/rho,0.0])
    alpha = np.r_[1.0,n]
    def wedge(e):
        beta=np.r_[0.0,e]
        return np.outer(beta,alpha)-np.outer(alpha,beta)
    w1,w2=wedge(e1),wedge(e2)
    E11=np.einsum('ab,cd->abcd',w1,w1).ravel()/4
    E22=np.einsum('ab,cd->abcd',w2,w2).ravel()/4
    E12=(np.einsum('ab,cd->abcd',w1,w2)+np.einsum('ab,cd->abcd',w2,w1)).ravel()/8
    return np.array([E11+E22,(E11-E22)/2,E12])


def check_new_order(j):
    L=j+2
    x,w=np.polynomial.legendre.leggauss(L+1)
    azimuths=2*L+1
    points=[]
    weights=[]
    for xi,wi in zip(x,w):
        for p in range(azimuths):
            phi=2*np.pi*p/azimuths
            rho=np.sqrt(1-xi*xi)
            points.append([rho*np.cos(phi),rho*np.sin(phi),xi])
            weights.append(wi/(2*azimuths))
    points=np.array(points)
    weights=np.array(weights)
    channels=np.array([numerical_channels(n) for n in points])
    # This is the finite acquisition Gram in actual all-ordered tensor norm.
    curvature_gram=np.einsum('iar,kbr->iakb',channels,channels)
    derivative_gram=(1+points@points.T)**j
    gram=(curvature_gram*derivative_gram[:,None,:,None]
          *np.sqrt(weights)[:,None,None,None]*np.sqrt(weights)[None,None,:,None])
    gram=gram.reshape(3*len(points),3*len(points))
    values=np.linalg.eigvalsh((gram+gram.T)/2)
    spectrum=predicted_spectrum(j)
    predicted=np.array(sorted(float(value) for value,count in spectrum.items() for _ in range(count)))
    rank=len(predicted)
    zeros=values[:-rank]
    actual=values[-rank:]
    max_error=float(np.max(np.abs(actual-predicted)))
    max_relative_error=float(np.max(np.abs(actual-predicted)/predicted))
    max_zero=float(np.max(np.abs(zeros)))
    threshold=100*np.finfo(float).eps*len(values)*float(predicted[-1])
    assert max_error < threshold
    assert max_zero < threshold
    assert max_relative_error < 1e-8
    return {'j':j,'status':'PASS','quadrature_nodes':len(points),'gram_dimension':len(values),
            'expected_positive_rank':rank,'observed_positive_rank_above_threshold':int(np.sum(values>threshold)),
            'max_absolute_eigenvalue_error':max_error,'max_relative_eigenvalue_error':max_relative_error,
            'max_absolute_zero_eigenvalue':max_zero,'absolute_threshold':threshold,
            'predicted_sigma_min_squared':str(min(spectrum)),'predicted_sigma_max_squared':str(max(spectrum)),
            'construction':'Direct Riesz Gram of all 256 ordered curvature slots times (k_n dot_E k_m)^j, weighted by positive product quadrature.',
            'scope':'Independent finite numerical discriminator, not a proof for all orders.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-file',required=True)
    args=parser.parse_args()
    result={'status':'PASS','software':{'python':platform.python_version(),'numpy':np.__version__,'sympy':sp.__version__},
            'randomness':{'used':False},
            'generic_riesz_identities':check_generic_bianchi(),
            'meridional_kernel':check_meridional_kernel(),
            'harmonic_integrals':check_integrals(),
            'baseline_exact_comparison':check_baseline(),
            'new_orders_direct_riesz_gram':[check_new_order(j) for j in (4,5)]}
    output=Path(args.output_file)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'exact_identity_count':result['harmonic_integrals']['exact_identity_count'],
                      'new_orders':[{'j':row['j'],'max_relative_eigenvalue_error':row['max_relative_eigenvalue_error']}
                                    for row in result['new_orders_direct_riesz_gram']]}))


if __name__=='__main__':
    main()
