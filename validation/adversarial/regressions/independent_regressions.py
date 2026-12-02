#!/usr/bin/env python3
"""Read-only mathematical reconstruction of four specified v6 claims.

Run from this directory. Writes only the declared result under --output.
No experimental or synthetic physical data are generated.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import platform
import time

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg as la
import sympy as sp


PAIRS = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2)]
SYM = list(it.combinations_with_replacement(range(6), 2))
RAYS = [(0, 0), (1, 0), (0, 1), (2, 3)]


def pair_coordinate(a, b):
    if a == b:
        return None, 0
    if (a, b) in PAIRS:
        return PAIRS.index((a, b)), 1
    return PAIRS.index((b, a)), -1


def component_coordinate(a, b, c, d):
    p, e = pair_coordinate(a, b)
    q, f = pair_coordinate(c, d)
    if not e or not f:
        return None, 0
    return SYM.index(tuple(sorted((p, q)))), e*f


def multiplicity(inds):
    return math.factorial(len(inds)) // math.prod(math.factorial(n) for n in Counter(inds).values())


def bianchi_matrix(order):
    deriv = list(it.combinations_with_replacement(range(4), order))
    index = {x: i for i, x in enumerate(deriv)}
    rows = []
    for inds in deriv:
        row = [0]*(21*len(deriv))
        for a, b, c, d in [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2)]:
            pos, sign = component_coordinate(a, b, c, d)
            row[21*index[inds]+pos] += sign
        rows.append(row)
    if order:
        for prefix in it.combinations_with_replacement(range(4), order-1):
            for b, c, d in it.combinations(range(4), 3):
                for a1, a2 in PAIRS:
                    row = [0]*(21*len(deriv))
                    for e, f, g in [(b, c, d), (c, d, b), (d, b, c)]:
                        pos, sign = component_coordinate(a1, a2, f, g)
                        inds = tuple(sorted((*prefix, e)))
                        row[21*index[inds]+pos] += sign
                    rows.append(row)
    return deriv, sp.Matrix(rows)


def direct_angular():
    # Construct the component contraction s_A^a k^b s_B^c k^d directly.
    # No bivector-product formula and no project implementation are imported.
    rows = []
    checks = []
    for p, q in RAYS:
        d = sp.Integer(1+p*p+q*q)
        k = sp.Matrix([d, 2*p, 2*q, 1-p*p-q*q])/d
        s = sp.Matrix([0, d-2*p*p, -2*p*q, -2*p])/d
        t = sp.Matrix([0, -2*p*q, d-2*q*q, -2*q])/d
        eta = sp.diag(-1, 1, 1, 1)
        checks.append([str((v.T*eta*w)[0]) for v, w in [(k, k), (k, s), (k, t), (s, s), (t, t), (s, t)]])
        for s_a, s_b in [(s, s), (t, t), (s, t)]:
            row = [sp.S.Zero]*21
            for a, b, c, e in it.product(range(4), repeat=4):
                pos, sign = component_coordinate(a, b, c, e)
                if sign:
                    row[pos] += sign*s_a[a]*k[b]*s_b[c]*k[e]
            rows.append(row)
    assert checks == [['0', '0', '0', '1', '1', '0']]*4
    return sp.Matrix(rows), checks


def modular_determinant(mat, prime):
    # Independent row-pivot Gaussian determinant of the selected square minor.
    a = np.array(mat, dtype=np.int64) % prime
    value = 1
    for k in range(len(a)):
        nz = np.flatnonzero(a[k:, k])
        if not len(nz):
            return 0
        p = k+int(nz[0])
        if p != k:
            a[[p, k]] = a[[k, p]]
            value = -value
        pivot = int(a[k, k])
        value = value*pivot % prime
        factors = a[k+1:, k]*pow(pivot, -1, prime) % prime
        a[k+1:, k:] = (a[k+1:, k:] - factors[:, None]*a[k, k:]) % prime
    return int(value % prime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    source_root = args.source_root.resolve()
    start = time.perf_counter()
    result = {'status': 'PASS', 'software': {'Python': platform.python_version(), 'NumPy': np.__version__, 'SciPy': scipy.__version__, 'SymPy': sp.__version__, 'mpmath': mp.__version__}}

    x = sp.symbols('x', positive=True)
    product = sp.series(sp.tan(3*x)*sp.tan(x)**3, x, 0, 10)
    root = sp.series(sp.sqrt(sp.tan(3*x)*sp.tan(x)**3), x, 0, 8)
    excess = sp.series(4*sp.atan(sp.sqrt(sp.tan(3*x)*sp.tan(x)**3)), x, 0, 8)
    expected_product = 3*x**4+12*x**6+sp.Rational(218, 5)*x**8
    expected_root = sp.sqrt(3)*(x**2+2*x**4+sp.Rational(79, 15)*x**6)
    expected_excess = sp.sqrt(3)*(4*x**2+8*x**4+sp.Rational(256, 15)*x**6)
    assert sp.expand(product.removeO()-expected_product) == 0
    assert sp.expand(root.removeO()-expected_root) == 0
    assert sp.expand(excess.removeO()-expected_excess) == 0
    t = sp.symbols('t')
    e_t = sp.expand(expected_excess.subs(x, t/4))
    result['spherical_series'] = {'product': str(product), 'positive_square_root': str(root), 'four_arctan_in_x': str(excess), 'excess_in_t': str(e_t)+' + O(t**8)', 'antecedent': 'tan(3x)*tan(x)**3, an analytic nonnegative function for real x near 0; after factoring x**4 its residual is strictly positive.'}

    delta, z = sp.symbols('delta z', real=True)
    rho = sp.sqrt(1-delta)
    log_chain = sp.simplify(-(1-z**2)*sp.diff(sp.log(rho), delta))
    assert sp.simplify(log_chain-(1-z**2)/(2*(1-delta))) == 0
    result['temporal_margin'] = {'rho': str(rho), 'd_log_rho_d_delta': str(sp.diff(sp.log(rho), delta)), 'chain_rule_result': str(log_chain), 'interpretation': 'z=t_{sqrt(1-delta)}; exponent 2 and a minus sign inside 1-z**2; positive derivative because 0<z<1.'}

    B, kappa = sp.symbols('B kappa', positive=True)
    I = sp.symbols('I', positive=True)
    lag = -sp.sqrt(I)/kappa
    p_l = sp.simplify(lag-2*I*sp.diff(lag, I))
    stress = sp.diag(-lag, lag, p_l, p_l).subs(I, B**2)
    result['flux_corollary'] = {'P_L': str(p_l), 'magnetic_stress_positive_B': str(stress), 'citation_target': 'newphys:eq:general-magnetic-stress = (C.3)', 'transformation_law': 'B -> exp(-2u) B; I -> exp(-4u) I; dV -> exp(2u) dV is unnumbered prose immediately following (C.3).', 'comparison': 'Einstein=diag(K,-K,0,0)=kappa*T gives K=abs(B).'}
    print('Symbolic identities checked.', flush=True)

    deriv, Q = bianchi_matrix(3)
    angular, screen_checks = direct_angular()
    # Curvature multiplicities are counted over every ordered index quadruple.
    curvature_weights = Counter(component_coordinate(*inds)[0] for inds in it.product(range(4), repeat=4) if component_coordinate(*inds)[1])
    weights = np.array([multiplicity(inds)*curvature_weights[c] for inds in deriv for c in range(21)], dtype=float)
    outweights = np.array([multiplicity(inds)*w for inds in deriv for _ in RAYS for w in [1, 1, 2]], dtype=float)
    A = sp.kronecker_product(sp.eye(len(deriv)), angular)
    supplied = np.load(source_root/'research/closure/acquisition/four_ray_norm_matrices.npz')
    assert np.array_equal(np.array(Q, dtype=float), supplied['domain_constraints'])
    assert np.array_equal(weights, supplied['domain_weights'])
    assert np.array_equal(outweights, supplied['output_weights'])
    assert np.array_equal(np.array(angular, dtype=float), supplied['calibrated_angular_matrix'])
    print('Direct contractions and counted ordered norms match supplied matrices exactly.', flush=True)

    # Exact domain basis, followed by QR in the declared positive norm.
    ns = Q.nullspace()
    basis = sp.Matrix.hstack(*ns)
    assert basis.shape == (420, 224)
    assert Q*basis == sp.zeros(Q.rows, basis.cols)
    weighted_basis = np.sqrt(weights)[:, None]*np.array(basis, dtype=float)
    orthonormal, triangular = la.qr(weighted_basis, mode='economic')
    operator = np.sqrt(outweights)[:, None]*np.array(A, dtype=float)/np.sqrt(weights)[None, :]
    M = operator@orthonormal
    u, singular, vh = la.svd(M, full_matrices=False)
    exact_coordinate_candidate = la.solve_triangular(triangular, vh[-1])
    result['tau_independent'] = {'domain_dimension': basis.cols, 'domain_rank_exact': Q.cols-basis.cols, 'output_dimension': A.rows, 'tau_3_svd': float(singular[-1]), 'sigma_max_3_svd': float(singular[0]), 'smallest_5_singular_values': singular[-5:].tolist(), 'basis_orthogonality_residual': float(la.norm(orthonormal.T@orthonormal-np.eye(224))), 'construction': 'Exact rational Bianchi kernel, direct ordered component contractions, exact norm multiplicities, weighted QR, SVD.', 'supplied_matrices_match_exact_direct_construction': True}
    print(json.dumps(result['tau_independent'], indent=2), flush=True)

    # Evaluate the candidate Rayleigh quotient at 80 decimal places using exact
    # matrices; this is a high-precision diagnostic, not an interval certificate.
    mp.mp.dps = 80
    coords = [mp.mpf(float(v)) for v in exact_coordinate_candidate]
    def mp_rational(v):
        p, q = v.as_numer_denom()
        return mp.mpf(int(p))/mp.mpf(int(q))
    def sparse_apply(matrix, vector):
        sums = [[] for _ in range(matrix.rows)]
        for (i, j), val in matrix.todok().items():
            sums[i].append(mp_rational(val)*vector[j])
        return [mp.fsum(items) for items in sums]
    tensor = sparse_apply(basis, coords)
    values = sparse_apply(A, tensor)
    norm2 = mp.fsum(mp.mpf(int(w))*v*v for w, v in zip(weights, tensor))
    obs2 = mp.fsum(mp.mpf(int(w))*v*v for w, v in zip(outweights, values))
    rq = obs2/norm2
    result['tau_independent']['rayleigh_quotient_80dps'] = mp.nstr(rq, 70)
    result['tau_independent']['sqrt_rayleigh_80dps_diagnostic'] = mp.nstr(mp.sqrt(rq), 70)
    result['tau_independent']['high_precision_scope'] = 'The exact-matrix Rayleigh quotient is evaluated at 80 dps on a double-precision singular-vector candidate; the displayed extra digits are diagnostic, not claimed certified digits of the true minimum.'

    # Verify the exact supplied minor on the independently reconstructed map.
    certfile = source_root/'research/closure/acquisition/block_acquisition_checks.json'
    certificate = next(x['certificate'] for x in json.loads(certfile.read_text())['fixed_ray_orders'] if x['order'] == 3)
    scales = [1+p*p+q*q for p, q in RAYS]
    integer_angular = sp.diag(*[d*d for d in scales for _ in range(3)])*angular
    assert all(v.q == 1 for v in integer_angular)
    raw = Q.col_join(sp.kronecker_product(sp.eye(len(deriv)), integer_angular))
    minor = raw.extract(certificate['selected_rows'], certificate['selected_columns'])
    det = modular_determinant(minor, certificate['prime'])
    assert det == certificate['determinant_of_selected_minor_mod_prime'] == 774190
    result['exact_positivity'] = {'prime': certificate['prime'], 'minor_dimension': 420, 'computed_residue': det, 'expected_residue': certificate['determinant_of_selected_minor_mod_prime'], 'conclusion': 'The unweighted rational stacked (Q_3,L_3) has full column rank. Positive row and norm scalings preserve injectivity, proving tau_3>0.'}
    result['elapsed_seconds'] = time.perf_counter()-start
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'status': 'PASS', 'tau_3_svd': result['tau_independent']['tau_3_svd'], 'sqrt_rayleigh_80dps_diagnostic': result['tau_independent']['sqrt_rayleigh_80dps_diagnostic'], 'residue': det, 'elapsed_seconds': result['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
