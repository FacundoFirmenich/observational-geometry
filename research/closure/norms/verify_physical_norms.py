"""Finite exact checks for physical finite-completion norms.

Direct evaluation inversion and direct contraction matrices are constructed
independently of the closed operator formulas. Formal basis vectors are used;
there are no empirical data, random draws, or simulated observations.
The contract separates these finite assertions from the all-order proofs.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from math import comb, factorial
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import sympy as sp
from sympy.functions.combinatorial.numbers import stirling
import mpmath as mp

EPS = (-1, 1, 1, 1)


def index3(j):
    return sorted((a for a in product(range(j + 1), repeat=3) if sum(a) <= j),
                  key=lambda a: (sum(a), a))


def index4(j):
    return [(j - sum(a),) + a for a in index3(j)]


def weight(mu):
    return factorial(sum(mu)) // sp.prod(factorial(x) for x in mu)


def temporal(j):
    ix = index3(j)
    mus = index4(j)
    w = list(map(weight, mus))
    h = sp.Rational(1, 2 * (j + 1))
    E = sp.Matrix([[w[k] * sp.prod((h * a[i]) ** gamma[i] for i in range(3))
                    for k, gamma in enumerate(ix)] for a in ix])
    # Direct inverse of tensor evaluation: no Newton/Stirling map is used here.
    B = E.inv()
    assert B * E == sp.eye(len(ix))
    R = [h ** (-r) / comb(j, r) * sum(
        sp.Rational(2 ** s * stirling(s, r, kind=1), factorial(s))
        for s in range(r, j + 1)) for r in range(j + 1)]
    for row, gamma in enumerate(ix):
        assert sum(abs(v) for v in B.row(row)) == R[sum(gamma)]
        for col, a in enumerate(ix):
            assert (-1) ** (sum(gamma) + sum(a)) * B[row, col] >= 0
    S2 = sum(comb(j, r) * 3 ** r * R[r] ** 2 for r in range(j + 1))
    assert S2 == sum(w[k] * sum(abs(v) for v in B.row(k)) ** 2
                     for k in range(len(ix)))
    x = sp.symbols("x0:4")
    direct = sum(w[k] * R[sum(gamma)] * sp.prod(x[i] ** mus[k][i] for i in range(4))
                 for k, gamma in enumerate(ix))
    positive = sum(sp.Rational(2 ** s, factorial(s)) * x[0] ** (j - s)
                   * sp.prod(2 * (j + 1) * sum(x[1:]) + q * x[0] for q in range(s))
                   for s in range(j + 1))
    assert sp.Poly(direct - positive, *x).is_zero
    frobenius2 = sum(w[row] * sum(v * v for v in B.row(row)) for row in range(len(ix)))
    assert frobenius2 <= S2
    return {"j": j, "dimension": len(ix), "matrix_entries_checked": len(ix) ** 2,
            "B_inverse_exact": True, "all_row_signs_and_sums_exact": True,
            "positive_polynomial_exact": True, "S_j_squared": str(S2),
            "weighted_B_Frobenius_squared": str(frobenius2),
            "row_sum_lower_bound_squared": str(S2 / len(ix))}


def bianchi(j):
    ix = index4(j)
    loc = {mu: k for k, mu in enumerate(ix)}
    d = len(ix)
    w = list(map(weight, ix))
    H = sp.MutableSparseMatrix(d, 16 * d, {})
    for out, mu in enumerate(ix):
        for b in range(4):
            if not mu[b]:
                continue
            for a in range(4):
                nu = list(mu)
                nu[b] -= 1
                nu[a] += 1
                H[out, 16 * loc[tuple(nu)] + 4 * a + b] = sp.Rational(4 * mu[b] * EPS[a], j)
    W = sp.SparseMatrix(d, d, {(i,i): value for i,value in enumerate(w)})
    Winv_source = sp.SparseMatrix(16*d, 16*d,
        {(16*i+a,16*i+a): sp.Rational(1,value) for i,value in enumerate(w) for a in range(16)})
    ambient = H * Winv_source * H.T * W
    assert ambient == 16 * (1 + sp.Rational(3, j)) * sp.eye(d)

    # Orthogonal projector in the 16 ordered entries, including double
    # off-diagonal multiplicity and Lorentz trace removal.
    P = sp.MutableSparseMatrix(16, 16, {})
    for a, b, c, e in product(range(4), repeat=4):
        P[4*a+b, 4*c+e] = (
            sp.Rational(int(a == c and b == e) + int(a == e and b == c), 2)
            - sp.Rational(EPS[a] * EPS[c] * int(a == b and c == e), 4))
    assert P * P == P and P.T == P and P.trace() == 9
    derivative_inverse = sp.SparseMatrix(d, d, {(i,i): sp.Rational(1,value) for i,value in enumerate(w)})
    restricted_metric_inverse = sp.kronecker_product(derivative_inverse, P)
    gram = H * restricted_metric_inverse * H.T * W

    # Build Q Box independently by differentiating every tensor-basis monomial.
    qbox = sp.MutableSparseMatrix(d, d, {})
    for col, mu in enumerate(ix):
        for a in range(4):
            if mu[a] < 2:
                continue
            for b in range(4):
                nu = list(mu)
                nu[a] -= 2
                nu[b] += 2
                row = loc[tuple(nu)]
                qbox[row, col] += sp.Rational(w[col] * mu[a] * (mu[a] - 1) * EPS[a] * EPS[b], w[row])
    expected = (4 + sp.Rational(32, j)) * sp.eye(d) + sp.Rational(8, j*j) * qbox
    assert gram == expected
    lam = sp.symbols("lambda")
    spectrum = {4 + sp.Rational(32, j) + sp.Rational(32 * k * (j-k+1), j*j):
                (j - 2*k + 1) ** 2 for k in range(j//2 + 1)}
    polynomial = sp.prod((lam - value) ** multiplicity for value, multiplicity in spectrum.items())
    assert sp.Poly(gram.charpoly(lam).as_expr() - polynomial, lam).is_zero
    maximum = max(spectrum)
    assert maximum == 12 + sp.Rational(48, j) - sp.Rational(24 * (j % 2), j*j)
    recomposition2 = 1 + maximum / 12
    assert recomposition2 == 2 + sp.Rational(4, j) - sp.Rational(2 * (j % 2), j*j)
    return {"j": j, "target_dimension": d, "ambient_input_dimension": 16*d,
            "STF_input_dimension": 9*d, "ambient_Gram_exact": True,
            "STF_Gram_differential_identity_exact": True,
            "STF_Gram_characteristic_polynomial_exact": True,
            "ambient_norm_squared": str(16 * (1 + sp.Rational(3, j))),
            "STF_norm_squared": str(maximum),
            "recomposition_norm_squared": str(recomposition2),
            "STF_Gram_spectrum": [{"eigenvalue": str(a), "multiplicity": b}
                                  for a, b in spectrum.items()]}


def curvature_identities():
    g = sp.diag(*EPS)
    positions = list(product(range(4), repeat=4))
    def kn(S):
        return sp.Matrix([g[a,c]*S[b,d] + g[b,d]*S[a,c] - g[a,d]*S[b,c] - g[b,c]*S[a,d]
                          for a,b,c,d in positions])
    def ric(R):
        R = dict(zip(positions, R))
        return sp.Matrix(4, 4, lambda b, d: sum(EPS[a] * R[a,b,a,d] for a in range(4)))
    G = sp.Matrix([g[a,c]*g[b,d]-g[a,d]*g[b,c] for a,b,c,d in positions])
    assert (G.T * G)[0] == 24 and ric(G) == 3*g
    basis = []
    for a in range(4):
        for b in range(a + 1, 4):
            S = sp.zeros(4)
            S[a,b] = S[b,a] = 1
            basis.append(S)
    for a in range(1, 4):
        S = sp.zeros(4)
        S[0,0] = S[a,a] = 1
        basis.append(S)
    Scols = sp.Matrix.hstack(*(sp.Matrix(list(S)) for S in basis))
    Ccols = sp.Matrix.hstack(*(kn(S) / 2 for S in basis))
    assert Ccols.T*Ccols == 2*Scols.T*Scols
    assert all(ric(Ccols[:, i]) == basis[i] for i in range(9))
    assert G.T * Ccols == sp.zeros(1, 9)
    alpha = sp.Matrix([sp.Rational(v,7) for v in (1,4,4,4)])
    beta = sp.Matrix([0,1,-1,0])
    assert (alpha.T * alpha)[0] == 1 and (alpha.T * beta)[0] == 0
    omega = beta * alpha.T - alpha * beta.T
    R = sp.Matrix([omega[a,b] * omega[c,d] for a,b,c,d in positions])
    S = ric(R)
    scalar = sp.trace(g*S)
    S0 = S - scalar*g/4
    Weyl = R-kn(S0)/2-scalar*G/12
    assert ric(Weyl) == sp.zeros(4)
    assert (Weyl.T * R)[0] == (Weyl.T * Weyl)[0]
    q = (alpha.T * g * alpha)[0]
    assert (R.T*R)[0] == 16
    assert (Weyl.T*Weyl)[0] == 8 - sp.Rational(8,3)*q*q
    Rd = dict(zip(positions, R))
    for e,a,b,c,d in product(range(4), repeat=5):
        assert alpha[e]*Rd[a,b,c,d] + alpha[a]*Rd[b,e,c,d] + alpha[b]*Rd[e,a,c,d] == 0
    return {"ordered_curvature_components": 256, "STF_basis_vectors": 9,
            "Ricci_right_inverse_and_Gram_exact": True, "G_norm_squared": "24",
            "witness_alpha": list(map(str, alpha)), "witness_beta": list(map(str, beta)),
            "witness_Weyl_norm_squared": str((Weyl.T*Weyl)[0]),
            "all_1024_differential_Bianchi_witness_entries_zero": True}


def stationary_root():
    lo = sp.Rational("0.0413850659036391")
    hi = sp.Rational("0.0413850659036392")
    def log_bounds(u):
        lower = sum((-1) ** (m+1) * u ** m / m for m in range(1, 41))
        upper = lower + u ** 41 / 41
        return lower, upper
    lo_lb, lo_ub = log_bounds(lo)
    hi_lb, hi_ub = log_bounds(hi)
    assert lo_ub < lo / (1 + 12*lo*lo)
    assert hi_lb > hi / (1 + 12*hi*hi)
    mp.mp.dps = 80
    u = mp.findroot(lambda x: mp.log1p(x)-x/(1+12*x*x), (mp.mpf('.03'),mp.mpf('.06')))
    t = 2*mp.sqrt(3)*u/mp.sqrt(1+12*u*u)
    base = 4*mp.sqrt(3)*(1+u)**(1+1/u)/mp.sqrt(1+12*u*u)
    return {"rational_root_bracket": [str(lo), str(hi)], "log_series_terms": [40,41],
            "bracket_signs_certified_over_Q": True,
            "display_only_numerics_80_decimal_precision": {
                "u_star": mp.nstr(u,60), "t_star": mp.nstr(t,60), "Lambda_rec": mp.nstr(base,60)},
            "Lambda_rec_display_is_not_an_interval_certificate": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    maxima = []
    for j in range(13):
        q, r = divmod(j, 4)
        expected = factorial(j) // (factorial(q)**(4-r)*factorial(q+1)**r)
        actual = max(map(weight, index4(j)))
        assert actual == expected
        maxima.append({"j": j, "w_j_max": str(actual), "all_multiindices": len(index4(j))})
    results = {"assertions_passed": True, "coefficient_domain": "Q, except labeled display-only numerics",
               "randomness_used": False, "multinomial_maxima": maxima,
               "temporal": [temporal(j) for j in range(1,5)],
               "bianchi": [bianchi(j) for j in range(1,7)],
               "curvature": curvature_identities(), "root": stationary_root(),
               "scope": "Finite checks only; see physical_completion_EN.tex for all-order proofs."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"status": "completed", "temporal_orders": [1,2,3,4],
                      "bianchi_orders": [1,2,3,4,5,6], "result": str(args.output)}))


if __name__ == "__main__":
    main()
