"""Exact audit of finite temporal reconstruction, orders 1 through 4.

The inputs are formal polynomial and tensor bases, not observed or simulated
physical data. All asserted identities and ranks use exact arithmetic.
The universal norm estimates are proved in integration/finite_complement.tex;
this script checks their implementation and the stated finite range only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations, combinations_with_replacement, product
from math import comb, factorial
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
import sympy as sp
from sympy.functions.combinatorial.numbers import stirling
from sympy.polys.matrices import DomainMatrix


def indices3(j):
    return sorted((a for a in product(range(j + 1), repeat=3)
                   if sum(a) <= j), key=lambda a: (sum(a), a))


def indices4(j):
    return [(j - sum(a),) + a for a in indices3(j)]


def multifactorial(a):
    return sp.prod(factorial(x) for x in a)


def choose_multi(a, b):
    return sp.prod(comb(x, y) if x >= y else 0 for x, y in zip(a, b))


def infinity_norm(M):
    return max(sum(abs(x) for x in M.row(i)) for i in range(M.rows))


def temporal_check(j):
    ix = indices3(j)
    size = len(ix)
    h = sp.Rational(1, 2 * (j + 1))
    z = sp.symbols("z0:3")
    V = sp.Matrix([[choose_multi(alpha, beta) for beta in ix]
                   for alpha in ix])
    V_inv = sp.Matrix([
        [(-1) ** (sum(beta) - sum(alpha)) * choose_multi(beta, alpha)
         if all(a <= b for a, b in zip(alpha, beta)) else 0
         for alpha in ix] for beta in ix
    ])
    # Build Newton polynomials by multiplication, independently of Stirling.
    N = [sp.Poly(sp.prod(
        sp.Rational(1, factorial(beta[a])) *
        sp.prod(z[a] / h - q for q in range(beta[a]))
        for a in range(3)), *z) for beta in ix]
    assert all(poly.domain in (sp.ZZ, sp.QQ) for poly in N)
    K = sp.Matrix([
        [sp.Rational(factorial(j - sum(gamma)) * multifactorial(gamma),
                     factorial(j)) * N[col].coeff_monomial(gamma)
         for col in range(size)] for gamma in ix
    ])
    K_formula = sp.Matrix([
        [sp.Rational(factorial(j - sum(gamma)) * multifactorial(gamma),
                     factorial(j)) * h ** (-sum(gamma)) * sp.prod(
                         sp.Rational(stirling(b, g, kind=1, signed=True),
                                     factorial(b))
                         if 0 <= g <= b else 0
                         for b, g in zip(beta, gamma))
         for beta in ix] for gamma in ix
    ])
    # E evaluates homogeneous symmetric-tensor components directly.
    E = sp.Matrix([
        [sp.Rational(factorial(j), factorial(j - sum(gamma)) *
                     multifactorial(gamma)) * sp.prod(
                         (h * alpha[a]) ** gamma[a] for a in range(3))
         for gamma in ix] for alpha in ix
    ])
    B = K * V_inv
    assert size == comb(j + 3, 3)
    assert V * V_inv == sp.eye(size)
    assert K == K_formula
    assert E * K == V
    assert B * E == sp.eye(size)
    a_j = sp.Rational((2 * (j + 1)) ** j, factorial(j))
    b_j = 2 ** j * a_j
    assert infinity_norm(V_inv) == 2 ** j
    assert infinity_norm(K) == a_j
    assert infinity_norm(B) == b_j
    for rho, M in ((1, K), (2, B)):
        for row, gamma in enumerate(ix):
            r = sum(gamma)
            asserted_row = h ** (-r) / comb(j, r) * sum(
                sp.Rational(rho ** s * stirling(s, r, kind=1), factorial(s))
                for s in range(r, j + 1))
            assert sum(abs(x) for x in M.row(row)) == asserted_row
    top_row = B.row(ix.index((j, 0, 0)))
    assert sum(x * x for x in top_row) == a_j ** 2 * comb(2 * j, j)
    metric_norms = [-1 + h * h * sum(x * x for x in alpha) for alpha in ix]
    assert max(metric_norms) < 0
    return {
        "j": j, "temporal_nodes": size,
        "screen_matrix_readings": 9 * size, "scalar_entries": 27 * size,
        "admissible_dimension": (j + 1) * (j + 4) * (j + 5),
        "newton_inverse_identity": True,
        "newton_polynomial_and_stirling_maps_equal": True,
        "direct_tensor_evaluation_times_K_equals_V": True,
        "complete_temporal_inverse_identity": True,
        "all_row_sum_formulas_verified": True,
        "V_inverse_infinity_norm": str(infinity_norm(V_inv)),
        "K_infinity_norm": str(a_j), "B_infinity_norm": str(b_j),
        "K_spectral_upper_bound_squared": str(size * a_j ** 2),
        "B_spectral_lower_bound_squared": str(a_j ** 2 * comb(2 * j, j)),
        "B_spectral_upper_bound_squared": str(size * b_j ** 2),
        "C_spectral_upper_bound_squared": str(sp.Rational(131, 3) * size * a_j ** 2),
        "full_error_bound_squared_excluding_A0": str(sp.Rational(131, 3) * size * b_j ** 2),
        "largest_timelike_metric_norm": str(max(metric_norms)),
    }


def bianchi_check(j):
    ix = indices4(j)
    loc = {a: k for k, a in enumerate(ix)}
    size = len(ix)
    eps = (-1, 1, 1, 1)
    rows = [dict() for _ in ix]
    for out, mu in enumerate(ix):
        for b in range(4):
            if not mu[b]:
                continue
            for a in range(4):
                gamma = list(mu)
                gamma[b] -= 1
                gamma[a] += 1
                col = 16 * loc[tuple(gamma)] + 4 * a + b
                rows[out][col] = sp.Rational(4 * mu[b] * eps[a], j)
    used_columns = set()
    for mu, row in zip(ix, rows):
        assert not (used_columns & set(row))
        used_columns.update(row)
        assert sum(x * x for x in row.values()) == (
            sp.Rational(64, j * j) * sum(x * x for x in mu))
    max_row_square = max(sum(x * x for x in row.values()) for row in rows)
    assert max_row_square == 64

    # All homogeneous metric symbols h_pq = X^nu of degree j+2, p <= q.
    # At the flat lower jet the j-th covariant curvature derivative is the
    # ordinary derivative of linearized curvature. This independent formula
    # checks the symmetrized Bianchi map and its factor 4 on every such symbol.
    metric_symbols = 0
    for p, q in combinations_with_replacement(range(4), 2):
        for nu in indices4(j + 2):
            ric = {}
            amplitude = sp.Rational(multifactorial(nu), 2)
            for a, b, d in product(range(4), repeat=3):
                # R_ab a d = (h_ad,ba + h_ba,ad - h_aa,bd - h_bd,aa)/2.
                terms = ((a, d, b, a, 1), (b, a, a, d, 1),
                         (a, a, b, d, -1), (b, d, a, a, -1))
                for hp, hq, u, v, sign in terms:
                    if (min(hp, hq), max(hp, hq)) != (p, q):
                        continue
                    gamma = list(nu)
                    gamma[u] -= 1
                    gamma[v] -= 1
                    if min(gamma) < 0:
                        continue
                    key = (loc[tuple(gamma)], b, d)
                    ric[key] = ric.get(key, 0) + eps[a] * sign * amplitude
            scalar = [sum(eps[b] * ric.get((k, b, b), 0) for b in range(4))
                      for k in range(size)]
            S = {}
            for k, a, b in product(range(size), range(4), range(4)):
                value = ric.get((k, a, b), 0)
                if a == b:
                    value -= scalar[k] * eps[a] * sp.Rational(1, 4)
                if value:
                    S[16 * k + 4 * a + b] = value
            recovered = [sum(coef * S.get(col, 0) for col, coef in row.items())
                         for row in rows]
            assert recovered == scalar
            metric_symbols += 1
    assert metric_symbols == 10 * comb(j + 5, 3)
    return {
        "j": j, "ambient_H_shape": [size, 16 * size],
        "H_rows_have_disjoint_column_support": True,
        "H_spectral_norm_squared": str(max_row_square),
        "all_homogeneous_metric_symbols_tested": metric_symbols,
        "symmetrized_bianchi_factor_four_verified": True,
    }


def algebraic_and_null_check():
    eps = (-1, 1, 1, 1)
    pairs = list(combinations(range(4), 2))
    loc = {p: k for k, p in enumerate(pairs)}
    slots = list(combinations_with_replacement(range(6), 2))
    dependent = (loc[(0, 3)], loc[(1, 2)])
    bases = []
    for slot in slots:
        if slot == dependent:
            continue
        M = sp.zeros(6)
        M[slot[0], slot[1]] = M[slot[1], slot[0]] = 1
        M[dependent[0], dependent[1]] = M[dependent[1], dependent[0]] = (
            -M[loc[(0, 1)], loc[(2, 3)]] + M[loc[(0, 2)], loc[(1, 3)]])
        assert (M[loc[(0, 1)], loc[(2, 3)]] -
                M[loc[(0, 2)], loc[(1, 3)]] +
                M[loc[(0, 3)], loc[(1, 2)]]) == 0
        bases.append(M)
    assert len(bases) == 20
    G = sp.diag(*[eps[a] * eps[b] for a, b in pairs])
    scalar = lambda M: 2 * sum(eps[a] * eps[b] * M[k, k]
                              for k, (a, b) in enumerate(pairs))
    frobenius_inner = lambda M, N: 4 * sum(M[a, b] * N[a, b]
                                         for a, b in product(range(6), repeat=2))
    assert scalar(G) == 12
    assert frobenius_inner(G, G) == 24
    Q = [M - scalar(M) * G / 12 for M in bases]
    assert all(scalar(M) == 0 and frobenius_inner(M, G) == 0 for M in Q)
    assert sp.Matrix.hstack(*[M.reshape(36, 1) for M in Q]).rank() == 19

    raw = sorted(v for v in product((-1, 0, 1), repeat=3)
                 if sum(a * a for a in v) == 2)
    chosen = [raw[k - 1] for k in (2, 3, 4, 5, 6, 8, 9, 10, 12)]
    root2 = sp.sqrt(2)
    entries = []
    for v in chosen:
        n = sp.Matrix(v) / root2
        # These nine rays never meet +/-e3, so this calibrated screen is defined.
        cross = sp.Matrix([0, 0, 1]).cross(n)
        s1 = sp.simplify(cross / sp.sqrt(cross.dot(cross)))
        s2 = sp.simplify(n.cross(s1))
        k = sp.Matrix([1, *n])
        screen = [sp.Matrix([0, *s1]), sp.Matrix([0, *s2])]
        bivectors = [sp.Matrix([s[a] * k[b] - s[b] * k[a] for a, b in pairs])
                     for s in screen]
        for A, B in ((0, 0), (1, 1), (0, 1)):
            entries.append([sp.simplify((bivectors[A].T * M * bivectors[B])[0])
                            for M in bases])
            assert sp.simplify((bivectors[A].T * G * bivectors[B])[0]) == 0
    A = sp.Matrix(entries)
    field = sp.QQ.algebraic_field(root2)
    rank = DomainMatrix.from_Matrix(A).convert_to(field).rank()
    assert A.shape == (27, 20) and rank == 19
    return {
        "algebraic_curvature_basis_dimension": 20,
        "scalar_free_span_dimension": 19,
        "G_Frobenius_norm_squared": 24,
        "scalar_curvature_of_G": 12,
        "scalar_free_curvature_is_Frobenius_orthogonal_to_G": True,
        "direct_nine_ray_curvature_contraction_shape": [27, 20],
        "direct_nine_ray_curvature_contraction_rank": rank,
        "constant_curvature_direction_annihilated": True,
        "screen_convention": "s1=(e3 cross n)/|e3 cross n|; s2=n cross s1",
        "integer_directions_before_division_by_sqrt_two": chosen,
        "A0_smallest_singular_value": "not numerically estimated or certified",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()
    if args.output_file.exists():
        raise FileExistsError(args.output_file)
    result = {
        "status": "PASS",
        "outcome": "implementation and finite assertions verified in the stated range",
        "orders": [1, 2, 3, 4],
        "arithmetic": "exact rational arithmetic; Q(sqrt(2)) for direct null contractions",
        "norms": "one derivative multi-index component without multinomial weights; ordinary Euclidean Frobenius in curvature slots",
        "non_claims": [
            "Finite checks do not prove the all-order formulas; the manuscript supplies their proofs.",
            "No exact spectral norm of C_j or the projected full inverse is claimed.",
            "No observational noise data, empirical observations, or random samples are used.",
            "No uniform stability of differentiation of measured Jacobi profiles is asserted."
        ],
        "software": {"python": platform.python_version(), "sympy": sp.__version__},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "temporal_maps": [temporal_check(j) for j in range(1, 5)],
        "bianchi_maps": [bianchi_check(j) for j in range(1, 5)],
        "algebraic_curvature_and_nine_ray_design": algebraic_and_null_check(),
        "uniform_recomposition_spectral_bound_squared": "131/3",
    }
    args.output_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "orders": result["orders"],
                      "output_file": str(args.output_file)}, indent=2))


if __name__ == "__main__":
    main()
