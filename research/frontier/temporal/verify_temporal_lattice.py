#!/usr/bin/env python3
"""Exact finite checks for the parameterized timelike simplex lattice.

No numerical eigenvalues, floating arithmetic, random sampling, or extrapolation.
The universal theorem is proved in the EN/ES modules, independently of this run.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from functools import reduce
from hashlib import sha256
from itertools import product
from math import comb, factorial
from operator import mul
from pathlib import Path
import json

import sympy as sp


J_VALUES = tuple(range(1, 7))
RHOS = (Fraction(1, 2), Fraction(3, 4), Fraction(1, 1))
ROUNDINGS = {Fraction(1, 2): "19.0267", Fraction(3, 4): "12.8419", Fraction(1): "9.7915"}


def prod(items):
    return reduce(mul, items, sp.Integer(1))


def indices(j):
    # All and only the stated integer simplex; total degree, then lexicographic.
    return tuple(sorted((a for a in product(range(j + 1), repeat=3) if sum(a) <= j),
                        key=lambda a: (sum(a), a)))


def rat(q):
    return sp.Rational(q.numerator, q.denominator) if isinstance(q, Fraction) else sp.Rational(q)


def digest_matrix(matrix):
    payload = "\n".join(",".join(str(matrix[r, c]) for c in range(matrix.cols))
                        for r in range(matrix.rows)).encode("ascii")
    return sha256(payload).hexdigest()


def unsigned_stirling(maximum):
    c = [[0] * (maximum + 1) for _ in range(maximum + 1)]
    c[0][0] = 1
    for n in range(1, maximum + 1):
        for r in range(1, n + 1):
            c[n][r] = c[n - 1][r - 1] + (n - 1) * c[n - 1][r]
    return c


def logarithm_interval(u, terms=40):
    """Rigorous rational enclosure of log(1+u), u>0, by atanh series."""
    assert u > 0
    z = u / (2 + u)
    lower = sum((2 * z ** (2 * k + 1) / (2 * k + 1) for k in range(terms)), Fraction(0))
    remainder = 2 * z ** (2 * terms + 1) / ((2 * terms + 1) * (1 - z * z))
    return lower, lower + remainder


def exponential_interval(x, terms=64):
    """Rigorous positive Taylor bounds: sum through degree terms."""
    assert 0 < x < terms + 2
    term = Fraction(1)
    lower = term
    for k in range(1, terms + 1):
        term *= x / k
        lower += term
    first_omitted = term * x / (terms + 1)
    return lower, lower + first_omitted / (1 - x / (terms + 2))


def root_sign(u, a_squared):
    log_lower, log_upper = logarithm_interval(u)
    rational = u / (1 + a_squared * u * u)
    if rational > log_upper:
        return 1
    if rational < log_lower:
        return -1
    raise ArithmeticError("Insufficient exact interval separation at root test")


def certify_rate(rho):
    a_squared = 3 / (rho * rho)
    lo, hi = Fraction(1, 10**6), Fraction(1)
    assert root_sign(lo, a_squared) == 1
    assert root_sign(hi, a_squared) == -1
    for _ in range(48):
        midpoint = (lo + hi) / 2
        if root_sign(midpoint, a_squared) > 0:
            lo = midpoint
        else:
            hi = midpoint
    assert root_sign(lo, a_squared) == 1
    assert root_sign(hi, a_squared) == -1

    # H(u)=(1+1/u)log(1+u) is increasing: H'=(u-log(1+u))/u^2>0.
    log_lo, _ = logarithm_interval(lo)
    _, log_hi = logarithm_interval(hi)
    h_lo = (1 + 1 / lo) * log_lo
    h_hi = (1 + 1 / hi) * log_hi
    exp_lo, _ = exponential_interval(2 * h_lo)
    _, exp_hi = exponential_interval(2 * h_hi)
    lambda_squared_lo = 4 * a_squared * exp_lo / (1 + a_squared * hi * hi)
    lambda_squared_hi = 4 * a_squared * exp_hi / (1 + a_squared * lo * lo)

    rounded = ROUNDINGS[rho]
    value = Fraction(rounded)
    radius = Fraction(1, 20000)
    assert (value - radius) ** 2 < lambda_squared_lo
    assert lambda_squared_hi < (value + radius) ** 2
    return {
        "rho": str(rho),
        "A_squared": str(a_squared),
        "u_bracket": [str(lo), str(hi)],
        "endpoint_signs_of_u_over_1_plus_A2u2_minus_log1p": [1, -1],
        "bisection_steps": 48,
        "log_terms": 40,
        "exp_degree": 64,
        "lambda_rounded_four_decimals": rounded,
        "certified_rounding_interval": [str(value - radius), str(value + radius)],
        "exact_squared_interval_comparison_passed": True,
    }


def check_case(j, rho, c):
    ix = indices(j)
    d = comb(j + 3, 3)
    assert len(ix) == d and len(set(ix)) == d
    h = rat(rho) / (j + 1)
    weights = [sp.Integer(factorial(j)) / (factorial(j - sum(g)) * prod(factorial(v) for v in g)) for g in ix]
    assert sum(weights) == 4**j

    # Build K directly from products defining the Newton polynomials.
    # No Stirling-number library is used to construct the inverse.
    z = sp.Symbol("z")
    newton_coeffs = []
    for b in range(j + 1):
        p = sp.Poly(prod(z / h - q for q in range(b)) / factorial(b), z)
        newton_coeffs.append([p.nth(r) for r in range(j + 1)])
    K = sp.Matrix([[prod(newton_coeffs[b[a]][g[a]] for a in range(3)) / weights[r]
                    for b in ix] for r, g in enumerate(ix)])
    V = sp.Matrix([[prod(comb(a[k], b[k]) if a[k] >= b[k] else 0 for k in range(3))
                    for b in ix] for a in ix])
    Vinv = sp.Matrix([[(-1) ** (sum(b) - sum(a)) * prod(comb(b[k], a[k]) for k in range(3))
                      if all(a[k] <= b[k] for k in range(3)) else 0
                      for a in ix] for b in ix])
    assert V * Vinv == sp.eye(d)
    B = K * Vinv

    # Independent evaluation in monomials with the tensor multiplicities.
    E = sp.Matrix([[weights[k] * prod((h * a[m]) ** g[m] for m in range(3))
                    for k, g in enumerate(ix)] for a in ix])
    assert E * B == sp.eye(d)
    assert B * E == sp.eye(d)

    row_sums = [h ** (-r) / comb(j, r) * sum(sp.Rational(2**s * c[s][r], factorial(s)) for s in range(r, j + 1))
                for r in range(j + 1)]
    for gi, g in enumerate(ix):
        assert sum(abs(B[gi, ai]) for ai in range(d)) == row_sums[sum(g)]
        for ai, a in enumerate(ix):
            assert B[gi, ai] * (-1) ** (sum(g) + sum(a)) >= 0

    q = sp.Matrix([(-1) ** sum(a) for a in ix])
    expected_image = sp.Matrix([(-1) ** sum(g) * row_sums[sum(g)] for g in ix])
    assert B * q == expected_image
    S2 = sum(comb(j, r) * 3**r * row_sums[r] ** 2 for r in range(j + 1))
    assert S2 == sum(weights[k] * expected_image[k] ** 2 for k in range(d))
    frobenius_squared = sum(weights[k] * sum(B[k, ai] ** 2 for ai in range(d)) for k in range(d))
    assert frobenius_squared <= S2

    x = sp.symbols("x0:4")
    P = sp.Poly(sum(sp.Rational(2**s, factorial(s)) * x[0] ** (j - s)
                    * prod((x[1] + x[2] + x[3]) / h + q * x[0] for q in range(s))
                    for s in range(j + 1)), *x)
    for k, g in enumerate(ix):
        mu = (j - sum(g), *g)
        assert P.coeff_monomial(prod(x[a] ** mu[a] for a in range(4))) == weights[k] * row_sums[sum(g)]

    margins = [1 - h * h * sum(v * v for v in a) for a in ix]
    exact_minimum = 1 - rat(rho) ** 2 * j * j / (j + 1) ** 2
    assert all(value > 0 for value in margins)
    assert min(margins) == exact_minimum
    assert sum(B[k, 0] ** 2 * weights[k] for k in range(d)) > 1
    if j == 1:
        assert row_sums == [1, 4 / rat(rho)]
        assert S2 == 1 + 48 / rat(rho) ** 2
    return B, {
        "j": j, "rho": str(rho), "nodes": d,
        "matrix_entries": d * d,
        "minimum_squared_timelike_normalization": str(exact_minimum),
        "S_squared": str(S2),
        "weighted_frobenius_squared": str(frobenius_squared),
        "evaluation_matrix_sha256": digest_matrix(E),
        "tensor_inverse_sha256": digest_matrix(B),
        "all_exact_checks_passed": True,
    }


def symbolic_checks():
    a, u = sp.symbols("a u", positive=True)
    f = u / (1 + a**2 * u**2) - sp.log(1 + u)
    claimed_derivative = u * (1 - 3*a**2*u - a**2*u**2 - a**4*u**3) / ((1 + a**2*u**2)**2 * (1+u))
    assert sp.simplify(sp.diff(f, u) - claimed_derivative) == 0
    F = sp.log(a) - sp.log(1 + a*a*u*u)/2 + (1+u)*sp.log(1+u)/u - 1
    assert sp.simplify(sp.diff(F, u) - f/u**2) == 0
    return {"critical_point_derivative": True, "F_derivative_equals_f_over_u_squared": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    c = unsigned_stirling(max(J_VALUES))
    cases = []
    scalings = []
    for j in J_VALUES:
        matrices = {}
        for rho in RHOS:
            matrices[rho], evidence = check_case(j, rho, c)
            cases.append(evidence)
        ix = indices(j)
        for r1, r2 in ((RHOS[0], RHOS[1]), (RHOS[0], RHOS[2]), (RHOS[1], RHOS[2])):
            D = sp.diag(*(rat(r1 / r2) ** sum(g) for g in ix))
            assert matrices[r2] == D * matrices[r1]
            scalings.append({"j": j, "rho_pair": [str(r1), str(r2)], "identity_passed": True})
    assert len(cases) == len(J_VALUES) * len(RHOS) == 18
    assert sum(case["nodes"] for case in cases) == 627
    assert sum(case["matrix_entries"] for case in cases) == 35799
    result = {
        "outcome": "implementation and finite assertions verified in the stated range",
        "arithmetic": "exact rational arithmetic and exact polynomial algebra",
        "coverage": {"j_values": list(J_VALUES), "rho_values": [str(r) for r in RHOS],
                     "cases": 18, "nodes_counted_with_parameter_multiplicity": 627,
                     "entries_counted_with_parameter_multiplicity": 35799,
                     "sampling": False, "skipped_cases": []},
        "case_checks": cases,
        "scaling_checks": scalings,
        "symbolic_checks": symbolic_checks(),
        "certified_rate_roundings": [certify_rate(rho) for rho in RHOS],
        "non_claims": ["No finite sweep proves the all-order theorem.",
                       "No optimality among arbitrary acquisition designs or all left inverses is tested.",
                       "The sharp rate uses rescaled data, not a raw unit-vector noise norm."],
    }
    path = Path(args.result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Passed 18 exact matrix cases, 627 nodes, 35799 matrix entries, 18 scaling identities.")
    print("Certified four-decimal rates: " + ", ".join(ROUNDINGS[r] for r in RHOS))


if __name__ == "__main__":
    main()
