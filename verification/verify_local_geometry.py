#!/usr/bin/env python3
"""Exact finite audits for the local directional curvature-jet construction.

No sampled or synthetic observations are used. Polynomial identities are
checked over Q; Chebyshev checks use cyclotomic quotient rings over Q.
The general proofs are in local_geometry_EN.tex / local_geometry_ES.tex.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import comb, factorial
from pathlib import Path
import argparse
import json
import time

import sympy as sp

ROOT = Path(__file__).resolve().parent
SIG = (-1, 1, 1, 1)
ZERO = (0, 0, 0, 0)
Poly = dict[tuple[int, int, int, int], F]


def add(*terms: Poly) -> Poly:
    out: Poly = {}
    for p in terms:
        for mu, c in p.items():
            out[mu] = out.get(mu, F(0)) + c
    return {mu: c for mu, c in out.items() if c}


def scale(p: Poly, c) -> Poly:
    c = F(c)
    return {mu: c * x for mu, x in p.items() if c * x}


def derivative(p: Poly, a: int) -> Poly:
    out: Poly = {}
    for mu, c in p.items():
        if mu[a]:
            nu = list(mu)
            nu[a] -= 1
            out[tuple(nu)] = c * mu[a]
    return out


def times_coordinate(p: Poly, a: int) -> Poly:
    out: Poly = {}
    for mu, c in p.items():
        nu = list(mu)
        nu[a] += 1
        out[tuple(nu)] = c
    return out


def restrict(p: Poly) -> Poly:
    """Set X0=1, retaining four-entry exponent tuples for convenience."""
    out: Poly = {}
    for mu, c in p.items():
        nu = (0,) + mu[1:]
        out[nu] = out.get(nu, F(0)) + c
    return {mu: c for mu, c in out.items() if c}


def homogeneous_indices(degree: int):
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            for c in range(degree + 1 - a - b):
                yield (a, b, c, degree - a - b - c)


def curvature_of_metric_monomial(u: int, v: int, mu, coefficient=F(1)):
    h = {(u, v): {mu: F(coefficient)}, (v, u): {mu: F(coefficient)}}
    second = {}
    for pair, p in h.items():
        for a, b in product(range(4), repeat=2):
            second[pair + (a, b)] = derivative(derivative(p, a), b)

    def hh(u_, v_, a_, b_):
        return second.get((u_, v_, a_, b_), {})

    R = {}
    for a, b, c, d in product(range(4), repeat=4):
        p = scale(add(hh(a, d, b, c), hh(b, c, a, d),
                      scale(hh(b, d, a, c), -1),
                      scale(hh(a, c, b, d), -1)), F(1, 2))
        if p:
            R[(a, b, c, d)] = p
    return R


def ricci_scalar_stf(R):
    ric = {}
    for a, b in product(range(4), repeat=2):
        ric[(a, b)] = add(*(scale(R.get((c, a, c, b), {}), SIG[c])
                           for c in range(4)))
    scalar = add(*(scale(ric[(a, a)], SIG[a]) for a in range(4)))
    S = {key: (add(p, scale(scalar, -F(SIG[key[0]], 4)))
               if key[0] == key[1] else p) for key, p in ric.items()}
    return ric, scalar, S


def euler_bianchi(S, j):
    return scale(add(*(scale(times_coordinate(derivative(S[(a, b)], a), b),
                              SIG[a])
                       for a, b in product(range(4), repeat=2))), F(4, j))


def local_euler_bianchi(S, j):
    ss = {key: restrict(p) for key, p in S.items()}

    def v_times(p, b):
        return p if b == 0 else times_coordinate(p, b)

    value = scale(add(*(v_times(ss[(0, b)], b) for b in range(4))), -4)
    deriv = add(*(v_times(add(derivative(ss[(i, b)], i),
                              times_coordinate(derivative(ss[(0, b)], i), i)), b)
                  for i in range(1, 4) for b in range(4)))
    return add(value, scale(deriv, F(4, j)))


def verify_metric_basis(max_j=3):
    rows = []
    total_identities = 0
    for j in range(1, max_j + 1):
        metric_basis = 0
        nonzero_curvatures = 0
        for mu in homogeneous_indices(j + 2):
            for u in range(4):
                for v in range(u, 4):
                    metric_basis += 1
                    R = curvature_of_metric_monomial(u, v, mu)
                    nonzero_curvatures += bool(R)
                    _, scalar, S = ricci_scalar_stf(R)
                    for b in range(4):
                        rhs = scale(add(*(scale(derivative(S[(a, b)], a), SIG[a])
                                          for a in range(4))), 4)
                        assert derivative(scalar, b) == rhs, (j, mu, u, v, b)
                        total_identities += 1
                    assert scalar == euler_bianchi(S, j), (j, mu, u, v, "Euler")
                    assert restrict(scalar) == local_euler_bianchi(S, j), (
                        j, mu, u, v, "local")
                    total_identities += 2
        assert metric_basis == 10 * comb(j + 5, 3)
        rows.append({"j": j, "metric_monomials": metric_basis,
                     "nonzero_linearized_curvature_monomials": nonzero_curvatures,
                     "identities_per_monomial": 6, "passed": True})
    return {"orders": rows, "exact_polynomial_identities": total_identities}


def verify_chebyshev(max_j=7):
    """Exact DCT orthogonality using t=exp(i*pi/(2n)), Phi_{4n}(t)=0."""
    t = sp.Symbol("t")
    rows = []
    total = 0
    for j in range(1, max_j + 1):
        n = j + 1
        phi = sp.Poly(sp.cyclotomic_poly(4 * n, t), t, domain=sp.QQ)

        def red(p):
            return sp.Poly(p, t, domain=sp.QQ).rem(phi)

        vals = []
        for nu in range(n):
            line = []
            for r in range(n):
                power = (r * (2 * nu + 1)) % (4 * n)
                opposite = (-power) % (4 * n)
                line.append(red((t ** power + t ** opposite) / 2))
            vals.append(line)
        checks = 0
        for r, s in product(range(n), repeat=2):
            gram = red(sum((vals[nu][r] * vals[nu][s]).as_expr()
                           for nu in range(n)) / n)
            expected = 0 if r != s else (1 if r == 0 else sp.Rational(1, 2))
            assert gram == red(expected), (j, r, s, gram, expected)
            checks += 1
        rows.append({"j": j, "n": n, "cyclotomic_order": 4 * n,
                     "exact_gram_entries": checks, "passed": True})
        total += checks
    return {"orders": rows, "exact_gram_entries": total,
            "interpretation": "Tensor product exactness follows by the proved product rule."}


def verify_minimax_witness(max_j=8):
    rows = []
    expected = {(0, 2, 0, 2): F(1, 2), (2, 0, 0, 2): -F(1, 2),
                (0, 2, 2, 0): -F(1, 2), (2, 0, 2, 0): F(1, 2)}
    for j in range(1, max_j + 1):
        R = curvature_of_metric_monomial(
            2, 2, (j + 2, 0, 0, 0), -F(1, factorial(j + 2)))
        # R_lin(h)(X) is homogeneous of degree j. Contracting the actual
        # jth derivative at 0 against X^j multiplies it by j!.
        C = {key: scale(value, factorial(j)) for key, value in R.items()}
        assert C == {key: {(j, 0, 0, 0): value} for key, value in expected.items()}
        assert sum(v * v for v in expected.values()) == 1
        rows.append({"j": j, "C0202": "1/2", "ordered_Frobenius_squared": "1",
                     "normalized_full_screen_bound": "1/2", "passed": True})
    return rows


def verify_noisy_incompatibility():
    """Algebraic scalar-free Q=X0*X1*Q0, Ric(Q0)=diag(1,1,0,0)."""
    S0 = {(0, 0): F(1), (1, 1): F(1)}
    Q0 = {}
    for a, b, c, d in product(range(4), repeat=4):
        g = lambda x, y: F(SIG[x]) if x == y else F(0)
        value = (g(a, c) * S0.get((b, d), 0)
                 - g(a, d) * S0.get((b, c), 0)
                 - g(b, c) * S0.get((a, d), 0)
                 + g(b, d) * S0.get((a, c), 0)) / 2
        if value:
            Q0[(a, b, c, d)] = value
    Q = {key: {(1, 1, 0, 0): value} for key, value in Q0.items()}
    _, scalar, S = ricci_scalar_stf(Q)
    assert not scalar
    assert S[(0, 0)] == {(1, 1, 0, 0): F(1)}
    assert S[(1, 1)] == {(1, 1, 0, 0): F(1)}
    assert not euler_bianchi(S, 2)
    assert not local_euler_bianchi(S, 2)
    rhs = [scale(add(*(scale(derivative(S[(a, b)], a), SIG[a])
                       for a in range(4))), 4) for b in range(4)]
    assert rhs == [{(0, 1, 0, 0): F(-4)}, {(1, 0, 0, 0): F(4)}, {}, {}]
    return {"j": 2, "scalar_completion": "0",
            "required_scalar_gradient": ["-4 X1", "4 X0", "0", "0"],
            "actual_scalar_gradient": ["0", "0", "0", "0"],
            "violates_differential_contracted_Bianchi": True,
            "pointwise_algebraic_curvature": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT,
                        help="Directory for verification.json (default: script directory)")
    args = parser.parse_args()
    start = time.monotonic()
    report = {
        "arithmetic": "Exact rational polynomial algebra and cyclotomic quotient rings over Q",
        "observations_used": "None; these are algebraic identity checks, not empirical or simulated data.",
        "metric_basis": verify_metric_basis(),
        "chebyshev": verify_chebyshev(),
        "minimax_witness": verify_minimax_witness(),
        "noisy_compatibility_counterexample": verify_noisy_incompatibility(),
        "general_status": "General theorems are proved analytically in the EN/ES modules; finite checks audit implementation and signs.",
    }
    report["elapsed_seconds"] = round(time.monotonic() - start, 3)
    report["all_assertions_passed"] = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "verification.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(out), "all_assertions_passed": True,
                      "metric_identities": report["metric_basis"]["exact_polynomial_identities"],
                      "chebyshev_gram_entries": report["chebyshev"]["exact_gram_entries"],
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
