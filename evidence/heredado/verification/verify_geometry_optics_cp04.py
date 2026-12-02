#!/usr/bin/env python3
"""Reproduce the 22 exact CP04 geometry, optics and redshift checks.

These are the two eleven-check calculations executed during manuscript
integration, preserved together without adding assertions.  Formal matrices,
rational parameters and prescribed analytic profiles are mathematical inputs;
they are not synthetic observations.  The checks support the written proofs
within their stated scope and do not certify a universal theorem by sampling.

Requires SymPy.  Run from any working directory:
    python verify_geometry_optics_cp04.py

The deterministic JSON result is written beside this script.
"""

import hashlib
import json
from pathlib import Path

import sympy as s


def check_geometry_and_optics():
    """The original generic-matrix coefficient and rational-rank calculation."""
    T = []
    for j in range(5):
        a, b, c = s.symbols(f"a{j} b{j} c{j}")
        T.append(s.Matrix([[a, b], [b, c]]))
    B = {0: s.zeros(2), 1: s.eye(2)}
    for j in range(6):
        B[j + 2] = -sum(
            (T[m] / s.factorial(m) * B[j - m]
             for m in range(min(4, j) + 1)),
            s.zeros(2),
        ) / ((j + 2) * (j + 1))
    X = {j: B[j + 1] for j in range(2, 7)}
    coefs = {}
    for n in range(2, 7):
        log = X[n]
        log -= sum(
            (X[i] * X[n - i] / 2
             for i in range(2, n - 1) if n - i in X),
            s.zeros(2),
        )
        log += sum(
            (X[i] * X[j] * X[n - i - j] / 3
             for i in range(2, n) for j in range(2, n)
             if n - i - j in X),
            s.zeros(2),
        )
        coefs[n] = s.expand(-s.trace(log) / 2)
    expected = {
        2: s.trace(T[0]) / 12,
        3: s.trace(T[1]) / 24,
        4: s.trace(T[0] ** 2) / 360 + s.trace(T[2]) / 80,
        5: s.trace(T[0] * T[1]) / 360 + s.trace(T[3]) / 360,
        6: (s.trace(T[0] ** 3) / 5670
            + s.trace(T[0] * T[2]) / 1260
            + s.trace(T[1] ** 2) / 1344
            + s.trace(T[4]) / 2016),
    }
    checks = {
        f"a{n}": s.simplify(coefs[n] - expected[n]) == 0
        for n in coefs
    }

    # Construct the general twenty-dimensional algebraic curvature space.
    C = s.zeros(6)
    symbols = []
    for i in range(6):
        for j in range(i, 6):
            if (i, j) == (2, 5):
                continue
            a = s.Symbol(f"c{i}{j}")
            symbols.append(a)
            C[i, j] = C[j, i] = a
    C[2, 5] = C[5, 2] = -C[0, 3] - C[1, 4]
    b = s.Rational(1, 2)
    E = [s.eye(6)[:, i] for i in range(6)]
    P = [
        E[4], E[5], E[5] + b * E[1], -E[4] + b * E[2],
        b * E[0] - b * b * E[2] - b * E[3] - E[5],
    ]

    def rank(ps):
        return s.Matrix.vstack(*[C * p for p in ps]).jacobian(symbols).rank()

    checks["curvature_dimension_20"] = len(symbols) == 20
    checks["one_frame_rank14"] = rank(E[3:]) == 14
    checks["two_frames_rank19"] = rank(E[1:]) == 19
    checks["first_four_rank18"] = rank(P[:4]) == 18
    checks["five_rank20"] = rank(P) == 20
    w = E[0] + E[3]
    checks["annihilator_exact"] = all((w.T * p)[0] == 0 for p in P)
    return {
        "checks": checks,
        "all_pass": all(checks.values()),
        "scope": (
            "Exact symbolic coefficients for arbitrary symmetric T derivatives "
            "through order four; finite exact rank at beta=1/2, while the "
            "all-beta result is analytic."
        ),
    }


def check_redshift_channels():
    """The original exact inherited-profile and stability-Jacobian calculation."""
    S = s
    x, t, r = S.symbols("x t r", positive=True)

    def D(f):
        return S.diff(f, x) * (-1 / (3 * x ** 4))

    q = x ** 4 * (x + t * (1 - x))
    h = (5 - t) / 6
    C = (6 - 2 * t) / 9
    q1, q2, q3 = D(q), D(D(q)), D(D(D(q)))
    w = (h + q1 / 2) / t
    R = (C - S.Rational(2, 3) + h * q1 / 2 + q1 ** 2 / 4
         - (q + r) * q2 / 4) / t ** 2
    T = (q1 ** 3 - 2 * q * q1 * q2 + (q + r) ** 2 * q3
         + 4 * (q2.subs(x, 1) - h * h) * q1
         + 4 * h * q2.subs(x, 1) - 4 * q3.subs(x, 1)) / (8 * t ** 3)
    a = -5 * (1 - x) ** 3 / (9 * x ** 3)
    b = -(1 - x) * (9 - 7 * x) / (27 * x ** 2)
    c = 7 * (1 - x) * (7 * x - 5) / (9 * x)
    rstar = x ** 5 * (7 * x - 6)
    checks = {
        "w_A": S.factor(w - S.Rational(2, 3) * (1 - 1 / x)) == 0,
        "R_A_full": S.factor(
            R - 5 * (1 - x) ** 2 / (9 * x ** 2)
            - (r - rstar) / (9 * t * x ** 6)
        ) == 0,
        "T_A": S.factor(T.subs(r, rstar) - (a + b / t + c / t ** 2)) == 0,
        "T14": S.simplify(T.subs({
            x: S.Rational(9, 10), r: S.Rational(177147, 10 ** 6), t: 14,
        }) + S.Rational(281, 262440)) == 0,
        "T26": S.simplify(T.subs({
            x: S.Rational(9, 10), r: S.Rational(177147, 10 ** 6), t: 26,
        }) + S.Rational(281, 262440)) == 0,
    }
    A = x * x * (3 - 2 * x)
    B = 3 * x * x * (1 - x)
    rho = S.Rational(4, 3) / x ** 10
    checks["A_ode"] = S.factor(D(D(A)) + rho * A / 2) == 0
    checks["B_ode"] = S.factor(D(D(B)) + rho * B / 2) == 0
    checks["wronskian"] = S.factor(A * D(B) - D(A) * B - 1) == 0
    c1 = -2 * D(A) * B
    c2 = B * D(B)
    x1, x2 = S.symbols("x1 x2")
    Delta = c1.subs(x, x1) * c2.subs(x, x2) - c2.subs(x, x1) * c1.subs(x, x2)
    checks["Delta"] = S.factor(
        Delta - 36 * (1 - x1) * (1 - x2) * (x2 - x1) / (x1 * x2)
    ) == 0

    # Differentiate the explicit forward map at the exact source base.
    h, C, ell, Z = S.symbols("h C ell Z")
    q = A * A - 2 * h * A * B + C * B * B
    p = h + D(q) / 2
    N = p * p - h * p + C - S.Rational(2, 3) - (q + Z ** (-2)) * D(D(q)) / 4
    F = S.Matrix([
        (p / ell).subs(x, S.Rational(9, 10)),
        (p / ell).subs(x, S.Rational(4, 5)),
        (N / ell ** 2).subs({x: S.Rational(4, 5), Z: 1}),
    ])
    J = F.jacobian([h, C, ell]).subs({
        h: S.Rational(2, 3), C: S.Rational(4, 9), ell: 1,
    })
    checks["J_det"] = J.det() == S.Rational(5891, 122880)
    checks["J_norm"] = max(
        sum(abs(v) for v in J.inv().row(i)) for i in range(3)
    ) == S.Rational(401622, 5891)
    return {
        "checks": checks,
        "all_pass": all(checks.values()),
        "scope": (
            "Exact rational symbolic identities in the specified inherited "
            "profile; no empirical data."
        ),
    }


def main():
    script = Path(__file__).resolve()
    groups = {
        "geometry_and_optics": check_geometry_and_optics(),
        "redshift_channels": check_redshift_channels(),
    }
    result = {
        "script": script.name,
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "sympy_version": s.__version__,
        "check_count": sum(len(group["checks"]) for group in groups.values()),
        "groups": groups,
        "all_pass": all(group["all_pass"] for group in groups.values()),
    }
    output = script.with_name("geometry_optics_cp04_results.json")
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
