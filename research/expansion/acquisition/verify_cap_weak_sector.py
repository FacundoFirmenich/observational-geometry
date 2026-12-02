#!/usr/bin/env python3
"""Finite implementation audit of the explicitly derived pi/6 asymptotic.

The universal result is proved in cap_weak_modes_EN.tex. This program checks
the exact two-term coefficient identity and finite exact/numerical benchmarks.
It is not a proof of an asymptotic bound or a source of empirical observations.
"""
import json
import platform
from pathlib import Path

import mpmath as mp
import sympy as sp


OUT = Path("verification_cap_002/result.json")
EXACT_DEGREES = [1, 7, 13, 19, 25, 31]
ASYMPTOTIC_DEGREES = [61, 121, 301, 601, 1201]


def legendre_pair(n, x):
    p0, p1 = mp.mpf(1), x
    if n == 1:
        return p0, p1
    for k in range(1, n):
        p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
    return p0, p1


def multiplier(n, dps):
    with mp.workdps(dps):
        x = mp.sqrt(3) / 2
        prev, cur = legendre_pair(n, x)
        # 2 pi sin(theta)^2 P'_n(cos(theta))
        value = 2 * mp.pi * n * (prev - x * cur)
        return +value


def main():
    theta, phi = sp.symbols("theta phi", real=True)
    psi = phi - sp.pi / 2
    # DLMF 18.15.2, m=1, alpha=beta=1, not differentiation of a remainder.
    raw_f1 = -sp.Rational(3, 4) * (
        sp.cos(psi + theta / 2) / sp.cos(theta / 2)
        + sp.sin(psi + theta / 2) / sp.sin(theta / 2)
    )
    expected_f1 = -sp.Rational(3, 2) * (
        sp.sin(phi) - sp.cot(theta) * sp.cos(phi)
    )
    coefficient_residual = sp.trigsimp(sp.expand_trig(raw_f1 - expected_f1))
    half_angle_tangent = sp.symbols("half_angle_tangent", real=True)
    coefficient_residual = sp.cancel(coefficient_residual.subs({
        sp.tan(theta): 2 * half_angle_tangent / (1 - half_angle_tangent ** 2),
        sp.tan(theta / 2): half_angle_tangent,
    }))
    assert coefficient_residual == 0

    x = sp.symbols("x")
    exact_rows = []
    with mp.workdps(90):
        for n in EXACT_DEGREES:
            # n odd, so P'_n(sqrt(3)/2) is rational.
            derivative = sp.diff(sp.legendre(n, x), x)
            lambda_over_pi = sp.simplify(
                sp.Rational(1, 2) * derivative.subs(x, sp.sqrt(3) / 2)
            )
            assert lambda_over_pi.is_Rational
            assert sp.sign(lambda_over_pi) == (-1) ** ((n - 1) // 6)
            exact_as_mp = mp.mpf(str(sp.N(lambda_over_pi * sp.pi, 90)))
            numerical = multiplier(n, 90)
            rel = abs((numerical - exact_as_mp) / exact_as_mp)
            assert rel < mp.mpf("1e-80")
            exact_rows.append({
                "degree": n,
                "lambda_over_pi_exact": str(lambda_over_pi),
                "relative_error_recurrence_vs_exact": mp.nstr(rel, 12),
            })

    approximate_rows = []
    with mp.workdps(120):
        expected_constant = 3 * mp.sqrt(3 * mp.pi) / 4
        for n in ASYMPTOTIC_DEGREES:
            low = multiplier(n, 80)
            high = multiplier(n, 120)
            agreement = abs((high - low) / high)
            assert agreement < mp.mpf("1e-70")
            q = (n - 1) // 6
            ratio = (-1) ** q * high * mp.sqrt(n) / expected_constant
            assert abs(ratio - 1) < mp.mpf("0.02")
            prefactor = (
                mp.power(2, 2 * n + mp.mpf("2.5")) * (n + 1)
                * mp.beta(n + 1, n + 1) / mp.sqrt(2)
            )
            bracket = mp.mpf(3) * mp.sqrt(3) * ((-1) ** q) / (8 * (n + 1))
            scaled_remainder = (high / prefactor - bracket) * (n ** 2)
            approximate_rows.append({
                "degree": n,
                "normalized_leading_ratio": mp.nstr(ratio, 35),
                "relative_error_leading_asymptotic": mp.nstr(abs(ratio - 1), 18),
                "precision_agreement_80_vs_120_digits": mp.nstr(agreement, 12),
                "two_term_remainder_times_degree_squared":
                    mp.nstr(scaled_remainder, 30),
            })

        assert (
            mp.mpf(approximate_rows[-1]["relative_error_leading_asymptotic"])
            < mp.mpf(approximate_rows[0]["relative_error_leading_asymptotic"])
        )
        report = {
            "assertion_tested": (
                "Exact Jacobi m=1 trigonometric coefficient identity; exact "
                "multipliers at degrees 1,7,13,19,25,31 agree with an independent "
                "Legendre recurrence; degrees 61,121,301,601,1201 have the "
                "predicted sign and leading ratio within 0.02 of one, with "
                "80/120-digit relative agreement better than 1e-70."
            ),
            "interpretation": (
                "Finite arithmetic and numerical consistency checks passed. "
                "The all-degree bounds, limiting coefficient and minimax rates "
                "are supplied by the analytic proof, not by these checks."
            ),
            "libraries": {
                "python": platform.python_version(),
                "sympy": sp.__version__,
                "mpmath": mp.__version__,
            },
            "normalization": "Lambda_l=2*pi*sin(theta)^2*P_l'(cos(theta)); theta=pi/6",
            "exact_coefficient_identity_residual": str(coefficient_residual),
            "exact_benchmarks": exact_rows,
            "asymptotic_checks": approximate_rows,
            "leading_constant": mp.nstr(expected_constant, 40),
            "randomness_used": False,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "finite checks passed",
        "exact_degrees": EXACT_DEGREES,
        "asymptotic_degrees": ASYMPTOTIC_DEGREES,
        "result": str(OUT),
    }))


if __name__ == "__main__":
    main()
