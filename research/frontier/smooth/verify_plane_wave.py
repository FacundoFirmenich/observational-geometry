"""Exact symbolic checks for the smooth Einstein boundary construction.

No numerical or synthetic data are used.  The profile a(u) is an arbitrary
symbolic smooth function.  Flatness at u=0 of the two one-sided exponential
profiles, support, and the infinite-order Borel argument are proved in prose;
this script makes no claim to verify those limiting arguments computationally.

Convention:
R^a_{bcd} = d_c Gamma^a_{db} - d_d Gamma^a_{cb}
             + Gamma^a_{ce} Gamma^e_{db} - Gamma^a_{de} Gamma^e_{cb}.
R_{abcd} = g_{ae} R^e_{bcd}.
This gives R_{uiuj} = -H_{ij}/2, matching the base manuscript's convention.
"""

from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


u, v, x, y = sp.symbols("u v x y", real=True)
coords = (u, v, x, y)
names = ("u", "v", "x", "y")
a = sp.Function("a")(u)
H = a * (x**2 - y**2)
g = sp.Matrix([[H, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
ginv = g.inv()

Gamma = {
    (r, b, c): sp.simplify(
        sum(
            ginv[r, s]
            * (
                sp.diff(g[s, c], coords[b])
                + sp.diff(g[s, b], coords[c])
                - sp.diff(g[b, c], coords[s])
            )
            for s in range(4)
        )
        / 2
    )
    for r in range(4)
    for b in range(4)
    for c in range(4)
}

Rup = {
    (r, b, c, d): sp.simplify(
        sp.diff(Gamma[r, d, b], coords[c])
        - sp.diff(Gamma[r, c, b], coords[d])
        + sum(
            Gamma[r, c, e] * Gamma[e, d, b]
            - Gamma[r, d, e] * Gamma[e, c, b]
            for e in range(4)
        )
    )
    for r in range(4)
    for b in range(4)
    for c in range(4)
    for d in range(4)
}

Rdown = {
    (r, b, c, d): sp.simplify(sum(g[r, s] * Rup[s, b, c, d] for s in range(4)))
    for r in range(4)
    for b in range(4)
    for c in range(4)
    for d in range(4)
}
Ric = sp.Matrix(
    4, 4, lambda b, d: sp.simplify(sum(Rup[r, b, r, d] for r in range(4)))
)

expected_Gamma = {
    (1, 0, 0): -sp.diff(H, u) / 2,
    (1, 0, 2): -sp.diff(H, x) / 2,
    (1, 2, 0): -sp.diff(H, x) / 2,
    (1, 0, 3): -sp.diff(H, y) / 2,
    (1, 3, 0): -sp.diff(H, y) / 2,
    (2, 0, 0): -sp.diff(H, x) / 2,
    (3, 0, 0): -sp.diff(H, y) / 2,
}
expected_R = {}
for i, value in ((2, -a), (3, a)):
    expected_R[0, i, 0, i] = value
    expected_R[i, 0, 0, i] = -value
    expected_R[0, i, i, 0] = -value
    expected_R[i, 0, i, 0] = value

eta = g.subs({x: 0, y: 0})
sqrt2 = sp.sqrt(2)
tetrad = sp.Matrix(
    [[1 / sqrt2, 0, 0, -1 / sqrt2],
     [1 / sqrt2, 0, 0, 1 / sqrt2],
     [0, 1, 0, 0],
     [0, 0, 1, 0]]
)
n1, n2, n3 = sp.symbols("n1 n2 n3", real=True)
k = tetrad * sp.Matrix([1, n1, n2, n3])
axis_subs = {x: 0, y: 0}

checks = {
    "metric_determinant_minus_one": sp.simplify(g.det() + 1) == 0,
    "inverse_exact": sp.simplify(g * ginv - sp.eye(4)) == sp.zeros(4),
    "all_connection_components_match": all(
        sp.simplify(value - expected_Gamma.get(key, 0)) == 0
        for key, value in Gamma.items()
    ),
    "all_curvature_components_match": all(
        sp.simplify(value - expected_R.get(key, 0)) == 0
        for key, value in Rdown.items()
    ),
    "ricci_identically_zero": Ric == sp.zeros(4),
    "tetrad_orthonormal": sp.simplify(tetrad.T * eta * tetrad) == sp.diag(-1, 1, 1, 1),
    "future_null_u_component": sp.simplify(k[0] - (1 - n3) / sqrt2) == 0,
    "future_null_norm_polynomial": sp.simplify(
        (k.T * eta * k)[0] - (n1**2 + n2**2 + n3**2 - 1)
    ) == 0,
    "axis_ray_affine": all(Gamma[r, 0, 0].subs(axis_subs) == 0 for r in range(4)),
    "axis_screen_parallel": all(
        Gamma[r, 0, i].subs(axis_subs) == 0 for r in range(4) for i in (2, 3)
    ),
    "calibrated_optical_matrix": sp.Matrix(
        2, 2, lambda i, j: 2 * Rdown[i + 2, 0, j + 2, 0].subs(axis_subs)
    ) == sp.diag(-2 * a, 2 * a),
}

result = {
    "status": "passed" if all(checks.values()) else "failed",
    "sympy_version": sp.__version__,
    "profile": "arbitrary symbolic a(u)",
    "checks": checks,
    "independent_curvature": {"R_uxux": str(Rdown[0, 2, 0, 2]), "R_uyuy": str(Rdown[0, 3, 0, 3])},
    "nonzero_connection_components": {
        "Gamma^" + names[r] + "_" + names[b] + names[c]: str(value)
        for (r, b, c), value in Gamma.items() if value != 0
    },
    "nonzero_covariant_curvature_components": {
        "R_" + "".join(names[i] for i in key): str(value)
        for key, value in Rdown.items() if value != 0
    },
    "unverified_by_computation": [
        "smoothness and flatness of one-sided exponential profiles",
        "Borel convergence and preservation of an arbitrary infinite tower",
        "support, signature, and normal-neighbourhood arguments",
        "global or characteristic uniqueness assertions",
    ],
}

destination = Path(__file__).with_name("plane_wave_verification.json")
destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2, ensure_ascii=False))
if not all(checks.values()):
    raise SystemExit(1)
