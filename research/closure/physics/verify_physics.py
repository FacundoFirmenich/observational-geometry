#!/usr/bin/env python3
"""Exact checks supporting the physics closure packet.

This verifies the listed symbolic identities and finite matrices.  It does not
replace the universal constitutive or energy-condition proofs in the TEX files.
Run: python verify_physics.py --output computations/physics_checks.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sympy as s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    results: dict[str, object] = {"arithmetic": "exact SymPy expressions", "checks": {}}
    checks = results["checks"]

    def zero(name: str, expression: s.Expr) -> None:
        reduced = s.simplify(expression)
        assert reduced == 0, (name, reduced)
        checks[name] = {"passed": True, "residual": str(reduced)}

    I = s.symbols("I", positive=True)
    c, d = s.symbols("c d", real=True)
    L = c * s.sqrt(I) + d
    stress = L - 2 * I * s.diff(L, I)
    stiffness = s.diff(L, I) + 2 * I * s.diff(L, I, 2)
    zero("square_root_plus_constant_transverse_stress", stress - d)
    zero("square_root_plus_constant_stiffness", stiffness)
    l = s.Function("L")(I)
    zero("stress_stiffness_differential_identity", s.diff(l - 2 * I * s.diff(l, I), I)
         + s.diff(l, I) + 2 * I * s.diff(l, I, 2))
    B = s.symbols("B", positive=True)
    zero("magnetic_constitutive_derivative", s.diff(B * s.diff(l, I).subs(I, B**2), B)
         - (s.diff(l, I) + 2 * I * s.diff(l, I, 2)).subs(I, B**2))

    # A pointwise degenerate intensity does not classify the full Lagrangian.
    isolated = s.sqrt(I) + (I - 1)**3
    zero("isolated_example_stress_at_one", (isolated - 2*I*s.diff(isolated, I)).subs(I, 1))
    zero("isolated_example_stiffness_at_one", (s.diff(isolated, I)
         + 2*I*s.diff(isolated, I, 2)).subs(I, 1))
    assert s.simplify(s.diff(isolated, I) + 2*I*s.diff(isolated, I, 2)) != 0
    checks["isolated_example_not_identically_degenerate"] = {"passed": True}

    # Linearized constitutive tensor is computed from I=|B|^2-|E|^2.
    ex, ey, ez, bx, by, bz, b0 = s.symbols("ex ey ez bx by bz b0", real=True)
    lp, lpp = s.symbols("lp lpp", nonzero=True, real=True)
    electric = s.Matrix([ex, ey, ez])
    magnetic = s.Matrix([bx, by, bz])
    inv = magnetic.dot(magnetic) - electric.dot(electric)
    constitutive_lprime = lp + lpp * (inv - b0**2)
    Dvec = -2 * constitutive_lprime * electric
    Hvec = -2 * constitutive_lprime * magnetic
    background = {ex: 0, ey: 0, ez: 0, bx: 0, by: 0, bz: b0}
    DE = Dvec.jacobian(electric).subs(background)
    HB = Hvec.jacobian(magnetic).subs(background)
    assert DE == -2 * lp * s.eye(3)
    assert HB == s.diag(-2*lp, -2*lp, -2*(lp + 2*b0**2*lpp))
    checks["constitutive_jacobian"] = {"passed": True,
        "delta_D_over_minus_2_lp": str(DE/(-2*lp)),
        "delta_H_over_minus_2_lp": str(HB/(-2*lp))}

    # Constraint-satisfying variables for propagation along x:
    # u=(e_y,b_z,e_z,b_y), d_t u = A d_x u.
    alpha = s.symbols("alpha", real=True)
    # charpoly normalizes its generator, so use an assumption-free symbol.
    zeta = s.symbols("zeta")
    A = s.Matrix([[0, -alpha, 0, 0], [-1, 0, 0, 0],
                  [0, 0, 0, 1], [0, 0, 1, 0]])
    zero("physical_symbol_characteristic_polynomial",
         A.charpoly(zeta).as_expr() - (zeta**2-alpha)*(zeta**2-1))
    A0 = A.subs(alpha, 0)
    assert len(A0.nullspace()) == 1
    assert s.expand(A0.charpoly(zeta).as_expr()).coeff(zeta, 2) == -1
    assert A0[:2, :2] != s.zeros(2) and A0[:2, :2]**2 == s.zeros(2)
    checks["jordan_block_at_alpha_zero"] = {"passed": True,
        "matrix": str(A0), "zero_eigenvalue_algebraic_multiplicity": 2,
        "zero_eigenspace_dimension": 1}
    kx, ky, kz = s.symbols("kx ky kz", real=True)
    cross = s.Matrix([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    M = s.diag(1, 1, alpha)
    principal = s.BlockMatrix([[s.zeros(3), cross*M], [-cross, s.zeros(3)]]).as_explicit()
    symmetrizer = s.diag(1, 1, 1, 1, 1, alpha)
    assert symmetrizer * principal == (symmetrizer * principal).T
    checks["magnetic_symmetrizer_for_alpha_positive"] = {"passed": True,
        "symmetrizer": str(symmetrizer), "positivity_condition": "alpha>0"}

    x = s.symbols("x", positive=True)
    Q = 2*x*x-5*x+4
    zero("Q_positive_completed_square", Q - (2*(x-s.Rational(5, 4))**2+s.Rational(7, 8)))
    P = 12*x*x-25*x+16
    zero("P_positive_completed_square", P - (12*(x-s.Rational(25, 24))**2+s.Rational(143, 48)))
    zero("DEC_positive_completed_square", 7*x*x-10*x+4
         - (7*(x-s.Rational(5, 7))**2+s.Rational(3, 7)))
    zero("density_positive_completed_square", 9*x*x-15*x+8
         - ((3*x-s.Rational(5, 2))**2+s.Rational(7, 4)))

    cosmic = {}
    for label, scale, spatial_k in [("A", x*x, s.Integer(0)),
                                    ("B", x*x*s.sqrt(Q), s.Rational(7, 36))]:
        def Dt(expr: s.Expr) -> s.Expr:
            return s.simplify(scale*s.diff(expr, x)/(3*x**4))

        H = s.simplify(Dt(scale)/scale)
        acceleration = s.simplify(Dt(Dt(scale))/scale)
        Bcurv = s.simplify(H**2 + spatial_k/scale**2)
        krho = s.simplify(3*Bcurv)
        kp = s.simplify(-2*acceleration-Bcurv)
        R = s.simplify(6*(acceleration+Bcurv))
        rnull = s.simplify(2*(spatial_k/scale**2-Dt(H))/scale**2)
        zero(f"{label}_null_profile", rnull - s.Rational(4, 3)/x**10)
        zero(f"{label}_stress_conservation", Dt(krho)+3*H*(krho+kp))
        zero(f"{label}_scalar_trace", R-(krho-3*kp))
        expected = ({"rho": 4/(3*x**6), "p": 0, "R": 4/(3*x**6),
                     "dotR": -s.Rational(8, 3), "ddotR": 8}
                    if label == "A" else
                    {"rho": 2*(9*x*x-15*x+8)/(3*x**6),
                     "p": 10*(1-x)/(3*x**5),
                     "R": 4*(12*x*x-15*x+4)/(3*x**6),
                     "dotR": s.Rational(4, 3), "ddotR": -s.Rational(22, 3)})
        zero(f"{label}_density", krho-expected["rho"])
        zero(f"{label}_pressure", kp-expected["p"])
        zero(f"{label}_scalar", R-expected["R"])
        zero(f"{label}_scalar_first_cosmic_derivative", Dt(R).subs(x,1)-expected["dotR"])
        zero(f"{label}_scalar_second_cosmic_derivative", Dt(Dt(R)).subs(x,1)-expected["ddotR"])
        cosmic[label] = {"a": str(scale), "H": str(H), "acceleration": str(acceleration),
            "Bcurvature": str(Bcurv), "kappa_rho": str(krho), "kappa_p": str(kp),
            "kappa_rho_plus_p": str(s.factor(krho+kp)),
            "kappa_rho_minus_p": str(s.factor(krho-kp)),
            "kappa_rho_plus_3p": str(s.factor(krho+3*kp)),
            "R": str(R), "dot_R_vertex": str(Dt(R).subs(x,1)),
            "ddot_R_vertex": str(Dt(Dt(R)).subs(x,1)),
            "gradient_norm_vertex": str(-(Dt(R).subs(x,1))**2)}
        if label == "B":
            zero("B_NEC_exact", krho+kp-4*Q/(3*x**6))
            zero("B_DEC_exact", krho-kp-4*(7*x*x-10*x+4)/(3*x**6))
            zero("B_SEC_exact", krho+3*kp-4*(4-3*x*x)/(3*x**6))
            zero("B_density_strictly_monotone", s.diff(krho,x)+2*P/x**7)
            csq = s.factor(s.diff(kp,x)/s.diff(krho,x))
            zero("B_barotropic_derivative", csq-5*x*(5-4*x)/(3*P))
            zero("B_barotropic_subluminality_numerator",
                 3*P*(1-csq)-4*(14*x*x-25*x+12))
            zero("B_barotropic_positive_gap_completed_square", 14*x*x-25*x+12
                 - (14*(x-s.Rational(25,28))**2+s.Rational(47,56)))
            cosmic[label]["dp_drho"] = str(csq)

    Dlambda = lambda f: -s.diff(f,x)/(3*x**4)
    Z = 3*x*x*(1-x)
    zero("common_jacobi_equation", Dlambda(Dlambda(Z)) + s.Rational(2,3)*Z/x**10)
    zero("common_jacobi_vertex", Z.subs(x,1))
    zero("common_jacobi_vertex_derivative", Dlambda(Z).subs(x,1)-1)
    zero("endpoint_affine_parameter", (s.Rational(3,5)*(1-x**5)).subs(x,s.Rational(4,5))
         - s.Rational(6303,15625))
    zero("endpoint_angular_distance", Z.subs(x,s.Rational(4,5))-s.Rational(48,125))
    zero("endpoint_redshift_A", (1/x**2-1).subs(x,s.Rational(4,5))-s.Rational(9,16))
    zero("endpoint_redshift_B", (1/(x*x*s.sqrt(Q))-1).subs(x,s.Rational(4,5))
         -(125*s.sqrt(2)/128-1))
    results["FLRW"] = cosmic
    results["scope"] = {
        "constitutive": "symbolic identities; universal classification proved in constitutive_EN/ES.tex",
        "principal_symbol": "exact constraint-reduced matrices at a nonzero purely magnetic background",
        "FLRW": "exact symbolic identities for x>0; sign classification supplied analytically in TEX",
        "randomness": "none", "sampling": "none", "numeric_tolerances": "none",
        "non_claims": ["not a nonlinear Einstein-matter stability theorem", "not an independent author verification"]}
    results["all_passed"] = True
    results["number_of_checks"] = len(checks)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"all_passed": True, "number_of_checks": len(checks), "output": str(args.output)},indent=2))


if __name__ == "__main__":
    main()
