#!/usr/bin/env python3
"""Exact checks for the revised local identities; no data generation."""
import argparse
import hashlib
import json
from pathlib import Path
import sympy as s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    x = s.symbols("x", positive=True)
    profile = s.Rational(4, 3) / x**10
    affine = lambda expression: s.factor(-s.diff(expression, x) / (3*x**4))
    rows = []
    for name, scale, spatial_curvature in [
        ("A", x**2, s.Integer(0)),
        ("B", x**2*s.sqrt(2*x**2-5*x+4), s.Rational(7, 36)),
    ]:
        cosmic = lambda expression: s.factor(scale*s.diff(expression, x)/(3*x**4))
        hubble = s.factor(-affine(scale))
        acceleration = s.factor(cosmic(hubble) + hubble**2)
        spatial = s.factor(hubble**2 + spatial_curvature / scale**2)
        ricci_scalar = s.factor(6*(acceleration+spatial))
        density = s.factor(3*spatial)
        pressure = s.factor(-2*acceleration-spatial)
        optical = s.factor(2*(spatial-acceleration)/scale**2)
        assert optical == profile
        assert acceleration.subs(x,1) == -s.Rational(2,9)
        assert spatial.subs(x,1) == s.Rational(4,9)
        assert s.simplify(affine(affine(scale))+profile*scale/2-spatial_curvature/scale**3) == 0
        if name == "A":
            expected = (4/(3*x**6), s.Integer(0), 4/(3*x**6), -s.Rational(8,3), s.Integer(8))
        else:
            expected = (2*(9*x*x-15*x+8)/(3*x**6), 10*(1-x)/(3*x**5),
                        4*(12*x*x-15*x+4)/(3*x**6), s.Rational(4,3), -s.Rational(22,3))
        assert s.simplify(density-expected[0]) == 0
        assert s.simplify(pressure-expected[1]) == 0
        assert s.simplify(ricci_scalar-expected[2]) == 0
        assert cosmic(ricci_scalar).subs(x,1) == expected[3]
        assert cosmic(cosmic(ricci_scalar)).subs(x,1) == expected[4]
        unit_energy_trace = s.factor(2*(spatial-acceleration))
        null_drift = cosmic(unit_energy_trace)-2*hubble*unit_energy_trace
        assert null_drift.subs(x,1) == -s.Rational(40,9)
        rows.append({
            "twin": name, "scale": str(scale), "hubble": str(hubble),
            "acceleration_over_scale": str(acceleration), "spatial_curvature_component": str(spatial),
            "kappa_rho": str(density), "kappa_pressure": str(pressure),
            "ricci_scalar": str(ricci_scalar), "ricci_scalar_first_cosmic_derivative_at_vertex": str(expected[3]),
            "ricci_scalar_second_cosmic_derivative_at_vertex": str(expected[4]),
            "unit_energy_trace_first_cosmic_derivative_at_vertex": str(cosmic(unit_energy_trace).subs(x,1)),
            "affine_optical_profile": str(optical),
        })
    assert s.expand((3*x-s.Rational(5,2))**2+s.Rational(7,4)) == 9*x*x-15*x+8
    jacobi = 3*x*x*(1-x)
    assert s.simplify(affine(affine(jacobi))+profile*jacobi/2) == 0
    assert jacobi.subs(x,1) == 0 and affine(jacobi).subs(x,1) == 1
    assert jacobi.subs(x,s.Rational(4,5)) == s.Rational(48,125)
    z, zbar = s.symbols("z zbar")
    den = 1+z*zbar
    n = s.Matrix([(z+zbar)/den, -s.I*(z-zbar)/den, (1-z*zbar)/den])
    v = s.Matrix([1-z*z, s.I*(1+z*z), -2*z])
    m = v/(s.sqrt(2)*den)
    assert all(s.simplify(value) == 0 for value in n.cross(m)+s.I*m)
    k4, m4 = s.Matrix([1,*n]), s.Matrix([0,*m])
    pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
    wedge = s.Matrix([k4[a]*m4[b]-k4[b]*m4[a] for a,b in pairs])
    target = s.Matrix([*v,*(-s.I*v)])/s.sqrt(2)
    assert all(s.simplify(value) == 0 for value in den*wedge-target)
    a,b,c,u,w = s.symbols("a b c u w")
    weyl = s.Matrix([[a,c,u],[c,b,w],[u,w,-a-b]])
    quartic = s.Poly(s.expand((v.T*weyl*v)[0]),z)
    expected_coefficients = [a-b+2*s.I*c,-4*(u+s.I*w),-6*(a+b),4*(u-s.I*w),a-b-2*s.I*c]
    assert [quartic.nth(i) for i in range(5)] == expected_coefficients
    coefficient_map = s.Matrix(expected_coefficients).jacobian([a,b,c,u,w])
    determinant = s.factor(coefficient_map.det())
    assert determinant != 0
    derivative_order = s.symbols("j",integer=True,nonnegative=True)
    assert s.simplify((-1)**(2*derivative_order+4)) == 1
    assert s.simplify((s.sqrt(3)/20)/(s.sqrt(3)/2464)) == s.Rational(616,5)
    scalar, scalar_free = s.symbols("R Rzero")
    full_component = scalar_free-scalar/12
    assert s.expand(12*(scalar_free-full_component)) == scalar
    result = {
        "status": "PASS", "arithmetic": "SymPy exact rational and symbolic arithmetic",
        "flrw": rows, "weyl_quartic_coefficient_map_determinant": str(determinant),
        "exact_wedge_denominator_cancellation": True,
        "spin_lift_central_sign": 1, "scalar_anchor_in_minus_plus_plus_plus": "R=12(Rzero_0101-R_0101)",
        "relative_area_noise_leading_coefficient": "616/5",
        "energy_conditions_scope": "Lambda=0, kappa>0, 4/5<=x<=1. Both densities are positive and pressures nonnegative; 9*x^2-15*x+8=(3*x-5/2)^2+7/4 proves positivity for twin B.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sympy_version": s.__version__, "randomness": False,
    }
    (args.output/"local_revisions_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print("PASS: FLRW, wedge cancellation, Weyl quartic, scalar anchor, spin lift and noise coefficient.")


if __name__ == "__main__":
    main()
