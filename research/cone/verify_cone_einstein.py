#!/usr/bin/env python3
"""Exact consistency checks for the cone extension and spinor polynomial map.

Contract: verify identities, not numerical observations or a general theorem.
The universal proofs are in the adjacent EN/ES fragments. This script checks
(1) the connection cancellation for an arbitrary stereographic null direction,
(2) Ricci from the coordinate connection for two analytic conformal families,
(3) Hessian injectivity identity on every monomial of degrees 0..6, and
(4) the conformal trace restriction ranks for j=0..6, and
(5) independence of the spinor restriction basis for j=0..4.
No metric fitting, noisy observations, or synthetic physical data are used.
Command: python3 verify_cone_einstein.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import sympy as s


def monomials(degree, variables):
    for exponents in itertools.product(range(degree + 1), repeat=len(variables)):
        if sum(exponents) == degree:
            yield s.prod(x**a for x, a in zip(variables, exponents))


def ricci_from_connection(omega, X, eta):
    gradient = s.Matrix([s.diff(omega, x) for x in X])
    raised = eta * gradient
    Gamma = [[[s.simplify((1 if a == b else 0)*gradient[c]
                         + (1 if a == c else 0)*gradient[b]
                         - eta[b, c]*raised[a])
               for c in range(4)] for b in range(4)] for a in range(4)]
    Ric = s.zeros(4)
    for b in range(4):
        for d in range(4):
            Ric[b, d] = s.simplify(sum(
                s.diff(Gamma[a][d][b], X[a])
                - s.diff(Gamma[a][a][b], X[d])
                + sum(Gamma[a][a][c]*Gamma[c][d][b]
                      - Gamma[a][d][c]*Gamma[c][a][b] for c in range(4))
                for a in range(4)))
    return Ric


def main():
    started = time.monotonic()
    a, b, lam, f = s.symbols('a b lambda f', real=True)
    d = 1 + a*a + b*b
    k = s.Matrix([1, 2*a/d, 2*b/d, (1-a*a-b*b)/d])
    eta = s.diag(-1, 1, 1, 1)
    Y = s.Matrix(s.symbols('Y0:4'))
    kw = s.simplify((k.T * eta * k)[0])
    assert kw == 0
    dw = 2*lam*f*eta*k
    connection_difference = k*(dw.dot(Y)) + Y*(dw.dot(k)) - (k.T*eta*Y)[0]*(eta*dw)
    assert all(s.simplify(v) == 0 for v in connection_difference)

    X = s.Matrix(s.symbols('t x y z', real=True))
    Q = (X.T*eta*X)[0]
    c, kap = s.symbols('c kappa', real=True)
    Ric_exp = ricci_from_connection(c*Q, X, eta)
    Xflat = eta*X
    expected = -12*c*eta + 8*c*c*(Xflat*Xflat.T - Q*eta)
    assert all(s.expand(v) == 0 for v in Ric_exp-expected)
    scalar_contraction = s.expand(sum(eta[i,i]*Ric_exp[i,i] for i in range(4)))
    assert s.expand(scalar_contraction + 48*c + 24*c*c*Q) == 0
    Ric_spaceform = ricci_from_connection(-s.log(1 + kap*Q/4), X, eta)
    expected_spaceform = 3*kap*eta/(1+kap*Q/4)**2
    assert all(s.simplify(v) == 0 for v in Ric_spaceform-expected_spaceform)

    hessian_checks = []
    for j in range(7):
        checked = 0
        for P in monomials(j, X):
            H = s.hessian(Q*P, X)
            residual = s.expand((X.T*H*X)[0] - (j+2)*(j+1)*Q*P)
            assert residual == 0
            checked += 1
        assert checked == s.binomial(j+3, 3)
        hessian_checks.append({'j':j, 'all_homogeneous_basis_monomials':checked})

    conformal_checks = []
    sky_x, sky_y, sky_z = s.symbols('sky_x sky_y sky_z',real=True)
    sky_variables = (sky_x,sky_y,sky_z)
    sky_vector = s.Matrix([1,sky_x,sky_y,sky_z])
    substitutions = dict(zip(X,sky_vector))
    sphere_relation = sky_z**2+sky_x**2+sky_y**2-1
    for j in range(7):
        degree = j+2
        basis = list(monomials(degree,X))
        restrictions = []
        for fpoly in basis:
            value = s.expand(fpoly.subs(substitutions))
            contraction = (sky_vector.T*s.hessian(fpoly,X).subs(substitutions)*sky_vector)[0]
            assert s.expand(contraction-degree*(degree-1)*value) == 0
            reduced = s.rem(value,sphere_relation,sky_z)
            restrictions.append(s.Poly(s.expand(reduced),*sky_variables))
        terms = sorted(set().union(*(set(P.monoms()) for P in restrictions)))
        matrix = s.Matrix([[P.coeff_monomial(term) for P in restrictions] for term in terms])
        rank = matrix.rank()
        assert len(basis) == s.binomial(j+5,3)
        assert rank == (j+3)**2
        assert len(basis)-rank == s.binomial(j+3,3)
        conformal_checks.append({'j':j,'source_dimension':len(basis),
                                 'exact_trace_rank':rank,'exact_kernel_dimension':len(basis)-rank})

    u, v = s.symbols('u v', real=True)
    zeta, zetabar = u+s.I*v, u-s.I*v
    polynomial_checks = []
    for j in range(5):
        polys = [s.Poly(s.expand(zeta**p*zetabar**q),u,v)
                 for p in range(j+5) for q in range(j+1)]
        terms = sorted(set().union(*(set(P.monoms()) for P in polys)))
        matrix = s.Matrix([[P.coeff_monomial(term) for P in polys] for term in terms])
        rank = matrix.rank()
        assert rank == (j+5)*(j+1)
        polynomial_checks.append({'j':j,'complex_basis_dimension':len(polys),'exact_rank':rank})

    script = Path(__file__).resolve()
    result = {
        'schema':'hyperaccess-exact-check-v1',
        'status':'completed',
        'checked_at_utc':datetime.now(timezone.utc).isoformat(),
        'command':'python3 verify_cone_einstein.py',
        'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
        'software':{'python':platform.python_version(),'sympy':s.__version__},
        'arithmetic':'exact symbolic over rational/complex polynomial expressions',
        'null_parameterization':'all finite real stereographic coordinates a,b',
        'connection_cancellation_all_vector_components':True,
        'coordinate_Ricci_exponential_family':True,
        'coordinate_Ricci_spaceform_family':True,
        'hessian_basis_checks':hessian_checks,
        'conformal_trace_restriction_checks':conformal_checks,
        'spinor_polynomial_checks':polynomial_checks,
        'non_claims':['No proof of nonlinear Einstein realization.',
                      'No numerical or observational reconstruction claim.',
                      'Finite basis checks do not replace the universal proofs.'],
        'elapsed_seconds':time.monotonic()-started,
    }
    out = script.with_name('cone_einstein_checks.json')
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
