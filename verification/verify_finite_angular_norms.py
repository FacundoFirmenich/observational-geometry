"""Numerical singular spectrum of the specified nine-ray design.

The algebraic curvature basis and Gram matrices are exact. Singular values
are approximations, checked by a 256-component QR construction, a generalized
symmetric eigenproblem, and an 80-digit Gram computation. No certified
intervals or measured data are produced.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations, combinations_with_replacement, product
import json
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
import mpmath as mp
import numpy as np
import scipy
import scipy.linalg
import sympy as sp
from sympy.polys.matrices import DomainMatrix


def exact_matrices():
    eps = (-1, 1, 1, 1)
    pairs = list(combinations(range(4), 2))
    loc = {p: k for k, p in enumerate(pairs)}
    dependent = (loc[(0, 3)], loc[(1, 2)])
    bases = []
    for slot in combinations_with_replacement(range(6), 2):
        if slot == dependent:
            continue
        M = sp.zeros(6)
        M[slot[0], slot[1]] = M[slot[1], slot[0]] = 1
        M[dependent[0], dependent[1]] = M[dependent[1], dependent[0]] = (
            -M[loc[(0, 1)], loc[(2, 3)]] + M[loc[(0, 2)], loc[(1, 3)]])
        bases.append(M)
    scalar_G = sp.diag(*[eps[a] * eps[b] for a, b in pairs])
    scalar = lambda M: 2 * sum(eps[a] * eps[b] * M[k, k]
                              for k, (a, b) in enumerate(pairs))
    scalar_free = [M - scalar(M) * scalar_G / 12 for M in bases]
    _, pivots = sp.Matrix.hstack(*[M.reshape(36, 1) for M in scalar_free]).rref()
    assert len(pivots) == 19
    basis = [scalar_free[k] for k in pivots]
    slots4 = list(product(range(4), repeat=4))

    def entry(M, a, b, c, d):
        if a == b or c == d:
            return sp.Integer(0)
        sign1, sign2 = (1 if a < b else -1), (1 if c < d else -1)
        return sign1 * sign2 * M[loc[(min(a, b), max(a, b))],
                                loc[(min(c, d), max(c, d))]]

    F = sp.Matrix([[entry(M, *abcd) for M in basis] for abcd in slots4])
    assert F.shape == (256, 19) and F.rank() == 19
    G = F.T * F
    # The factor four is the multiplicity of each ordered bivector entry.
    assert G == 4 * sp.Matrix.hstack(*[M.reshape(36, 1) for M in basis]).T * (
        sp.Matrix.hstack(*[M.reshape(36, 1) for M in basis]))
    raw = sorted(v for v in product((-1, 0, 1), repeat=3)
                 if sum(a * a for a in v) == 2)
    chosen = [raw[k - 1] for k in (2, 3, 4, 5, 6, 8, 9, 10, 12)]
    rows, bivector_rows = [], []
    for v in chosen:
        n = sp.Matrix(v) / sp.sqrt(2)
        cross = sp.Matrix([0, 0, 1]).cross(n)
        s1 = sp.simplify(cross / sp.sqrt(cross.dot(cross)))
        s2 = sp.simplify(n.cross(s1))
        k = sp.Matrix([1, *n])
        screen = [sp.Matrix([0, *s1]), sp.Matrix([0, *s2])]
        bivectors = [sp.Matrix([s[a] * k[b] - s[b] * k[a] for a, b in pairs])
                     for s in screen]
        for A, B in ((0, 0), (1, 1), (0, 1)):
            rows.append([sp.simplify(screen[A][a] * k[b] * screen[B][c] * k[d])
                         for a, b, c, d in slots4])
            bivector_rows.append([
                sp.simplify((bivectors[A].T * M * bivectors[B])[0]) for M in basis])
    L = sp.Matrix(rows)
    A = (L * F).applyfunc(sp.simplify)
    assert A == sp.Matrix(bivector_rows)
    exact_field = sp.QQ.algebraic_field(sp.sqrt(2))
    assert DomainMatrix.from_Matrix(A).convert_to(exact_field).rank() == 19
    H = (A.T * A).applyfunc(sp.simplify)
    return F, L, A, G, H, pivots, chosen


def mp_matrix(M):
    return mp.matrix([[mp.mpf(str(sp.N(x, mp.mp.dps + 12))) for x in M.row(i)]
                      for i in range(M.rows)])


def frobenius(M):
    return mp.sqrt(sum(x * x for x in M))


def run(output_file):
    F, L, A, G, H, pivots, chosen = exact_matrices()
    F64, L64, A64, G64, H64 = (
        np.array(M.evalf(18).tolist(), dtype=np.float64) for M in (F, L, A, G, H))
    Q, R = np.linalg.qr(F64, mode="reduced")
    A0_qr = L64 @ Q
    qr_singular = np.linalg.svd(A0_qr, compute_uv=False)[::-1]
    eigenvalues, eigenvectors = scipy.linalg.eigh(H64, G64)
    generalized_singular = np.sqrt(eigenvalues)
    qr_orthogonality = np.linalg.norm(Q.T @ Q - np.eye(19), ord="fro")
    direct_contraction_residual = np.linalg.norm(L64 @ F64 - A64, ord="fro")
    generalized_residual = np.linalg.norm(
        H64 @ eigenvectors - (G64 @ eigenvectors) * eigenvalues, ord="fro") / (
        np.linalg.norm(H64, ord="fro") * np.linalg.norm(eigenvectors, ord="fro") +
        np.linalg.norm(G64, ord="fro") *
        np.linalg.norm(eigenvectors * eigenvalues, ord="fro"))
    generalized_orthogonality = np.linalg.norm(
        eigenvectors.T @ G64 @ eigenvectors - np.eye(19), ord="fro")
    double_agreement = np.max(np.abs(qr_singular - generalized_singular))
    assert np.min(eigenvalues) > 0
    assert qr_orthogonality < 1e-12 and generalized_orthogonality < 1e-12
    assert generalized_residual < 1e-12 and double_agreement < 1e-12

    mp.mp.dps = 80
    Gmp, Hmp = mp_matrix(G), mp_matrix(H)
    chol = mp.cholesky(Gmp)
    chol_inverse = chol ** -1
    whitened = chol_inverse * Hmp * chol_inverse.T
    whitened = (whitened + whitened.T) / 2
    values, vectors = mp.eigsy(whitened)
    sigma = [mp.sqrt(value) for value in values]
    X = chol_inverse.T * vectors
    diagonal = mp.diag(list(values))
    high_precision_residual = frobenius(Hmp * X - Gmp * X * diagonal) / (
        frobenius(Hmp) * frobenius(X) + frobenius(Gmp) * frobenius(X * diagonal))
    high_precision_orthogonality = frobenius(X.T * Gmp * X - mp.eye(19))
    assert min(values) > 0
    assert high_precision_residual < mp.mpf("1e-60")
    assert high_precision_orthogonality < mp.mpf("1e-60")
    qr_high_precision_difference = max(abs(qr_singular[i] - float(sigma[i]))
                                       for i in range(19))
    assert qr_high_precision_difference < 1e-12
    result = {
        "status": "PASS",
        "outcome": "exact design and numerical spectrum checked; decimals are approximate",
        "domain_norm": "ordinary Euclidean Frobenius norm on all 256 curvature components; scalar-free algebraic curvature subspace E0; orthonormal basis",
        "codomain_norm": "Euclidean norm of 27 unweighted entries, per ray ordered J11,J22,J12",
        "screens": "s1=(e3 cross n)/|e3 cross n|; s2=n cross s1",
        "direction_indices_one_based": [2, 3, 4, 5, 6, 8, 9, 10, 12],
        "integer_directions_before_division_by_sqrt_two": chosen,
        "scalar_free_basis_pivot_columns_zero_based": list(pivots),
        "exact_arithmetic": "Q for tensor basis and domain Gram; Q(sqrt(2)) for ray evaluations and forward Gram",
        "exact_scalar_free_rank": 19,
        "exact_nine_ray_rank": 19,
        "direct_256_component_and_bivector_evaluations_equal": True,
        "singular_values_ascending_approx": [mp.nstr(x, 45) for x in sigma],
        "sigma_min_approx": mp.nstr(sigma[0], 45),
        "sigma_max_approx": mp.nstr(sigma[-1], 45),
        "kappa_2_approx": mp.nstr(sigma[-1] / sigma[0], 45),
        "pseudoinverse_norm_approx": mp.nstr(1 / sigma[0], 45),
        "numerical_checks": {
            "high_precision_decimal_digits": mp.mp.dps,
            "qr_orthogonality_Frobenius_residual": float(qr_orthogonality),
            "direct_256_component_contraction_Frobenius_residual": float(direct_contraction_residual),
            "generalized_eigen_relative_Frobenius_residual_float64": float(generalized_residual),
            "generalized_eigen_G_orthogonality_Frobenius_residual_float64": float(generalized_orthogonality),
            "QR_and_generalized_eigen_max_absolute_singular_difference_float64": float(double_agreement),
            "QR_and_80_digit_Gram_max_absolute_singular_difference": float(qr_high_precision_difference),
            "generalized_eigen_relative_Frobenius_residual_80_digits": mp.nstr(high_precision_residual, 20),
            "generalized_eigen_G_orthogonality_Frobenius_residual_80_digits": mp.nstr(high_precision_orthogonality, 20),
        },
        "certified_intervals": False,
        "scope": "The spectrum belongs to these screens and these declared norms; no measured or simulated data and no repeated positive-order temporal tests.",
        "software": {"Python": platform.python_version(), "SymPy": sp.__version__,
                     "NumPy": np.__version__, "SciPy": scipy.__version__, "mpmath": mp.__version__},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "exact_domain_Gram": [[str(x) for x in G.row(i)] for i in range(19)],
        "exact_forward_Gram": [[str(x) for x in H.row(i)] for i in range(19)],
    }
    if output_file.exists():
        raise FileExistsError(output_file)
    output_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("status", "sigma_min_approx", "sigma_max_approx", "kappa_2_approx",
                       "pseudoinverse_norm_approx", "certified_intervals")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-file", type=Path, required=True)
    run(parser.parse_args().output_file)
