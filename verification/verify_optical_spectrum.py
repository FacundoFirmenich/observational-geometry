#!/usr/bin/env python3
"""Exact low-order optical-map spectra in a positive tetrad norm.

No observations, random tensors, design searches or fitted values are used.
The exact homogeneous curvature-difference spaces are checked against
Bianchi and the normal-tensor isomorphism before numerical integration.
Rational spherical moments and exact pencil ranks certify the entire
squared spectrum for j=0,...,3. IEEE-double product quadrature and SVD
provide independent numerical cross-checks with recorded residuals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import itertools as it
import json
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

HERE = Path(__file__).resolve().parent
PAIRS = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2)]
LOOK = {p: (i, 1) for i, p in enumerate(PAIRS)}
LOOK.update({p[::-1]: (i, -1) for i, p in enumerate(PAIRS)})
SYM = list(it.combinations_with_replacement(range(6), 2))
SYM_INDEX = {p: i for i, p in enumerate(SYM)}
METRIC_SYM = list(it.combinations_with_replacement(range(4), 2))
METRIC_INDEX = {p: i for i, p in enumerate(METRIC_SYM)}
PRIMES = (1000003, 1000033)
INT64_MAX = np.iinfo(np.int64).max


def maxabs_integer(array):
    return max((abs(int(value)) for value in np.asarray(array).flat), default=0)


def checked_matmul(left, right, bounds, label):
    bound = left.shape[1] * maxabs_integer(left) * maxabs_integer(right)
    assert bound <= INT64_MAX, (label, bound)
    bounds[label] = bound
    return left @ right


def checked_scale(array, scalar, bounds, label):
    bound = maxabs_integer(array) * abs(int(scalar))
    assert bound <= INT64_MAX, (label, bound)
    bounds[label] = bound
    return array * int(scalar)


def checked_row_weights(array, weights, bounds, label):
    bound = maxabs_integer(array) * maxabs_integer(weights)
    assert bound <= INT64_MAX, (label, bound)
    bounds[label] = bound
    return weights[:, None] * array


def tuples(degree):
    return list(it.combinations_with_replacement(range(4), degree))


def multiplicity(indices):
    return math.factorial(len(indices)) // math.prod(
        math.factorial(c) for c in Counter(indices).values()
    )


def constraints(order):
    derivative = tuples(order)
    derivative_index = {p: i for i, p in enumerate(derivative)}
    width = 21 * len(derivative)
    rows = []
    for a in derivative:
        row = np.zeros(width, dtype=np.int64)
        for i in range(3):
            row[21 * derivative_index[a] + SYM_INDEX[i, i + 3]] = 1
        rows.append(row)
    if order:
        for prefix in tuples(order - 1):
            for b, c, d in it.combinations(range(4), 3):
                for i in range(6):
                    row = np.zeros(width, dtype=np.int64)
                    for e, f, g in [(b, c, d), (c, d, b), (d, b, c)]:
                        q, sign = LOOK[f, g]
                        index = derivative_index[tuple(sorted((*prefix, e)))]
                        row[21 * index + SYM_INDEX[tuple(sorted((i, q)))]] += sign
                    rows.append(row)
    return np.asarray(rows, dtype=np.int64)


def integer_kernel(q):
    vectors = sp.Matrix(q).nullspace()
    columns = [v * sp.ilcm(*[x.q for x in v]) for v in vectors]
    return np.array(sp.Matrix.hstack(*columns), dtype=np.int64)


def modular_rank(matrix, prime):
    assert prime * prime + prime <= INT64_MAX
    a = np.asarray(matrix, dtype=np.int64).copy() % prime
    rank = 0
    for col in range(a.shape[1]):
        if rank == a.shape[0]:
            break
        candidates = np.flatnonzero(a[rank:, col])
        if not len(candidates):
            continue
        pivot = rank + int(candidates[0])
        a[[rank, pivot]] = a[[pivot, rank]]
        a[rank] = a[rank] * pow(int(a[rank, col]), -1, prime) % prime
        a[rank + 1:] = (
            a[rank + 1:] - a[rank + 1:, col, None] * a[rank]
        ) % prime
        rank += 1
    return rank


def normal_maps(order):
    """Return D -> D(X^j;.,X,.,X), 2 R_j(h), and h -> hX.

    All matrices are integer coefficient maps. The normal metric h has
    degree m=j+2. Thus 2R_j(normal_contraction(D)) equals
    -m(m+1)j! D on the homogeneous curvature-difference space.
    """
    derivative = tuples(order)
    monomials = tuples(order + 2)
    monomial_index = {p: i for i, p in enumerate(monomials)}
    higher = tuples(order + 3)
    higher_index = {p: i for i, p in enumerate(higher)}
    h_width = 10 * len(monomials)
    d_width = 21 * len(derivative)
    contraction = np.zeros((h_width, d_width), dtype=np.int64)
    twice_curvature = np.zeros((d_width, h_width), dtype=np.int64)
    radial = np.zeros((4 * len(higher), h_width), dtype=np.int64)
    for index, indices in enumerate(derivative):
        mult = multiplicity(indices)
        for a, b in METRIC_SYM:
            for c, d in it.product(range(4), repeat=2):
                if (a, c) not in LOOK or (b, d) not in LOOK:
                    continue
                p, sign_p = LOOK[a, c]
                q, sign_q = LOOK[b, d]
                row = len(monomials) * METRIC_INDEX[a, b] + monomial_index[
                    tuple(sorted((*indices, c, d)))
                ]
                col = 21 * index + SYM_INDEX[tuple(sorted((p, q)))]
                contraction[row, col] += mult * sign_p * sign_q
        for ij, (p, q) in enumerate(SYM):
            a, c = PAIRS[p]
            b, d = PAIRS[q]
            for u, v, e, f, sign in [
                (a, d, c, b, 1), (c, b, a, d, 1),
                (a, b, c, d, -1), (c, d, a, b, -1),
            ]:
                monomial = tuple(sorted((*indices, e, f)))
                factor = math.prod(math.factorial(v) for v in Counter(monomial).values())
                col = len(monomials) * METRIC_INDEX[tuple(sorted((u, v)))]
                col += monomial_index[monomial]
                twice_curvature[21 * index + ij, col] += sign * factor
    for a, b in it.product(range(4), repeat=2):
        for monomial in monomials:
            row = a * len(higher) + higher_index[tuple(sorted((*monomial, b)))]
            col = len(monomials) * METRIC_INDEX[tuple(sorted((a, b)))]
            col += monomial_index[monomial]
            radial[row, col] += 1
    return contraction, twice_curvature, radial


def domain_weights(order):
    # Factor four unfolds the two antisymmetric curvature pairs.
    return np.array([
        4 * multiplicity(indices) * (1 if p == q else 2)
        for indices in tuples(order) for p, q in SYM
    ], dtype=float)


def screen(n):
    first = np.eye(3)[np.argmin(np.abs(n))]
    first = first - np.dot(first, n) * n
    first /= np.linalg.norm(first)
    return first, np.cross(n, first)


def optical_rows(order, n):
    first, second = screen(n)
    k = np.r_[1.0, n]
    a, b = np.r_[0.0, first], np.r_[0.0, second]
    p = np.array([k[i] * a[j] - k[j] * a[i] for i, j in PAIRS])
    q = np.array([k[i] * b[j] - k[j] * b[i] for i, j in PAIRS])

    def form(u, v):
        return np.array([
            u[i] * v[j] + (u[j] * v[i] if i != j else 0.0)
            for i, j in SYM
        ])

    pp, qq, pq = form(p, p), form(q, q), form(p, q)
    readings = np.stack([pp + qq, (pp - qq) / 2, pq])
    derivative = np.array([
        multiplicity(indices) * math.prod(k[i] for i in indices)
        for indices in tuples(order)
    ])
    return np.kron(derivative[None, :], readings)


def sampled_map(order, orthonormal_basis, extra=0):
    band_limit = order + 2
    polar_count = band_limit + 1 + extra
    azimuth_count = 2 * band_limit + 1 + 2 * extra
    polar, weights = np.polynomial.legendre.leggauss(polar_count)
    blocks = []
    for x, alpha in zip(polar, weights):
        radius = np.sqrt(1 - x * x)
        weight = alpha / (2 * azimuth_count)
        for b in range(azimuth_count):
            phi = 2 * np.pi * b / azimuth_count
            n = np.array([radius * np.cos(phi), radius * np.sin(phi), x])
            blocks.append(np.sqrt(weight) * optical_rows(order, n) @ orthonormal_basis)
    return np.vstack(blocks), polar_count * azimuth_count


def numeric_rank(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = max(matrix.shape) * np.finfo(float).eps * singular[0] * 20
    return int(np.count_nonzero(singular > threshold)), singular, threshold


def exact_spectrum(order, basis, normal_basis, nonzero, nullity, triangular, gram, bounds):
    """Certify the whole generalized spectrum by exact rational nullities.

    The floating spectrum only proposes rational candidates. Each candidate
    is then certified by the exact rank of numerator-lambda*denominator*G
    over QQ. Their exact eigenspace dimensions must sum to the full domain
    dimension. No approximate rational identification is accepted on its own.
    """
    monomials = tuples(order + 2)

    def double_factorial(n):
        return math.prod(range(n, 0, -2))

    moment_denominator = double_factorial(2 * (order + 2) + 1)
    moment_numerator = np.zeros((len(monomials), len(monomials)), dtype=np.int64)
    for i, left in enumerate(monomials):
        for q, right in enumerate(monomials):
            powers = [(left + right).count(a) for a in range(1, 4)]
            if any(p % 2 for p in powers):
                continue
            moment_numerator[i, q] = (
                moment_denominator // double_factorial(sum(powers) + 1)
                * math.prod(double_factorial(p - 1) for p in powers)
            )
    signs = (-1, 1, 1, 1)
    trace = np.array([signs[a] if a == b else 0 for a, b in METRIC_SYM], dtype=np.int64)
    lorentz_weights = np.array([
        (1 if a == b else 2) * signs[a] * signs[b] for a, b in METRIC_SYM
    ], dtype=np.int64)
    # Four times the optical integrand: 3 r^2 + 2 A_ab A^ab.
    tensor_numerator = 3 * np.outer(trace, trace) + 2 * np.diag(lorentz_weights)
    bounds["tensor_moment_kronecker"] = maxabs_integer(tensor_numerator) * maxabs_integer(moment_numerator)
    assert bounds["tensor_moment_kronecker"] <= INT64_MAX
    tensor_moment = np.kron(tensor_numerator, moment_numerator)
    moment_image = checked_matmul(tensor_moment, normal_basis, bounds, "moment_times_normal_basis")
    numerator = checked_matmul(normal_basis.T, moment_image, bounds, "exact_optical_gram_numerator")
    denominator = 4 * moment_denominator
    weighted_basis = checked_row_weights(basis, domain_weights(order).astype(np.int64), bounds, "integer_tetrad_weights")
    domain_gram = checked_matmul(basis.T, weighted_basis, bounds, "exact_tetrad_gram")
    change = np.linalg.solve(triangular, np.eye(domain_gram.shape[0]))
    exact_gram_float = change.T @ numerator @ change / denominator
    integration_defect = float(np.linalg.norm(exact_gram_float - gram, ord=2))
    assert integration_defect < 1e-12
    candidates = {Fraction(0): nullity}
    for value in nonzero:
        candidate = Fraction(float(value * value)).limit_denominator(1000000)
        candidates[candidate] = candidates.get(candidate, 0) + 1
    certificate = []
    for eigenvalue, expected in candidates.items():
        bound = (
            eigenvalue.denominator * maxabs_integer(numerator)
            + abs(eigenvalue.numerator) * denominator * maxabs_integer(domain_gram)
        )
        assert bound <= INT64_MAX
        bounds["pencil_" + str(eigenvalue)] = bound
        pencil = (
            eigenvalue.denominator * numerator
            - eigenvalue.numerator * denominator * domain_gram
        )
        rank = DomainMatrix.from_Matrix(sp.Matrix(pencil)).convert_to(sp.QQ).rank()
        multiplicity = domain_gram.shape[0] - rank
        assert multiplicity == expected
        certificate.append({
            "squared_singular_value": str(eigenvalue),
            "multiplicity": multiplicity,
            "exact_pencil_rank_over_QQ": rank,
        })
    assert sum(row["multiplicity"] for row in certificate) == domain_gram.shape[0]
    return {
        "whole_spectrum_certified_over_QQ": True,
        "squared_singular_values_with_multiplicities": certificate,
        "moment_matrix_common_denominator": moment_denominator,
        "optical_gram_common_denominator": denominator,
        "exact_moment_gram_vs_quadrature_defect_2norm": integration_defect,
        "proof_scope": "The domain Gram is positive definite because B has full rank and all tetrad norm weights are positive. The exact pencil eigenspace dimensions sum to N_j, exhausting the whole generalized spectrum including zero.",
    }


def analyse(order, archive):
    assert 0 <= order <= 3
    integer_bounds = {}
    q = constraints(order)
    if order < 2:
        basis = integer_kernel(q)
        origin = "Exact rational nullspace generated in this execution."
    else:
        assert np.array_equal(q, archive[f"Q_{order}"])
        basis = archive[f"B_{order}"]
        origin = f"Frozen integer basis B_{order}; provenance in optical_spectrum_inputs_manifest.json."
    dimension = (order + 1) * (order + 4) * (order + 5)
    rank = 3 * (order + 3) ** 2 - 8
    assert basis.shape == (q.shape[1], dimension)
    assert not np.any(checked_matmul(q, basis, integer_bounds, "bianchi_times_basis"))
    exact_rank_checks = {}
    for prime in PRIMES:
        q_rank = modular_rank(q, prime)
        b_rank = modular_rank(basis, prime)
        assert q_rank == q.shape[1] - dimension and b_rank == dimension
        exact_rank_checks[str(prime)] = {"constraint_rank": q_rank, "basis_rank": b_rank}
    contraction, twice_curvature, radial = normal_maps(order)
    normal_basis = checked_matmul(contraction, basis, integer_bounds, "normal_contraction_times_basis")
    assert not np.any(checked_matmul(radial, normal_basis, integer_bounds, "normal_radial_constraint"))
    factor = (order + 2) * (order + 3) * math.factorial(order)
    twice_jet = checked_matmul(twice_curvature, normal_basis, integer_bounds, "normal_curvature_inverse")
    expected_jet = checked_scale(basis, -factor, integer_bounds, "normal_curvature_expected")
    assert np.array_equal(twice_jet, expected_jet)
    weights = domain_weights(order)
    orthogonal, triangular = np.linalg.qr(np.sqrt(weights)[:, None] * basis, mode="reduced")
    orthonormal = orthogonal / np.sqrt(weights)[:, None]
    orthogonality_defect = float(np.linalg.norm(
        orthonormal.T @ (weights[:, None] * orthonormal) - np.eye(dimension), ord=2
    ))
    operator, node_count = sampled_map(order, orthonormal)
    second, second_count = sampled_map(order, orthonormal, extra=1)
    gram = operator.T @ operator
    gram_defect = float(np.linalg.norm(gram - second.T @ second, ord=2))
    numeric, singular, threshold = numeric_rank(operator)
    trace_rank, _, _ = numeric_rank(operator[0::3])
    shear_rank, _, _ = numeric_rank(operator[np.arange(operator.shape[0]) % 3 != 0])
    assert numeric == rank
    assert trace_rank == (order + 3) ** 2
    assert shear_rank == 2 * (order + 1) * (order + 5)
    assert orthogonality_defect < 1e-12 and gram_defect < 1e-12
    nonzero = singular[:rank]
    second_values = np.linalg.svd(second, compute_uv=False)[:rank]
    spectrum_defect = float(np.max(np.abs(nonzero - second_values)))
    assert spectrum_defect < 1e-12
    rational_certificate = exact_spectrum(
        order, basis, normal_basis, nonzero, dimension - rank, triangular, gram, integer_bounds
    )
    return {
        "j": order, "dimension": dimension, "rank": rank,
        "nullity": dimension - rank, "trace_rank": trace_rank, "shear_rank": shear_rank,
        "basis_origin": origin, "exact_modular_ranks": exact_rank_checks,
        "exact_bianchi_residual_zero": True, "exact_normal_radial_residual_zero": True,
        "exact_normal_curvature_inverse_identity": True,
        "normal_identity_factor_for_twice_curvature": -factor,
        "quadrature_nodes": node_count, "comparison_quadrature_nodes": second_count,
        "domain_orthogonality_defect_2norm": orthogonality_defect,
        "quadrature_gram_defect_2norm": gram_defect,
        "quadrature_spectrum_defect_max": spectrum_defect,
        "rank_threshold": float(threshold),
        "largest_returned_zero_singular_value": float(singular[rank]) if len(singular) > rank else 0.0,
        "sigma_min_positive": float(nonzero[-1]), "sigma_max": float(nonzero[0]),
        "condition_on_kernel_orthogonal_complement": float(nonzero[0] / nonzero[-1]),
        "pseudoinverse_norm": float(1 / nonzero[-1]),
        "nonzero_singular_values_descending": nonzero.tolist(),
        "exact_spectrum_certificate": rational_certificate,
        "integer_arithmetic_bounds": integer_bounds,
        "int64_max": int(INT64_MAX),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for exact checks and numerical spectra")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    input_path = HERE / "optical_spectrum_inputs.npz"
    input_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    input_manifest = json.loads((HERE / "optical_spectrum_inputs_manifest.json").read_text())
    assert input_hash == input_manifest["output_sha256"]
    records = []
    with np.load(input_path, allow_pickle=False) as archive:
        for order in range(4):
            row = analyse(order, archive)
            records.append(row)
            print(order, row["dimension"], row["rank"], row["sigma_min_positive"],
                  row["sigma_max"], row["condition_on_kernel_orthogonal_complement"], flush=True)
    result = {
        "status": "PASS", "orders": records,
        "input_sha256": input_hash,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "software": {"python": sys.version, "numpy": np.__version__, "sympy": sp.__version__},
        "domain_norm": "Sum of squares of all ordered tetrad components D_{a1...aj;abcd}. In sorted derivative/bivector coordinates this is 4*sum_I multiplicity(I)*sum_{p<=q}(2-delta_pq)*C[I,p,q]^2.",
        "range_norm": "Normalised spherical mean of r^2+|Upsilon|^2, Upsilon=(J11-J22)/2+i*J12; normalized k=(1,n) and oriented orthonormal spatial screens.",
        "interpretation": "Nonzero singular spectrum of the longitudinal optical map itself, not of sky-image sampling alone. The inverse reconstructs only the orthogonal projection onto the complement of the kernel in the stated positive tetrad norm.",
        "numerics": "IEEE-double quadrature and singular-value calculations provide cross-checks. Separately, exact rational spherical moments and exact pencil ranks over QQ certify all squared singular values and their multiplicities for j=0,...,3.",
        "randomness": False,
    }
    (args.output / "optical_spectrum.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
