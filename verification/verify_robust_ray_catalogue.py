#!/usr/bin/env python3
"""Exact certificates for fault-tolerant fixed-ray curvature acquisition.

The objects are rational acquisition designs and their exact coefficient
matrices, not empirical or simulated physical data. All rank certificates
use arithmetic modulo a prime. Nonzero residues certify rational minors.
The all-order result is the analytic prolongation in robust_channels_EN.tex.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

P = 1000003
PAIRS = ((0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2))
ORIENTED = {pair: (i, 1) for i, pair in enumerate(PAIRS)}
ORIENTED.update({pair[::-1]: (i, -1) for i, pair in enumerate(PAIRS)})
SYMMETRIC = tuple(it.combinations_with_replacement(range(6), 2))
POSITION = {pair: i for i, pair in enumerate(SYMMETRIC)}


def multi(order):
    return tuple(it.combinations_with_replacement(range(4), order))


def constraints(order):
    indices = multi(order)
    where = {indices: i for i, indices in enumerate(indices)}
    rows = []
    for derivative in indices:
        row = np.zeros(21 * len(indices), dtype=np.int64)
        for a in range(3):
            row[21 * where[derivative] + POSITION[a, a + 3]] = 1
        rows.append(row)
    for prefix in multi(order - 1) if order else ():
        for a, b, c in it.combinations(range(4), 3):
            for bivector in range(6):
                row = np.zeros(21 * len(indices), dtype=np.int64)
                for derivative, u, v in ((a, b, c), (b, c, a), (c, a, b)):
                    pair, sign = ORIENTED[u, v]
                    target = where[tuple(sorted(prefix + (derivative,)))]
                    row[21 * target + POSITION[tuple(sorted((bivector, pair)))]] += sign
                rows.append(row)
    return np.asarray(rows, dtype=np.int64)


def screen(p, q):
    d = 1 + p * p + q * q
    k = (d, 2 * p, 2 * q, 1 - p * p - q * q)
    s = (0, d - 2 * p * p, -2 * p * q, -2 * p)
    t = (0, -2 * p * q, d - 2 * q * q, -2 * q)
    eta = (-1, 1, 1, 1)
    dot = lambda a, b: sum(e * x * y for e, x, y in zip(eta, a, b))
    assert dot(k, k) == dot(k, s) == dot(k, t) == dot(s, t) == 0
    assert dot(s, s) == dot(t, t) == d * d
    def wedge(a, b):
        numerator = [a[u] * b[v] - a[v] * b[u] for u, v in PAIRS]
        assert all(value % d == 0 for value in numerator)
        return [value // d for value in numerator]
    u, v = wedge(k, s), wedge(k, t)
    def product(a, b):
        return [a[i] * b[j] + (a[j] * b[i] if i != j else 0)
                for i, j in SYMMETRIC]
    return k, np.asarray((product(u, u), product(v, v), product(u, v)), dtype=np.int64)


def longitudinal(order, p, q):
    k, angular = screen(p, q)
    values = []
    for derivative in multi(order):
        counts = [derivative.count(a) for a in range(4)]
        factor = math.factorial(order) // math.prod(math.factorial(c) for c in counts)
        values.append(factor * math.prod(k[a] for a in derivative) % P)
    return np.kron(np.asarray(values, dtype=np.int64)[None, :], angular) % P


def rref(matrix):
    a = np.asarray(matrix, dtype=np.int64).copy() % P
    assert P * P * max(a.shape) < np.iinfo(np.int64).max
    selected = list(range(a.shape[0]))
    pivots = []
    determinant = 1
    for col in range(a.shape[1]):
        rank = len(pivots)
        candidates = np.flatnonzero(a[rank:, col])
        if not len(candidates):
            continue
        pivot = rank + int(candidates[0])
        a[[rank, pivot]] = a[[pivot, rank]]
        selected[rank], selected[pivot] = selected[pivot], selected[rank]
        value = int(a[rank, col])
        determinant = determinant * value % P
        a[rank] = a[rank] * pow(value, -1, P) % P
        other = np.arange(a.shape[0]) != rank
        a[other] = (a[other] - a[other, col, None] * a[rank]) % P
        pivots.append(col)
        if len(pivots) == a.shape[0]:
            break
    rank = len(pivots)
    certificate = {'rank': rank, 'selected_rows': selected[:rank],
                   'selected_columns': pivots,
                   'selected_minor_mod_prime': determinant}
    return a[:rank], certificate


def kernel(matrix):
    reduced, certificate = rref(matrix)
    pivots = certificate['selected_columns']
    free = [i for i in range(matrix.shape[1]) if i not in pivots]
    basis = np.zeros((matrix.shape[1], len(free)), dtype=np.int64)
    basis[free, np.arange(len(free))] = 1
    basis[pivots] = -reduced[:, free] % P
    assert np.all((matrix % P @ basis) % P == 0)
    return basis, certificate


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype='<i8').tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='Directory for the newly generated certificate.')
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    spaces = {}
    for j in (1, 2, 3):
        q = constraints(j)
        clean_rays = list(it.product(range(-3, 4), repeat=2)) if j < 3 else []
        clean = np.vstack((q, *(longitudinal(j, *r) for r in clean_rays))) if clean_rays else q
        basis, cert = kernel(clean)
        expected = j**3 + 7*j*j + 11*j + 1 if j < 3 else (j+1)*(j+4)*(j+5)
        assert basis.shape[1] == expected
        spaces[j] = (clean, basis, cert, clean_rays)

    block_cache = {}
    def block(j, ray):
        key = (j, ray)
        if key not in block_cache:
            angular = screen(*ray)[1]
            raw = np.kron(np.eye(len(multi(j)), dtype=np.int64), angular)
            block_cache[key] = (raw @ spaces[j][1]) % P
        return block_cache[key]

    checked = {}
    def check_subset(j, rays):
        rays = tuple(rays)
        key = (j, rays)
        if key not in checked:
            matrix = np.vstack([block(j, ray) for ray in rays])
            _, cert = rref(matrix)
            checked[key] = {'rays': [list(ray) for ray in rays], 'matrix_sha256': digest(matrix),
                            'certificate': cert}
        return checked[key]

    rays = [(0, 0), (1, 0), (0, 1), (2, 3)]
    candidates = [(2, 0)] + [(p, q) for height in range(1, 15)
                             for p in range(-height, height+1)
                             for q in range(-height, height+1)
                             if max(abs(p), abs(q)) == height]
    rejected = []
    while len(rays) < 7:
        for candidate in candidates:
            if candidate in rays:
                continue
            accepted = True
            for j, width in ((1, 4), (2, 5), (3, 4)):
                for previous in it.combinations(rays, width-1):
                    item = check_subset(j, previous + (candidate,))
                    if item['certificate']['rank'] != spaces[j][1].shape[1]:
                        rejected.append({'candidate': list(candidate), 'order': j,
                                         'subset': item['rays'], 'rank': item['certificate']['rank']})
                        accepted = False
                        break
                if not accepted:
                    break
            if accepted:
                rays.append(candidate)
                print(json.dumps({'accepted_ray': candidate, 'catalogue_size': len(rays)}), flush=True)
                break
        else:
            raise RuntimeError('Increase deterministic candidate enumeration.')

    all_subsets = {}
    for j, width in ((1, 4), (2, 5), (3, 4)):
        current = [check_subset(j, subset) for subset in it.combinations(rays, width)]
        assert all(item['certificate']['rank'] == spaces[j][1].shape[1] for item in current)
        all_subsets[str(j)] = current
        print(json.dumps({'order': j, 'subsets': len(current), 'all_full_rank': True}), flush=True)

    # Independently certify the selected submatrix determinant for every subset,
    # rebuilding the full original stacked matrix and the chosen rows. This
    # avoids treating the quotient-kernel construction as a black box.
    full_minors = {}
    for j, width in ((1, 4), (2, 5), (3, 4)):
        clean, basis, clean_cert, clean_rays = spaces[j]
        verified = []
        for item in all_subsets[str(j)]:
            raw = np.vstack([np.kron(np.eye(len(multi(j)), dtype=np.int64), screen(*r)[1])
                             for r in item['rays']])
            square = np.vstack((clean[clean_cert['selected_rows']],
                                raw[item['certificate']['selected_rows']]))
            assert square.shape == (21*len(multi(j)),)*2
            _, cert = rref(square)
            assert cert['rank'] == square.shape[1] and cert['selected_minor_mod_prime'] != 0
            verified.append({'rays': item['rays'], 'full_minor_sha256': digest(square),
                             'selected_rows_in_clean': clean_cert['selected_rows'],
                             'selected_rows_in_ray_stack': item['certificate']['selected_rows'],
                             'rank': cert['rank'],
                             'determinant_with_recorded_pivot_row_order_mod_prime': cert['selected_minor_mod_prime'],
                             'pivot_row_order': cert['selected_rows']})
        full_minors[str(j)] = verified
        print(json.dumps({'full_minor_order': j, 'certified': len(verified)}), flush=True)

    result = {
        'status': 'PASS', 'prime': P, 'ray_coordinates': [list(ray) for ray in rays],
        'meaning': 'Rational acquisition designs, exact modular certificates; no physical data.',
        'scope': {'order1': 'Any four with clean complete longitudinal record.',
                  'order2': 'Any five with clean complete longitudinal record.',
                  'order3_and_above': 'Any four alone; higher orders by analytic prolongation.'},
        'software': {'Python': platform.python_version(), 'NumPy': np.__version__},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'constraints': {str(j): {'rank_certificate': spaces[j][2],
                               'constraint_matrix_sha256': digest(spaces[j][0]),
                               'clean_longitudinal_rays': spaces[j][3],
                               'kernel_dimension_mod_prime': spaces[j][1].shape[1]}
                        for j in spaces},
        'rejected_candidates': rejected,
        'subset_certificates': all_subsets, 'full_column_minors': full_minors,
        'elapsed_seconds': time.perf_counter()-start,
    }
    (output_dir / 'robust_ray_catalogue_certificate.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status': 'PASS', 'rays': result['ray_coordinates'],
                      'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
