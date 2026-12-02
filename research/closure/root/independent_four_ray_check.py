#!/usr/bin/env python3
"""Independent normal-metric certificate for four fixed null directions.

This builds homogeneous metric polynomials directly.  It does not import the
other implementation's algebraic-curvature or differential-Bianchi bases.
Command: python independent_four_ray_check.py OUTPUT_DIRECTORY
The output directory must be new.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import sys
import time
import numpy as np


def comps(total, length):
    if length == 1:
        return [(total,)]
    return [(a,) + b for a in range(total + 1)
            for b in comps(total - a, length - 1)]


def h_value(s, t, a, b):
    return s[a] * t[b] + (s[b] * t[a] if a != b else 0)


def derivative_terms(mu, u, v):
    result = {}
    for a in range(4):
        for b in range(4):
            mult = mu[a] * (mu[b] - int(a == b))
            if mult and u[a] and v[b]:
                gamma = list(mu)
                gamma[a] -= 1
                gamma[b] -= 1
                gamma = tuple(gamma)
                result[gamma] = result.get(gamma, 0) + mult * u[a] * v[b]
    return result


def rank_and_minor(matrix, prime):
    a = np.array(matrix % prime, dtype=np.int64, copy=True)
    row_ids = np.arange(a.shape[0])
    rank = 0
    determinant = 1
    selected = []
    for column in range(a.shape[1]):
        nz = np.flatnonzero(a[rank:, column])
        if not len(nz):
            continue
        pivot = rank + int(nz[0])
        if pivot != rank:
            a[[rank, pivot]] = a[[pivot, rank]]
            row_ids[[rank, pivot]] = row_ids[[pivot, rank]]
        selected.append(int(row_ids[rank]))
        pivot_value = int(a[rank, column])
        determinant = determinant * pivot_value % prime
        a[rank, column:] = a[rank, column:] * pow(pivot_value, -1, prime) % prime
        if rank + 1 < a.shape[0]:
            factors = a[rank + 1:, column].copy()
            a[rank + 1:, column:] = (
                a[rank + 1:, column:]
                - factors[:, None] * a[rank, column:][None, :]
            ) % prime
        rank += 1
        if rank == min(a.shape):
            break
    return rank, selected, determinant


def build(j):
    metric_degree = j + 2
    monomials = comps(metric_degree, 4)
    normal_monomials = comps(metric_degree + 1, 4)
    curvature_monomials = comps(j, 4)
    normal_index = {mu: i for i, mu in enumerate(normal_monomials)}
    curvature_index = {mu: i for i, mu in enumerate(curvature_monomials)}
    pairs = [(a, b) for a in range(4) for b in range(a, 4)]
    columns = [(a, b, mu) for a, b in pairs for mu in monomials]
    normal = np.zeros((4 * len(normal_monomials), len(columns)), dtype=np.int64)
    charts = [(0, 0), (1, 0), (0, 1), (2, 3)]
    rays = []
    for p, q in charts:
        k = (1 + p*p + q*q, 2*p, 2*q, 1 - p*p - q*q)
        s = ((p, 1, 0, -p), (q, 0, 1, -q))
        rays.append((k, s))
    screen_pairs = [(0, 0), (1, 1), (0, 1)]
    observed = np.zeros((12 * len(curvature_monomials), len(columns)), dtype=np.int64)
    for c, (a, b, mu) in enumerate(columns):
        nu = list(mu)
        nu[b] += 1
        normal[a * len(normal_monomials) + normal_index[tuple(nu)], c] += 1
        if a != b:
            nu = list(mu)
            nu[a] += 1
            normal[b * len(normal_monomials) + normal_index[tuple(nu)], c] += 1
        for n, (k, screens) in enumerate(rays):
            for m, (A, B) in enumerate(screen_pairs):
                u, v = screens[A], screens[B]
                terms = [
                    (h_value(u, k, a, b), k, v),
                    (h_value(k, v, a, b), u, k),
                    (-h_value(u, v, a, b), k, k),
                    (-h_value(k, k, a, b), u, v),
                ]
                offset = (3*n + m) * len(curvature_monomials)
                for coefficient, d1, d2 in terms:
                    for gamma, value in derivative_terms(mu, d1, d2).items():
                        observed[offset + curvature_index[gamma], c] += coefficient * value
    return normal, observed, charts, rays, columns


def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve()
    source_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    start = datetime.now(timezone.utc).isoformat()
    timer = time.perf_counter()
    prime = 65521
    normal, observed, charts, rays, columns = build(3)
    rank_normal, _, _ = rank_and_minor(normal, prime)
    combined = np.vstack([normal, observed])
    rank_total, selected, minor = rank_and_minor(combined, prime)
    # This second calculation checks the square minor independently of the
    # rectangular row-selection history, in its explicitly recorded row order.
    rank_minor, _, determinant_minor = rank_and_minor(combined[selected, :], prime)
    eta = np.array([-1, 1, 1, 1])
    ray_checks = []
    for k, s in rays:
        ray_checks.append({
            'null': int(np.dot(eta*np.array(k), k)) == 0,
            'screen_gram': [[int(np.dot(eta*np.array(u), v)) for v in s] for u in s],
            'screen_null_orthogonality': [int(np.dot(eta*np.array(u), k)) for u in s],
        })
    passed = (rank_normal == 336 and rank_total == 560 and rank_minor == 560
              and determinant_minor == minor and minor != 0
              and all(c['null'] and c['screen_gram'] == [[1, 0], [0, 1]]
                      and c['screen_null_orthogonality'] == [0, 0] for c in ray_checks))
    np.savez_compressed(output/'normal_metric_matrices.npz', normal=normal, observed=observed)
    result = {
        'status': 'PASS' if passed else 'FAIL', 'order': 3, 'prime': prime,
        'method': 'Direct degree-five homogeneous normal metric, Hessian curvature formula; no Bianchi basis imported.',
        'metric_coefficients': len(columns), 'normal_rank': rank_normal,
        'normal_metric_dimension': len(columns)-rank_normal,
        'observation_rows': observed.shape[0], 'stacked_rank': rank_total,
        'selected_minor_rows': selected, 'selected_minor_determinant_mod_prime': minor,
        'minor_recheck_rank': rank_minor, 'minor_recheck_determinant': determinant_minor,
        'charts': charts, 'ray_checks': ray_checks,
        'interpretation': 'A nonzero full-column minor proves rational and real injectivity at order three. Extension to higher orders is a separate differentiation argument in the proof.'
    }
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    artifacts = [{'path':p.name, 'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                  'kind':'result' if p.suffix == '.json' else 'exact matrix'}
                 for p in (output/'result.json', output/'normal_metric_matrices.npz')]
    manifest = {
        'schema_version': 2, 'claim_id': 'CLOSURE-FOUR-RAY-D3-INDEPENDENT',
        'repository': {'commit':'unversioned-authorized-workspace', 'dirty':True},
        'command':[sys.executable, str(script), str(output)],
        'environment': {'software':[{'name':'Python','version':platform.python_version()},
                                     {'name':'NumPy','version':np.__version__}],
                        'hardware':f'{platform.machine()}, {os.cpu_count()} logical CPUs exposed; single-process NumPy modular elimination'},
        'mathematics': {'assertion_tested':'The 576 by 560 stacked normal-metric and four-ray observation matrix has full column rank at j=3.',
                        'coefficient_domain':'Integer matrix reduced over F_65521',
                        'conventions':'Signature -+++; g_ab(X)X^b=eta_ab X^b; 2R linearized Hessian formula; symmetric metric entries include both off-diagonal positions.',
                        'inputs':['script-defined monomial bases and four integer chart pairs'],
                        'bounds':{'jet_order':3,'metric_degree':5},
                        'non_claims':['No sampled inference to all orders.','No claim of a singular-value bound from modular rank.']},
        'randomness':{'used':False,'generator':'','seed':None},
        'run':{'started_at':start,'runtime_seconds':time.perf_counter()-timer,
               'exit_status':0 if passed else 1,'status':'completed' if passed else 'failed',
               'resource_limits':{'memory_bytes':None,'cpu_seconds':None,'max_cores':1,'max_threads':None}},
        'outputs':artifacts,
        'checks':['Null and screen identities exact over integers','Normal constraint dimension agrees with N_3=224','Recorded square minor independently re-eliminated'],
        'result':'implementation and finite assertion verified in the stated range' if passed else 'finite assertion failed',
        'residual_risks':['The all-order reduction and interpretation require the separate mathematical proof.'],
        'input_artifacts':[{'path':str(script),'sha256':source_hash,'sha256_after':hashlib.sha256(script.read_bytes()).hexdigest()}],
        'declared_results':['result.json','normal_metric_matrices.npz']
    }
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','normal_rank','normal_metric_dimension','stacked_rank','selected_minor_determinant_mod_prime']}))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
