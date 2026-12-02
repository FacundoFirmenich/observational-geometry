#!/usr/bin/env python3
"""Exact local-error certificate for the manuscript's actual nine-ray map.

Finite assertion: the sharp deterministic error of recovering R_0101 on E_0
from 27 calibrated screen entries, under the explicitly declared mathematical
budgets, equals the displayed primal/dual objective. No empirical data are
generated. Float64 LP only selects candidate supports; all conclusions follow
from exact Q(sqrt(2)) equalities and inequalities below.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import argparse
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.optimize import linprog
import sympy as sp
from sympy.polys.matrices import DomainMatrix

HERE = Path(__file__).resolve().parent
PINNED_DEVELOPMENT_BASE = Path('/workspace/scratch/f252fb3510b3/frontier_integrated_20261201/HYPERACCESS_PAPER_FRONTERA_2026-12-01')
EXPECTED_SOURCE_SHA256 = '022d69ae6cc011497ac095a0cf33a60d634ba4b0886e7bc655da3c750838746b'
FIELD = sp.QQ.algebraic_field(sp.sqrt(2))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path,
                        help='Package root containing verification/verify_finite_angular_norms.py')
    parser.add_argument('--output-dir', type=Path, default=HERE,
                        help='Directory for this run certificate and manifest')
    args = parser.parse_args()
    if args.source_root is not None:
        source = args.source_root.resolve() / 'verification/verify_finite_angular_norms.py'
    else:
        candidates = [p / 'verification/verify_finite_angular_norms.py'
                      for p in (HERE, *HERE.parents)]
        candidates.append(PINNED_DEVELOPMENT_BASE / 'verification/verify_finite_angular_norms.py')
        source = next((p for p in candidates if p.is_file()), None)
        if source is None:
            parser.error('No geometric source found; pass --source-root PACKAGE_ROOT')
    if not source.is_file():
        parser.error('Missing geometric source: ' + str(source))
    if sha(source) != EXPECTED_SOURCE_SHA256:
        parser.error('The geometric source differs from the pinned reviewed constructor; re-audit required')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    project = Path(os.path.commonpath([str(HERE), str(source.parent), str(output)]))
    return source, output, project


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simp(M):
    return M.applyfunc(sp.simplify)


def inv(M):
    return DomainMatrix.from_Matrix(M).convert_to(FIELD).inv().to_Matrix()


def is_nonnegative(x):
    x = sp.simplify(x)
    if x == 0:
        return True
    result = sp.ask(sp.Q.nonnegative(x))
    if result is None:
        result = bool(x >= 0)
    return bool(result)


def serial(M):
    return [[str(v) for v in M.row(i)] for i in range(M.rows)]


def main():
    SOURCE, ROOT, PROJECT = arguments()
    started = datetime.now(timezone.utc).isoformat()
    tick = time.monotonic()
    before = sha(SOURCE)
    spec = importlib.util.spec_from_file_location('manuscript_nine_ray_source', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    F, L, A, G, H, pivots, chosen = module.exact_matrices()
    n, m = A.cols, A.rows
    assert (m, n) == (27, 19)
    # Physical target: R(e_0,e_1,e_0,e_1) in the manuscript tetrad.
    target = F[17, :].T
    assert F[17, :] == F[68, :]  # R_0101 = R_1010 by both antisymmetries.
    # Declared calibration assumptions, repeated within each full screen.
    # These are hypothetical exact deterministic budgets, not observations.
    ray_budgets = [sp.Rational(1, 8), sp.Rational(1, 4), sp.Rational(1, 2),
                   sp.Integer(1), sp.Integer(1), sp.Integer(1),
                   sp.Integer(1), sp.Integer(1), sp.Integer(1)]
    eps = sp.Matrix([e for e in ray_budgets for _ in range(3)])
    af = np.array(A.evalf(18).tolist(), dtype=float)
    ef = np.array(eps, dtype=float).ravel()
    tf = np.array(target, dtype=float).ravel()
    result = linprog(-tf, A_ub=np.vstack([af, -af]), b_ub=np.r_[ef, ef],
                     bounds=[(None, None)] * n, method='highs')
    assert result.success, result.message
    lam_float = -result.ineqlin.marginals[:m] + result.ineqlin.marginals[m:]
    supp = [i for i in range(m) if abs(lam_float[i]) > 1e-8]
    AS = A[supp, :]
    assert AS.rank() == len(supp)
    lam_sup = simp(inv(AS * AS.T) * AS * target)
    lam = sp.zeros(m, 1)
    for i, v in zip(supp, lam_sup):
        lam[i] = v
    assert simp(A.T * lam - target) == sp.zeros(n, 1)
    # Recover an exact maximizer from an independent active-row basis.
    resid = af @ result.x
    active = [i for i in range(m) if abs(abs(resid[i]) - ef[i]) < 1e-7]
    _, active_pivots = A[active, :].T.rref()
    selected = [active[p] for p in active_pivots]
    assert len(selected) == n
    rhs = sp.Matrix([eps[i] * (1 if resid[i] > 0 else -1) for i in selected])
    primal = simp(inv(A[selected, :]) * rhs)
    reading = simp(A * primal)
    assert all(is_nonnegative(eps[i] - reading[i]) and
               is_nonnegative(eps[i] + reading[i]) for i in range(m))
    dual_value = sp.simplify(sum(eps[i] * abs(lam[i]) for i in range(m)))
    primal_value = sp.simplify((target.T * primal)[0])
    assert sp.simplify(primal_value - dual_value) == 0
    assert all(sp.simplify(lam[i] * reading[i] - abs(lam[i]) * eps[i]) == 0
               for i in range(m))
    lam2 = simp(A * inv(H) * target)
    assert simp(A.T * lam2 - target) == sp.zeros(n, 1)
    assert simp(lam2 - A * inv(H) * A.T * lam2) == sp.zeros(m, 1)
    radius2 = sp.simplify((eps.T * eps)[0])
    aggregate_squared = sp.simplify(radius2 * (lam2.T * lam2)[0])
    local_via_lam2 = sp.simplify(sum(eps[i] * abs(lam2[i]) for i in range(m)))
    assert is_nonnegative(local_via_lam2 - dual_value)
    assert bool(sp.simplify(aggregate_squared - local_via_lam2**2) > 0)
    # Every check is exact once supports have been selected numerically.
    # Verify the extremizer is a scalar-free algebraic curvature tensor.
    tensor = simp(F * primal)
    signature = [-1, 1, 1, 1]
    def r(a, b, c, d):
        return tensor[64*a+16*b+4*c+d]
    scalar = sp.simplify(sum(signature[a] * signature[b] * r(a,b,a,b)
                             for a in range(4) for b in range(4)))
    assert scalar == 0
    assert all(sp.simplify(r(a,b,c,d)+r(a,c,d,b)+r(a,d,b,c)) == 0
               for a in range(4) for b in range(4)
               for c in range(4) for d in range(4))
    output = {
        'status': 'PASS',
        'outcome': 'implementation and finite assertion verified exactly over Q(sqrt(2))',
        'assertion_tested': 'sharp scalar deterministic minimax recovery of R_0101 from the actual nine-ray 27-by-19 scalar-free curvature map for one declared heterogeneous budget profile',
        'norms': '27 unweighted entries (J11,J22,J12), grouped per physical screen; componentwise deterministic bounds',
        'target': 'R(e0,e1,e0,e1), scalar-free algebraic curvature E0 in signature (-,+,+,+)',
        'budgets_status': 'mathematical calibration assumptions, not measured data or simulated observations',
        'source_sha256': before,
        'ray_directions_before_division_by_sqrt_2': chosen,
        'screen_convention': 's1=(e3 cross n)/|e3 cross n|; s2=n cross s1',
        'ray_budgets': [str(e) for e in ray_budgets],
        'scalar_budgets': [str(e) for e in eps],
        'A': serial(A),
        'target_coordinates': [str(v) for v in target],
        'primal_coefficients': [str(v) for v in primal],
        'primal_readings': [str(v) for v in reading],
        'optimal_dual': [str(v) for v in lam],
        'optimal_support_zero_based': supp,
        'sharp_local_error': str(dual_value),
        'sharp_local_error_approx': str(sp.N(dual_value, 15)),
        'minimum_Euclidean_dual': [str(v) for v in lam2],
        'aggregate_radius_squared': str(radius2),
        'sharp_aggregate_error_squared': str(aggregate_squared),
        'sharp_aggregate_error_approx': str(sp.N(sp.sqrt(aggregate_squared), 15)),
        'local_error_via_minimum_Euclidean_dual': str(local_via_lam2),
        'strict_gain_exact_squared_gap': str(sp.simplify(aggregate_squared-dual_value**2)),
        'finite_scope': 'one physical operator at j=0 and one fixed budget profile; all-order conclusions rest on written proofs',
        'no_randomness': True,
        'checks': ['A^T lambda=target', 'all 54 local primal inequalities',
                   '27 exact complementarity identities', 'primal objective=dual objective',
                   'minimum Euclidean dual in ran(A)', 'strict aggregate envelope gap',
                   'scalar curvature zero', 'all 256 algebraic Bianchi identities'],
    }
    assert sha(SOURCE) == before
    out = ROOT / 'granular_optical_certificate.json'
    out.write_text(json.dumps(output, indent=2) + '\n')
    manifest = {
        'schema_version': 2, 'claim_id': 'granular-optics-R0101',
        'repository': {'commit': 'unavailable: task workspace is not a git checkout', 'dirty': True},
        'command': [sys.executable, str(Path(__file__).resolve()),
                    '--source-root', str(SOURCE.parent.parent), '--output-dir', str(ROOT)],
        'environment': {'software': [
            {'name': 'Python', 'version': platform.python_version()},
            {'name': 'SymPy', 'version': sp.__version__},
            {'name': 'SciPy', 'version': scipy.__version__},
            {'name': 'NumPy', 'version': np.__version__}],
            'hardware': platform.machine() + '; ' + platform.system()},
        'mathematics': {'assertion_tested': output['assertion_tested'],
            'coefficient_domain': 'Q(sqrt(2)); float64 LP selects supports only',
            'conventions': output['norms'] + '; ' + output['target'],
            'inputs': [str(SOURCE), str(Path(__file__).resolve())],
            'bounds': {'jet_order': 0, 'rays': 9, 'channels': 27, 'parameter_dimension': 19, 'budget_profiles': 1},
            'non_claims': ['No empirical observation or synthetic measurement data', 'No finite test proves the all-order theorems', 'No interval claim for decimal approximations']},
        'randomness': {'used': False, 'generator': '', 'seed': None},
        'run': {'started_at': started, 'runtime_seconds': time.monotonic()-tick,
            'exit_status': 0, 'status': 'completed',
            'resource_limits': {'memory_bytes': None, 'cpu_seconds': None, 'max_cores': 1, 'max_threads': None}},
        'outputs': [{'path': str(out.relative_to(PROJECT)), 'sha256': sha(out), 'kind': 'result'}],
        'checks': output['checks'], 'result': output['outcome'],
        'residual_risks': ['Float64 support selection affects ability to find a certificate, never acceptance of an invalid exact certificate'],
        'input_artifacts': [
            {'path': str(SOURCE.relative_to(PROJECT)), 'sha256': before, 'sha256_after': sha(SOURCE)},
            {'path': str(Path(__file__).resolve().relative_to(PROJECT)), 'sha256': sha(Path(__file__).resolve()), 'sha256_after': sha(Path(__file__).resolve())}],
        'declared_results': [str(out.relative_to(PROJECT))],
        'manifest_root': str(PROJECT),
    }
    (ROOT / 'granular_optical_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k: output[k] for k in ['status', 'sharp_local_error', 'sharp_local_error_approx', 'sharp_aggregate_error_squared', 'sharp_aggregate_error_approx', 'strict_gain_exact_squared_gap']}, indent=2))


if __name__ == '__main__':
    main()
