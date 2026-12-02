#!/usr/bin/env python3
"""Independent forward-elimination audit of all 91 recorded full minors.

Read-only on the other agent's files. Reuses its reviewed matrix constructors,
but not its rref, kernel or search routines. Output remains in this directory.
"""
import hashlib
import importlib.util
import json
import argparse
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path,
                        help='Package root containing verification/verify_robust_ray_catalogue.py')
    parser.add_argument('--source-script', type=Path,
                        help='Explicit path to the reviewed robust matrix constructor')
    parser.add_argument('--certificate', type=Path,
                        help='Explicit certificate JSON (defaults alongside source script)')
    parser.add_argument('--output-dir', type=Path, default=HERE)
    args = parser.parse_args()
    if args.source_script is not None:
        source = args.source_script.resolve()
    elif args.source_root is not None:
        source = args.source_root.resolve() / 'verification/verify_robust_ray_catalogue.py'
    else:
        candidates = [p/'verification/verify_robust_ray_catalogue.py'
                      for p in (HERE, *HERE.parents)]
        candidates.append(HERE.parent/'robust_channels/verify_robust_ray_catalogue.py')
        source = next((p for p in candidates if p.is_file()), None)
        if source is None:
            parser.error('Pass --source-root PACKAGE_ROOT or --source-script PATH')
    cert = (args.certificate.resolve() if args.certificate is not None
            else source.parent/'robust_ray_catalogue_certificate.json')
    if not source.is_file() or not cert.is_file():
        parser.error('Missing constructor or certificate: ' + str(source) + '; ' + str(cert))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    project = Path(os.path.commonpath([str(HERE), str(source.parent), str(cert.parent), str(output)]))
    return source, cert, output, project


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def determinant_forward(M, prime):
    a = np.array(M, dtype=np.int64, copy=True) % prime
    n = len(a)
    assert a.shape == (n, n)
    assert 2*prime*prime < np.iinfo(np.int64).max
    det = 1
    for k in range(n):
        nz = np.flatnonzero(a[k:, k])
        if not len(nz):
            return 0
        row = k + int(nz[0])
        if row != k:
            a[[k, row]] = a[[row, k]]
            det = -det
        pivot = int(a[k, k])
        det = det * pivot % prime
        factor = a[k+1:, k] * pow(pivot, -1, prime) % prime
        a[k+1:, k+1:] = (a[k+1:, k+1:]
                         - factor[:, None] * a[k, k+1:][None, :]) % prime
        a[k+1:, k] = 0
    return det


def parity(permutation):
    return -1 if sum(permutation[i] > permutation[j]
                     for i in range(len(permutation))
                     for j in range(i+1, len(permutation))) % 2 else 1


def main():
    SCRIPT, CERT, OUT, PROJECT = arguments()
    start = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    hashes = {str(p): sha(p) for p in (SCRIPT, CERT)}
    data = json.loads(CERT.read_text())
    assert hashes[str(SCRIPT)] == data['script_sha256']
    prime = data['prime']
    assert sp.isprime(prime)
    spec = importlib.util.spec_from_file_location('robust_reviewed_constructors', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = {}
    expected_count = {1: 35, 2: 21, 3: 35}
    for j in (1, 2, 3):
        constraints = module.constraints(j)
        trusted = data['constraints'][str(j)]['clean_longitudinal_rays']
        clean = (np.vstack((constraints, *(module.longitudinal(j, *r) for r in trusted)))
                 if trusted else constraints)
        assert module.digest(clean) == data['constraints'][str(j)]['constraint_matrix_sha256']
        entries = data['full_column_minors'][str(j)]
        assert len(entries) == expected_count[j]
        outcomes = []
        for item in entries:
            raw = np.vstack([np.kron(np.eye(len(module.multi(j)), dtype=np.int64),
                                     module.screen(*ray)[1]) for ray in item['rays']])
            square = np.vstack((clean[item['selected_rows_in_clean']],
                                raw[item['selected_rows_in_ray_stack']]))
            assert square.shape == (21*len(module.multi(j)),)*2
            assert module.digest(square) == item['full_minor_sha256']
            det = determinant_forward(square, prime)
            assert det != 0
            expected = item['determinant_with_recorded_pivot_row_order_mod_prime']
            assert det * parity(item['pivot_row_order']) % prime == expected
            outcomes.append({'rays': item['rays'], 'determinant_original_order_mod_prime': det})
        checks[str(j)] = outcomes
    assert all(sha(Path(path)) == h for path, h in hashes.items())
    report = {
        'status': 'PASS', 'auditor': 'granular_duality', 'prime': prime,
        'input_hashes_before_and_after': hashes,
        'algorithm': 'Independent forward Gaussian elimination with exact modular arithmetic and original-row determinant signs; no use of original rref/kernel/search routines',
        'matrix_construction': 'Reused reviewed geometric constructors; independently checked all full-minor hashes and pivot-parity determinant identities',
        'counts': {'j1_four_ray_subsets': 35, 'j2_five_ray_subsets': 21, 'j3_four_ray_subsets': 35, 'total': 91},
        'outcomes': checks,
        'seconds': time.monotonic()-start,
        'scope': 'Finite rational rank certificates at j=1,2,3; all-order conclusions require analytic prolongation proof',
    }
    result_path = OUT / 'robust_minors_independent_audit.json'
    result_path.write_text(json.dumps(report, indent=2)+'\n')
    manifest = {
        'schema_version': 2, 'claim_id': 'independent-91-optical-minors',
        'repository': {'commit': 'unavailable: task workspace is not a git checkout', 'dirty': True},
        'command': [sys.executable, str(Path(__file__).resolve()),
                    '--source-script', str(SCRIPT), '--certificate', str(CERT),
                    '--output-dir', str(OUT)],
        'environment': {'software': [
            {'name': 'Python', 'version': platform.python_version()},
            {'name': 'NumPy', 'version': np.__version__},
            {'name': 'SymPy', 'version': sp.__version__}],
            'hardware': platform.machine()+'; '+platform.system()},
        'mathematics': {'assertion_tested': 'All 91 recorded full-column minors are nonzero over Q, certified modulo prime 1000003 with independent elimination',
            'coefficient_domain': 'F_1000003 applied to integer geometric matrices',
            'conventions': 'Ordered bivectors (01,02,03,23,31,12), symmetric derivative indices, full Bianchi rows and calibrated null-screen blocks',
            'inputs': [str(SCRIPT), str(CERT)], 'bounds': {'orders': [1,2,3], 'minors': 91},
            'non_claims': ['All-order injectivity requires the separate prolongation proof', 'Matrix constructors are reused after source review; elimination is independent']},
        'randomness': {'used': False, 'generator': '', 'seed': None},
        'run': {'started_at': started_at, 'runtime_seconds': time.monotonic()-start,
            'exit_status': 0, 'status': 'completed',
            'resource_limits': {'memory_bytes': None, 'cpu_seconds': None, 'max_cores': 1, 'max_threads': None}},
        'outputs': [{'path': str(result_path.relative_to(PROJECT)), 'sha256': sha(result_path), 'kind': 'result'}],
        'checks': ['prime verified', '91 full matrix hashes', '91 independent forward determinants', '91 pivot-parity identities', 'inputs unchanged'],
        'result': 'implementation and finite assertion verified in the stated range',
        'residual_risks': ['Finite rank certification is separate from all-order analytic prolongation'],
        'input_artifacts': [
            {'path': str(Path(path).relative_to(PROJECT)), 'sha256': value, 'sha256_after': sha(Path(path))}
            for path, value in hashes.items()] + [
            {'path': str(Path(__file__).resolve().relative_to(PROJECT)), 'sha256': sha(Path(__file__).resolve()),
             'sha256_after': sha(Path(__file__).resolve())}],
        'declared_results': [str(result_path.relative_to(PROJECT))], 'manifest_root': str(PROJECT),
    }
    (OUT / 'robust_minors_independent_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','counts','seconds')}, indent=2))


if __name__ == '__main__':
    main()
