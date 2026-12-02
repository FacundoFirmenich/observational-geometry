#!/usr/bin/env python3
"""Replay the unchanged cone/Einstein and sampling/Jacobi scripts in new output."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from portable_io import (PACKAGE_ROOT, choose_output, copy_verified,
                         assert_inputs_unchanged, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', help='A new output directory.')
    parser.add_argument('--output-dir', help='Alternative explicit output option.')
    args = parser.parse_args()
    out = choose_output(parser, args)
    work = out/'work'
    work.mkdir()
    records, inputs = [], []
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for group, script, options, result in [
        ('cone', 'verify_cone_einstein.py', [], 'cone_einstein_checks.json'),
        ('sampling', 'verify_sampling_jacobi.py',
         ['--output', 'sampling_jacobi_checks.json'], 'sampling_jacobi_checks.json'),
    ]:
        inputs.extend(copy_verified(PACKAGE_ROOT/'research'/group/script, work/script))
        command = [sys.executable, script, *options]
        start = time.monotonic()
        with (out/(group+'.log')).open('w', encoding='utf-8') as log:
            process = subprocess.run(command, cwd=work, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        records.append({'name': group, 'command': command,
                        'exit_code': process.returncode,
                        'runtime_seconds': time.monotonic()-start})
        write_json(out/'summary.json', {'status': 'running' if process.returncode == 0 else 'failed',
                                       'runs': records, 'input_copy_hashes': inputs})
        if process.returncode:
            raise SystemExit(process.returncode)
        shutil.copy2(work/result, out/result)
        print(group, 'completed', flush=True)
    assert_inputs_unchanged(inputs)
    write_json(out/'summary.json', {
        'status': 'completed', 'runs': records, 'input_copy_hashes': inputs,
        'packaged_inputs_unchanged': True,
        'adaptation': 'Paths, explicit fresh output and execution provenance; the two mathematical scripts are copied and executed unchanged.',
        'scope': 'Deterministic symbolic and harmonic-basis consistency checks. Universal statements rest on the written proofs.',
    })


if __name__ == '__main__':
    main()
