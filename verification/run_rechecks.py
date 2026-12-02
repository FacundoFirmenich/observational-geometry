#!/usr/bin/env python3
"""Replay archived mathematical checks in disposable copies; never mutate history."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, time
sys.dont_write_bytecode = True
from portable_io import create_output, copy_verified, assert_inputs_unchanged

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=['identities', 'certificates', 'transport'])
    parser.add_argument('output')
    args = parser.parse_args()
    out = create_output(args.output)
    work = out / 'work'
    work.mkdir()
    records = []
    inputs = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

    def copy_stage(number):
        dest = work / ('stage' + str(number))
        inputs.extend(copy_verified(ROOT / 'evidence' / 'heredado' / 'historical' / dest.name, dest))
        return dest

    def run(name, cwd, argv, outputs):
        start = time.monotonic()
        with (out / (name + '.log')).open('w') as log:
            proc = subprocess.run([sys.executable, *argv], cwd=cwd, env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
        record = {'name': name, 'argv': [sys.executable, *argv],
                  'cwd_relative_to_output': str(cwd.relative_to(out)), 'exit_code': proc.returncode,
                  'runtime_seconds': time.monotonic()-start, 'outputs': []}
        for source in outputs:
            path = cwd / source
            if path.exists():
                target = out / (name + '__' + path.name)
                shutil.copy2(path, target)
                record['outputs'].append({'path': str(target.relative_to(out)),
                    'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        records.append(record)
        (out/'summary.json').write_text(json.dumps({'group':args.group,'runs':records},indent=2)+'\n')
        print(name, 'exit', proc.returncode, 'seconds', round(record['runtime_seconds'], 3), flush=True)
        if proc.returncode:
            raise SystemExit(proc.returncode)

    if args.group == 'identities':
        inputs.extend(copy_verified(ROOT/'evidence/heredado/verification', work/'verification'))
        # Only manuscript source files are relevant to the baseline source-hash record.
        for source in sorted((ROOT/'EN').rglob('*')):
            if source.is_file() and source.suffix in {'.tex', '.bib', '.cls', '.sty'}:
                inputs.extend(copy_verified(source, work/'manuscript'/source.relative_to(ROOT/'EN')))
        inputs.extend(copy_verified(ROOT/'evidence/heredado/historical/stage15', work/'certificates/stage15'))
        run('baseline',work,['verification/verify_paper.py','baseline.json'],['baseline.json'])
        run('geometry_optics',work,['verification/verify_geometry_optics_cp04.py'],
            ['verification/geometry_optics_cp04_results.json'])
        run('additions',work,['verification/verify_cqg_additions.py','additions.json'],['additions.json'])
    elif args.group == 'certificates':
        p=copy_stage(17)
        run('stage17_audit',p,['audit.py'],['audit.json'])
        p=copy_stage(19)
        run('stage19_exact',p,['compute.py','revised'],['revised/summary.json','revised/cubo_exact_gram.txt'])
        run('stage19_analytical_metrics',p,['physical.py','revised'],['revised/physical_summary.json','revised/physical_checks.csv'])
        p=copy_stage(20)
        run('stage20',p,['CERTIFY_STAGE20.py'],['certificate_replay.json'])
        p=copy_stage(21)
        run('stage21',p,['CERTIFY_STAGE21.py'],['certificate.json'])
        run('stage21_angular',p,['angular.py'],['angular.json'])
        run('stage21_flrw',p,['flrw.py'],['flrw.json'])
    else:
        p=copy_stage(16)
        run('stage16_transport',p,['stage16.py','--out','revised','--rtol','2e-13'],
            ['revised/convergence.csv','revised/analytic_truth.json','revised/certificate.json'])
        p=copy_stage(17)
        run('stage17_wave24',p,['wave.py','--out','revised24','--nodes','24','--rtol','2e-12'],
            ['revised24/jet_convergence.csv','revised24/wave.json'])
        run('stage17_wave40',p,['wave.py','--out','revised40','--nodes','40','--rtol','2e-13'],
            ['revised40/jet_convergence.csv','revised40/wave.json'])
    assert_inputs_unchanged(inputs)
    summary={'group':args.group,'status':'completed','runs':records,
        'input_copy_hashes':inputs,'packaged_inputs_unchanged':True,
        'adaptation':'Paths, fresh-output protection, input hashes and portable log paths only; archived mathematical scripts are copied and executed unchanged.',
        'interpretation':'Reproduced finite mathematical assertions and analytic-metric benchmarks; not empirical observations or universal proofs.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
