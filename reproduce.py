#!/usr/bin/env python3
"""Run the released mathematical verifiers locally; no hosted CI is required."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, importlib.metadata, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def integrity():
    p=ROOT/'SHA256SUMS.txt'
    for line in p.read_text().splitlines():
        expected,rel=line.split('  ',1)
        path=ROOT/rel
        if not path.is_file() or sha(path)!=expected: raise ValueError(f'Input checksum mismatch: {rel}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='A new output directory outside the input directories')
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--only',nargs='+',help='Named tasks; omit for all')
    parser.add_argument('--list',action='store_true',help='List tasks without executing')
    args=parser.parse_args()
    v=ROOT/'verification'; r=ROOT/'research'; a=ROOT/'validation/adversarial'
    # Each entry: name, script, argument factory, optional source directory to copy.
    tasks=[]
    def add(name,script,argv,copy=None):tasks.append((name,Path(script),argv,copy))
    add('finite_catalogue',v/'verify_finite_complement.py',lambda o:['--output-dir',str(o/'result')])
    add('finite_stability',v/'verify_finite_stability.py',lambda o:['--output-file',str(o/'result.json')])
    add('angular_norms',v/'verify_finite_angular_norms.py',lambda o:['--output-file',str(o/'result.json')])
    add('optical_spectrum',v/'verify_optical_spectrum.py',lambda o:[str(o/'result')])
    add('local_revisions',v/'verify_local_revisions.py',lambda o:[str(o/'result')])
    add('cone_and_sampling',v/'run_new_checks.py',lambda o:[str(o/'result')])
    for group in ('identities','certificates','transport'):
        add('historical_'+group,v/'run_rechecks.py',lambda o,g=group:[g,str(o/'result')])
    add('expansion',v/'replay_expansion.py',lambda o:[str(o/'result')])
    add('closure',v/'replay_closure.py',lambda o:[str(o/'result')])
    add('temporal_lattice',r/'frontier/temporal/verify_temporal_lattice.py',lambda o:['--result',str(o/'result.json')])
    add('chebyshev',r/'frontier/root/current/verify_chebyshev_acquisition.py',lambda o:[str(o/'result')])
    add('three_ray_module',r/'frontier/acquisition/verify_three_ray_certificate.py',lambda o:[str(r/'frontier/acquisition/three_ray_groebner_certificate.json'),'--output',str(o/'result.json')])
    add('plane_wave',r/'frontier/smooth/verify_plane_wave.py',lambda o:[],copy=r/'frontier/smooth')
    add('granular_optics',v/'verify_granular_optics.py',lambda o:['--source-root',str(ROOT),'--output-dir',str(o/'result')])
    add('local_geometry',v/'verify_local_geometry.py',lambda o:['--output-dir',str(o/'result')])
    add('robust_catalogue',v/'verify_robust_ray_catalogue.py',lambda o:['--output-dir',str(o/'result')])
    add('robust_independent',v/'audit_robust_minors_portable.py',lambda o:['--source-root',str(ROOT),'--certificate',str(v/'robust_ray_catalogue_certificate.json'),'--output-dir',str(o/'result')])
    add('conformal_parameter',a/'norms/check_conformal_parameter.py',lambda o:['--source-root',str(ROOT),'--output',str(o/'result.json')])
    add('independent_norms',a/'norms/check_norms_independent.py',lambda o:['--source-root',str(ROOT),'--output',str(o/'result.json')])
    add('independent_regressions',a/'regressions/independent_regressions.py',lambda o:['--source-root',str(ROOT),'--output',str(o/'result.json')])
    if args.list:
        print('\n'.join(x[0] for x in tasks));return 0
    if args.only:
        names={x[0] for x in tasks}
        if set(args.only)-names: parser.error('Unknown tasks: '+str(set(args.only)-names))
        tasks=[x for x in tasks if x[0] in args.only]
    if args.jobs<1:parser.error('--jobs must be positive')
    out=args.output.resolve()
    if out==ROOT or any(out==ROOT/x or ROOT/x in out.parents for x in ('verification','research','validation','evidence','tests','.git')):parser.error('Use a new unprotected output directory')
    if any(t[0]=='closure' for t in tasks) and ROOT not in out.parents:parser.error('The retained closure replay requires an output directory inside the package, e.g. runs/001')
    integrity();out.mkdir(parents=True,exist_ok=False)
    def run(task):
        name,script,argv,copy=task;o=out/name;o.mkdir()
        if copy:
            work=o/'work';shutil.copytree(copy,work);script=work/script.name
        else: work=ROOT
        command=[PY,str(script),*argv(o)]
        t=time.monotonic()
        with (o/'stdout.log').open('w',encoding='utf-8') as log:
            p=subprocess.run(command,cwd=work,env=ENV,stdout=log,stderr=subprocess.STDOUT)
        rec={'task':name,'exit_code':p.returncode,'seconds':round(time.monotonic()-t,3),'command':command,'log':str((o/'stdout.log').relative_to(out))}
        print(json.dumps(rec),flush=True);return rec
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records=list(pool.map(run,tasks))
    integrity()
    report={'status':'PASS' if all(x['exit_code']==0 for x in records) else 'FAIL','selected_tasks':len(tasks),'runs':records,'seconds':round(time.monotonic()-start,3),'python':platform.python_version(),'dependencies':{k:importlib.metadata.version(k) for k in ('numpy','scipy','sympy','mpmath')},'scope':'Finite algebraic certificates, symbolic identities and declared numerical checks; no general proof or Lean certification implied.'}
    (out/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
