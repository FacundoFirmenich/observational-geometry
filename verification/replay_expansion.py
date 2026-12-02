#!/usr/bin/env python3
"""Replay the three expansion checks in a new self-contained output directory.

This launcher preserves the recorded scientific scripts unchanged.  Each
check runs on copies inside its own fresh directory; packaged receipts and
mathematical inputs are never overwritten.
"""
from pathlib import Path
import argparse, datetime, hashlib, importlib.metadata, json, os, shutil
import subprocess, sys, time

PACKAGE=Path(__file__).resolve().parents[1]
SOURCES=PACKAGE/'research/expansion'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_directory',type=Path)
    args=parser.parse_args()
    output=args.output_directory.resolve()
    if output.exists():parser.error('Output directory must be new.')
    output.mkdir(parents=True)
    jobs=[
      ('spectrum',['verify_all_order_optical_spectrum.py','baseline_optical_spectrum.json'],
       ['verify_all_order_optical_spectrum.py','--output-file','spectrum_checks.json'],'spectrum_checks.json'),
      ('kernel',['verify_kernel_parametrization.py'],
       ['verify_kernel_parametrization.py','--output-file','kernel_checks.json'],'kernel_checks.json'),
      ('acquisition',['verify_cap_weak_sector.py'],
       ['verify_cap_weak_sector.py'],'verification_cap_002/result.json')]
    env=os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        env[key]='1'
    record={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'scope':'Portable replay of the finite checks; the TeX proofs establish all-order claims.',
            'software':{'Python':sys.version.split()[0],**{k:importlib.metadata.version(k) for k in ('sympy','numpy','mpmath')}},
            'runs':[]}
    for name,inputs,command,result_name in jobs:
        folder=output/name;folder.mkdir()
        input_records=[]
        for item in inputs:
            source=SOURCES/name/item;target=folder/item
            shutil.copy2(source,target)
            input_records.append({'path':item,'sha256':sha(target)})
        start=time.monotonic()
        with (folder/'stdout.txt').open('w') as stdout,(folder/'stderr.txt').open('w') as stderr:
            process=subprocess.run([sys.executable,*command],cwd=folder,env=env,
                                   stdout=stdout,stderr=stderr,timeout=60)
        result=folder/result_name
        entry={'name':name,'command':[sys.executable,*command],
               'runtime_seconds':time.monotonic()-start,'exit_status':process.returncode,
               'inputs':input_records,'input_hashes_unchanged':all(sha(folder/x['path'])==x['sha256'] for x in input_records),
               'result':result_name,'result_sha256':sha(result) if result.is_file() else None}
        if result.is_file():
            data=json.loads(result.read_text())
            entry['reported_status']=data.get('status')
        record['runs'].append(entry)
        (output/'replay_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
        if process.returncode or not result.is_file() or not entry['input_hashes_unchanged']:
            raise SystemExit('Replay failed: '+name)
    record['status']='PASS'
    (output/'replay_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
