#!/usr/bin/env python3
"""Publish the checked public supplement using the user's existing Git authentication.

No token is requested or stored. Dry-run is the default; --push explicitly commits
and pushes to the existing repository. The private scientific archive is never read.
"""
from pathlib import Path
import argparse, hashlib, subprocess, tempfile, shutil
ROOT=Path(__file__).resolve().parent
REMOTE='https://github.com/FacundoFirmenich/observational-geometry.git'
BRANCH="Ulalito's-Island"
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--push',action='store_true');args=p.parse_args()
 files=[]
 for row in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
  digest,rel=row.split('  ',1);q=Path(rel)
  if q.is_absolute() or '..' in q.parts or q.suffix.lower() in {'.pdf','.tex','.bib','.zip'} or q.parts[0] in {'EN','ES','research_origin','.git'}:raise ValueError(f'Excluded file: {rel}')
  if hashlib.sha256((ROOT/q).read_bytes()).hexdigest()!=digest:raise ValueError(f'Checksum mismatch: {rel}')
  files.append(q)
 files.append(Path('SHA256SUMS.txt'))
 print(f'{len(files)} verified public files; destination {REMOTE} ({BRANCH})')
 if not args.push: return
 with tempfile.TemporaryDirectory(prefix='observational-geometry-') as tmp:
  dest=Path(tmp)/'repository';subprocess.run(['git','clone','--branch',BRANCH,'--single-branch',REMOTE,str(dest)],check=True)
  # Refuse unknown tracked files rather than deleting or silently overwriting them.
  tracked=set(subprocess.check_output(['git','-C',str(dest),'ls-files','-z']).decode().split('\0'))-{''}
  known=set(x.as_posix() for x in files)
  old_allowed={'tests/test_verification.py'}
  unknown=tracked-known-old_allowed
  if unknown:raise RuntimeError('Remote contains additional tracked paths; inspect them before publishing: '+str(sorted(unknown)))
  for q in files:
   t=dest/q;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/q,t)
  if (dest/'tests/test_verification.py').exists() and 'tests/test_verification.py' not in known:
   (dest/'tests/test_verification.py').unlink()
  subprocess.run(['git','-C',str(dest),'add','-A'],check=True)
  diff=subprocess.run(['git','-C',str(dest),'diff','--cached','--quiet'])
  if diff.returncode==1:
   subprocess.run(['git','-C',str(dest),'commit','-m','Publish complete locally replayed computational supplement'],check=True)
   subprocess.run(['git','-C',str(dest),'push','origin',f'HEAD:refs/heads/{BRANCH}'],check=True)
  elif diff.returncode:raise SystemExit(diff.returncode)
  print('Verified local HEAD:',subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip())
if __name__=='__main__':main()
