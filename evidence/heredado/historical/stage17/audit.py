import hashlib,json,math,csv,itertools as it
from pathlib import Path
import numpy as np
import sympy as sp
from design import D,SYM,PAIRS,norm2,area2,rank_mod,raw
z=np.load('matrices.npz');q,b=z['Q'],z['B'];assert q.shape==(260,420) and b.shape==(420,224) and np.max(np.abs(q@b))==0
# Independently form contractions via full symmetric tensors and explicit index sums.
T=np.zeros((4,4,4,6,6,224),dtype=np.int64)
for k,a in enumerate(D):
 for s in set(it.permutations(a)):
  for n,(i,j) in enumerate(SYM):T[(*s,i,j)]=T[(*s,j,i)]=b[21*k+n]
md=[];mp=[]
for v in z['Vd']:
 assert norm2(v)>0
 X=np.einsum('a,b,c,abcijk->ijk',v,v,v,T,optimize=True);md.extend(X[i,j] for i,j in SYM)
for v,p in zip(z['Vp'],z['Pp']):
 assert norm2(v)>0 and area2(p)>0 and np.dot(p[:3],p[3:])==0
 X=np.einsum('a,b,c,abcijk,j->ik',v,v,v,T,p,optimize=True);mp.extend(X)
assert np.array_equal(md,z['MD']) and np.array_equal(mp,z['MP'])
cert=json.load(open('certificate.json'));summary={'max_QB_residual':int(np.max(abs(q@b))),'exact_contractions_equal':True,'minor_certificates':{}}
for p in [1000003,1000033]:
 assert sp.isprime(p)
 result={}
 for name,A in [('constraints',q),('basis',b),('12_directions',z['MD']),('38_pairs',z['MP'][:228])]:
  k=rank_mod(A,p);rows=k['pivot_rows'];cols=k['pivot_columns'];minor=A[np.ix_(rows,cols)];d=rank_mod(minor.T,p);assert d['rank']==k['rank'] and d['det_mod_p']!=0
  result[name]={'rank':k['rank'],'minor_determinant_mod_prime':d['det_mod_p'],'minor_rows':rows,'minor_columns':cols}
 summary['minor_certificates'][str(p)]=result
# The parent report is reserved in the private manuscript archive.
summary['parent_report_sha256_recorded_not_rechecked']='c9123a44058bc69ae0720338df22f4966e19e24189c925c1639b443b199034d3'
# Independently verify the piecewise extremizer for ||F''||<=1 on unit gap.
t=sp.symbols('t',real=True);q1=t*t/2;q2=sp.Rational(1,32)+(t-sp.Rational(1,4))/4-(t-sp.Rational(1,4))**2/2
assert q1.subs(t,sp.Rational(1,4))==q2.subs(t,sp.Rational(1,4));assert sp.diff(q1,t).subs(t,sp.Rational(1,4))==sp.diff(q2,t).subs(t,sp.Rational(1,4));assert q2.subs(t,sp.Rational(1,2))==sp.Rational(1,16);assert sp.diff(q2,t).subs(t,sp.Rational(1,2))==0
summary['sharp_unit_gap_constants']={'first_derivative':'1/2','second_derivative':'1/16'}
a=json.load(open('run1/wave.json'));c=json.load(open('run2/wave.json'));assert a['symbolic']==c['symbolic'];summary['max_ribbon_theta_difference']=max(abs(x['theta_end']-y['theta_end']) for x,y in zip(a['ribbons'],c['ribbons']));summary['max_ribbon_holonomy_flux_residual']=max(x['holonomy_flux_residual'] for y in [a,c] for x in y['ribbons']);summary['max_raychaudhuri_residual']=max(abs(x['raychaudhuri_residual']) for y in [a,c] for x in y['ribbons']);summary['max_jacobi_determinant_residual']=max(x['jacobi_determinant_error'] for y in [a,c] for x in y['ribbons']);
r1=list(csv.DictReader(open('run1/jet_convergence.csv')));r2=list(csv.DictReader(open('run2/jet_convergence.csv')));assert len(r1)==len(r2)==72;summary['convergence_rows']=len(r1);summary['max_relative_error_difference_between_runs']=max(abs(float(x['relative_error'])-float(y['relative_error'])) for x,y in zip(r1,r2));
summary['max_exact_jet_reconstruction_error']=max(float(x['relative_error']) for x in r1+r2 if x['mode']=='exact_third_jet');summary['inverse_norm_improvement']=cert['condition_pairs'][0][2]/cert['condition_pairs'][-1][2];summary['condition_improvement']=cert['condition_pairs'][0][1]/cert['condition_pairs'][-1][1]
Path('audit.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='minor_certificates'},indent=2));print({p:{k:(v['rank'],v['minor_determinant_mod_prime']) for k,v in s.items()} for p,s in summary['minor_certificates'].items()})
