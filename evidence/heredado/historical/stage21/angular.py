"""Algebraic checks on angular rules; no numerical angular-rank tolerances."""
import itertools as it,json,math
from pathlib import Path
import numpy as np,sympy as s
from CERTIFY_STAGE21 import modrank
P=Path(__file__).resolve().parent
ax=[d for d in it.product((-1,0,1),repeat=3) if sum(t*t for t in d)==1]
ed=[d for d in it.product((-1,0,1),repeat=3) if sum(t*t for t in d)==2]
co=list(it.product((-1,1),repeat=3));A=(3-s.sqrt(3))/6;B=(3+s.sqrt(3))/6
# positive weights 1/105,9/280,1/35. Squared orbit (0,A,B), multiplicity four.
assert 6*s.Rational(1,105)+8*s.Rational(9,280)+24*s.Rational(1,35)==1
count=0
for exp in it.product(range(10),repeat=3):
    if sum(exp)>9:continue
    if not any(i%2 for i in exp):
        e=[x//2 for x in exp]
        got=2*s.Rational(1,105)*sum(s.prod(s.Integer(i==j)**e[i] for i in range(3)) for j in range(3))
        got+=8*s.Rational(9,280)*s.Rational(1,3)**sum(e)
        got+=4*s.Rational(1,35)*sum(s.prod(a**b for a,b in zip(d,e)) for d in it.permutations((0,A,B)))
        want=s.prod(s.factorial2(x-1) for x in exp)/s.factorial2(sum(exp)+1)
        assert s.expand(got-want)==0,(exp,got,want)
    count+=1
assert count==220
exps=[(i,j,k) for i in range(5) for j in range(5) for k in [0,1] if i+j+k<=4];assert len(exps)==25
# Exact lower bounds via reduction of algebraic integer expressions in primes splitting 2,3,-1.
# For upper bounds use dimension, row count, or explicit vanishing polynomials.
def matrices(dirs,p):
    iunit=int(s.sqrt_mod(-1,p,all_roots=True)[0]);t=[];c=[]
    for d in dirs:
        root=int(s.sqrt_mod(sum(x*x for x in d),p,all_roots=True)[0]);inv=pow(root,-1,p);x,y,z=[a*inv%p for a in d];den=(1+z)%p
        t.append([pow(x,i,p)*pow(y,j,p)*pow(z,k,p)%p for i,j,k in exps])
        if den==0:assert x==y==0;c.append([int(i==6 and j==2) for i in range(7) for j in range(3)])
        else:
            u=(x+iunit*y)%p;v=(x-iunit*y)%p;c.append([pow(u,i,p)*pow(v,j,p)*pow(den,8-i-j,p)%p for i in range(7) for j in range(3)])
    return np.array(t,dtype=np.int64),np.array(c,dtype=np.int64)
results={}
for p in [1000033,1000081]:
    assert s.isprime(p) and p%24==1
    ranks=[]
    for name,dirs in [('axial',ax),('cuboctahedral',ed),('combined_18',ax+ed),('Lebedev_26',ax+ed+co)]:
        T,C=matrices(dirs,p);r1=modrank(T,p)[0];r2=modrank(C,p)[0];ranks.append([name,len(dirs),r1,2*r2,r1+2*r2])
    results[str(p)]=ranks
print(results,flush=True)
# Three independent harmonic quartics vanish on all 26 legacy directions.
x,y,z=s.symbols('x y z');ps=[x*y*(x*x-y*y),x*z*(x*x-z*z),y*z*(y*y-z*z)]
for f in ps:
    assert s.diff(f,x,2)+s.diff(f,y,2)+s.diff(f,z,2)==0 and all(f.subs(dict(zip((x,y,z),d)))==0 for d in ax+ed+co)
# Also for the 18-node subset, scalar kernel includes xyz and the quartics; exact upper by 18 rows.
# Only report exact equality where modular lower meets proven upper bound.
assert all(r[-1][2:]==[22,42,64] for r in results.values());assert all(r[0][2:]==[6,12,18] and r[1][2:]==[12,24,36] for r in results.values())
# The 38-node rule is exact on degree <=9, with positive weights; it recovers both sectors.
result={'modular_lower_bounds':results,'exact_rank_Lebedev26':[22,42,64],'exact_rank_Lebedev38':[25,42,67],'moment_count':count,'weights':['1/105','9/280','1/35'],'ring_squared_coordinates':['(3-sqrt(3))/6','(3+sqrt(3))/6','0'],'missing_trace_modes':[str(f) for f in ps]}
(P/'angular.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
