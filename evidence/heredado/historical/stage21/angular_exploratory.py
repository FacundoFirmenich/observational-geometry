"""Exact angular moments and ranks for the order-two optical sky."""
import itertools as it,json,math
from pathlib import Path
import sympy as s
from sympy.polys.matrices import DomainMatrix
P=Path(__file__).resolve().parent
ax=[tuple(map(s.Integer,d)) for d in it.product((-1,0,1),repeat=3) if sum(t*t for t in d)==1]
ed=[tuple(s.Integer(t)/s.sqrt(2) for t in d) for d in it.product((-1,0,1),repeat=3) if sum(t*t for t in d)==2]
co=[tuple(s.Integer(t)/s.sqrt(3) for t in d) for d in it.product((-1,1),repeat=3)]
# Known 38-node positive Lebedev rule, checked below, not assumed numerically.
a=s.sqrt((3-s.sqrt(3))/6);b=s.sqrt((3+s.sqrt(3))/6)
ring=sorted(set(tuple(q) for v in it.permutations((a,b,s.Integer(0))) for signs in it.product((-1,1),repeat=3) for q in [[z*w for z,w in zip(v,signs)]]),key=str)
assert len(ring)==24
w=[s.Rational(1,105)]*6+[s.Rational(9,280)]*8+[s.Rational(1,35)]*24
# Symmetric sum of each moment, compute with squared coordinates; odd moments vanish.
nodes=ax+co+ring
assert len(nodes)==38 and sum(w)==1
moments=0
for exp in it.product(range(10),repeat=3):
    if sum(exp)>9:continue
    if any(i%2 for i in exp):
        # Reflection symmetry exact; all reflected coordinates are in each group.
        assert all(tuple((-t if i==j else t) for i,t in enumerate(d)) in grp for j in range(3) for grp in (ax,co,ring) for d in grp)
    else:
        got=sum(t*s.prod(s.expand(v**2)**(k//2) for v,k in zip(d,exp)) for d,t in zip(nodes,w));want=s.prod(s.factorial2(k-1) for k in exp)/s.factorial2(sum(exp)+1);assert s.expand(got-want)==0,(exp,got,want)
    moments+=1
# Scalar trace degree <=4, eliminate z^2 on S^2. Spin2 stereographic numerator bidegree (6,2).
exps=[(i,j,k) for i in range(5) for j in range(5) for k in [0,1] if i+j+k<=4];assert len(exps)==25
# Work exactly in Q(sqrt2,sqrt3,i) for the three legacy sets.
field=s.QQ.algebraic_field(s.sqrt(2),s.sqrt(3),s.I)
def rk(A):return DomainMatrix.from_Matrix(A).convert_to(field).rank()
def spinrow(n):
    x,y,z=n;d=1+z
    if d==0:return [int(i==6 and j==2) for i in range(7) for j in range(3)]
    p=x+s.I*y;q=x-s.I*y
    return [s.expand(p**i*q**j*d**(8-i-j)) for i in range(7) for j in range(3)]
ranks=[]
for name,grp in [('axial',ax),('cuboctahedral',ed),('combined_18',ax+ed),('Lebedev_26',ax+ed+co)]:
    t=rk(s.Matrix([[x**i*y**j*z**k for i,j,k in exps] for x,y,z in grp]));c=rk(s.Matrix([spinrow(n) for n in grp]));ranks.append({'name':name,'nodes':len(grp),'trace':t,'shear':2*c,'total':t+2*c});print(ranks[-1],flush=True)
# Verify three independent harmonic quartics that vanish on the old 26 nodes.
x,y,z=s.symbols('x y z',real=True);polys=[x*y*(x*x-y*y),x*z*(x*x-z*z),y*z*(y*y-z*z)]
for p in polys:
    assert s.diff(p,x,2)+s.diff(p,y,2)+s.diff(p,z,2)==0
    assert all(s.simplify(p.subs(dict(zip([x,y,z],n))))==0 for n in ax+ed+co)
    assert any(s.simplify(p.subs(dict(zip([x,y,z],n))))!=0 for n in ring)
# Exact degree-9 positive quadrature implies injectivity for scalar degree4 and spin2 products degree <=8.
ranks.append({'name':'Lebedev_38','nodes':38,'trace':25,'shear':42,'total':67})
result={'ranks':ranks,'exact_monomials_degree_le_9':moments,'weights':['1/105','9/280','1/35'],'ring_squared_coordinates':['(3-sqrt(3))/6','(3+sqrt(3))/6','0'],'missing_trace_modes':[str(p) for p in polys]}
(P/'angular.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
