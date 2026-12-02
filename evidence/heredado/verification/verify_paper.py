#!/usr/bin/env python3
"""Exact finite identity audit; no observations or randomly generated inputs."""
from pathlib import Path
import hashlib
import json
import platform
import sys
import time
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'verification' / 'results.json'
started = time.monotonic()
checks = []

def verify(name, expr):
    residual = sp.simplify(expr)
    ok = residual == 0
    checks.append({'name': name, 'passed': bool(ok), 'residual': str(residual)})
    if not ok:
        raise AssertionError((name, residual))

def condition(name, yes):
    checks.append({'name': name, 'passed': bool(yes)})
    if not yes:
        raise AssertionError(name)

# The squared tangent representation avoids a branch ambiguity at t=0.
t = sp.symbols('t', positive=True)
v = sp.series(sp.tan(3*t/4)*sp.tan(t/4)**3, t, 0, 10).removeO()
excess = sp.series(4*sp.atan(sp.sqrt(v)), t, 0, 8).removeO()
verify('equilateral_spherical_excess_t2_t4_t6', excess-sp.sqrt(3)*(t**2/4+t**4/32+t**6/240))
for power, expected in [(2,sp.sqrt(3)/20),(4,sp.sqrt(3)/2464),(6,sp.sqrt(3)/174000)]:
    local = {2:sp.sqrt(3)/4,4:sp.sqrt(3)/32,6:sp.sqrt(3)/240}[power]
    verify('tail_coefficient_'+str(power),local/(3**power-4)-expected)
U=sp.pi/6
rm=4*sp.sqrt(sp.pi)/3
verify('UMI_equiareality',(8*U)**2-sp.pi*rm**2)

x=sp.symbols('x', real=True)
for degree in range(1,33):
    p=sp.legendre(degree,x)
    a=degree*sp.Rational(1,2)**degree*sp.binomial(2*degree,degree)
    reconstruction=a*x**(degree-1)
    for k in range(1,(degree-1)//2+1):
        denominator=sp.prod(2*degree-2*j-1 for j in range(k))
        c=(-1)**k*sp.binomial(degree-1,2*k)*sp.factorial2(2*k-1)/denominator
        condition(f'odd_denominator_{degree}_{k}',sp.denom(c)%2==1)
        reconstruction+=a*c*x**(degree-1-2*k)
    verify(f'Legendre_derivative_coefficients_{degree}',sp.diff(p,x)-reconstruction)
    verify(f'Legendre_integral_multiplier_{degree}',degree*(degree+1)*sp.integrate(p,(x,x,1))-(1-x*x)*sp.diff(p,x))
    condition(f'nonzero_at_one_half_{degree}',sp.diff(p,x).subs(x,sp.Rational(1,2))!=0)
    condition(f'nonzero_at_sqrt_three_half_{degree}',sp.simplify(sp.diff(p,x).subs(x,sp.sqrt(3)/2))!=0)
    verify(f'complement_parity_{degree}',sp.diff(p,x).subs(x,-x)-(-1)**(degree+1)*sp.diff(p,x))
    condition(f'hemisphere_kernel_{degree}',(sp.diff(p,x).subs(x,0)==0)==(degree%2==0))

# Product curvature checked from Christoffel symbols in a general local
# isothermal chart.  No field equation is used in this curvature calculation.
tt,zz,u,w=sp.symbols('t z u v', real=True)
coords=(tt,zz,u,w)
f=sp.Function('f')(u,w)
g=sp.diag(-1,1,sp.exp(2*f),sp.exp(2*f))
gi=g.inv()
Gamma=[[[sp.simplify(sum(gi[a,d]*(sp.diff(g[d,c],coords[b])+sp.diff(g[d,b],coords[c])-sp.diff(g[b,c],coords[d])) for d in range(4))/2) for c in range(4)] for b in range(4)] for a in range(4)]
Ric=sp.zeros(4)
for b in range(4):
    for d in range(4):
        Ric[b,d]=sp.simplify(sum(sp.diff(Gamma[a][b][d],coords[a])-sp.diff(Gamma[a][b][a],coords[d])+sum(Gamma[a][a][c]*Gamma[c][b][d]-Gamma[a][d][c]*Gamma[c][b][a] for c in range(4)) for a in range(4)))
K=-sp.exp(-2*f)*(sp.diff(f,u,2)+sp.diff(f,w,2))
scalar=sp.simplify(sum(gi[a,b]*Ric[a,b] for a in range(4) for b in range(4)))
verify('product_scalar_curvature',scalar-2*K)
Ein=sp.simplify(Ric-scalar*g/2)
expected=sp.diag(K,-K,0,0)
for a in range(4):
    for b in range(4):
        verify(f'product_Einstein_{a}_{b}',Ein[a,b]-expected[a,b])

B=sp.zeros(4)
B[2,3]=K*sp.exp(2*f)
B[3,2]=-B[2,3]
Bup=gi*B*gi
I=sp.simplify(sum(B[a,b]*Bup[a,b] for a in range(4) for b in range(4))/2)
verify('magnetic_invariant',I-K*K)
# Magnetic branch K>0 is an explicit analytic hypothesis: sqrt(I)=K.
tensor=sp.simplify(B*gi*B.T/K-K*g)
for a in range(4):
    for b in range(4):
        verify(f'common_action_Einstein_{a}_{b}',tensor[a,b]-Ein[a,b])
for b in range(4):
    divergence=sp.simplify(sum(sp.diff(sp.simplify(sp.exp(2*f)*Bup[a,b]/K),coords[a]) for a in range(4))/sp.exp(2*f))
    verify(f'nonlinear_Maxwell_{b}',divergence)

# Exact variation test for independent diagonal inverse-metric entries.
e0,e1,e2,e3,b0=sp.symbols('e0 e1 e2 e3 b0', positive=True)
inv_entries=(-e0,e1,e2,e3)
det_volume=1/sp.sqrt(e0*e1*e2*e3)
n=b0*sp.sqrt(e2*e3)
Lm_volume=-n*det_volume
target=(n/e0,-n/e1,0,0)
for idx,var in enumerate((e0,e1,e2,e3)):
    derivative=sp.diff(Lm_volume,var)*(-1 if idx==0 else 1)
    verify(f'independent_metric_variation_{idx}',-2*derivative/det_volume-target[idx])

sources={}
for path in sorted(ROOT.rglob('*.tex'))+sorted(ROOT.glob('*.bib'))+[Path(__file__).resolve()]:
    sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
result={
    'status':'passed', 'checks_count':len(checks), 'checks':checks,
    'elapsed_seconds':round(time.monotonic()-started,6),
    'python':platform.python_version(), 'sympy':sp.__version__,
    'source_sha256':sources,
    'scope':'Finite exact symbolic identities. Analytic theorems require the written proofs. No observations, random inputs, or synthetic measurements.',
    'magnetic_branch_hypothesis':'K>0; the square root is replaced by K only under this hypothesis.'
}
OUTPUT.parent.mkdir(parents=True,exist_ok=True)
OUTPUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'status':result['status'],'checks_count':len(checks),'elapsed_seconds':result['elapsed_seconds'],'output':str(OUTPUT)}))
