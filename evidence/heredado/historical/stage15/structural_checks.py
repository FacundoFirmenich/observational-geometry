#!/usr/bin/env python3
"""Exact checks of the auxiliary geometry and the noise-bound minimizer."""
import sympy as s
import json,sys
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
checks=[]
def zero(name,v):
    if isinstance(v,s.MatrixBase): ok=all(s.simplify(z)==0 for z in v)
    else: ok=s.simplify(v)==0
    if not ok: raise AssertionError((name,v))
    checks.append(name)
q=s.pi/18;U=s.pi/6;rm=4*s.sqrt(s.pi)/3;ell=s.symbols('ell',positive=True);L=8*U*ell
zero('q_and_UMI',U-3*q);zero('r_m_squared',rm**2-32*q);zero('equi_area',L**2-s.pi*rm**2*ell**2)
# A freely acting screw isometry of Minkowski space, z-translation L.
# The derivative is the deck action on tangent vectors. The quotient loop has inverse derivative.
eta=s.diag(-1,1,1,1)
D=s.Matrix([[1,0,0,0],[0,s.cos(2*U),-s.sin(2*U),0],[0,s.sin(2*U),s.cos(2*U),0],[0,0,0,1]])
zero('screw_Lorentz_isometry',D.T*eta*D-eta);zero('orientation_preservation',D.det()-1)
zero('six_turns_rotation',D**6-s.eye(4));zero('quotient_loop_trace',s.trace(D.inv())-3)
assert D!=s.eye(4);checks.append('nontrivial_flat_quotient_holonomy')
# Optimal shared-size regularization for curvature derivative, and independent sizes.
h,d,A,B,C,delta=s.symbols('h d A B C delta',positive=True)
E=A*h**2+B*d**2+C*delta/(h**2*d)
hstar=(C*delta/A*s.sqrt(2*B/A))**s.Rational(1,5);dstar=hstar*s.sqrt(A/(2*B))
zero('optimal_h',s.diff(E,h).subs({h:hstar,d:dstar},simultaneous=True));zero('optimal_d',s.diff(E,d).subs({h:hstar,d:dstar},simultaneous=True))
Es=E.subs(d,h); hs=(3*C*delta/(2*(A+B)))**s.Rational(1,5)
zero('shared_optimal_h',s.diff(Es,h).subs(h,hs))
# scales h=d=L/3^n -> bias contracts /9, bounded error amplification increases x27
zero('triadic_bias_ratio',(h/3)**2/h**2-s.Rational(1,9));zero('triadic_noise_ratio',(h**2*d)/((h/3)**2*(d/3))-27)
zero('triadic_commutator_ratio',(h/3)**4/h**4-s.Rational(1,81))
res={'exact_checks':checks,'count':len(checks),'rotation_2U':[[str(v) for v in row] for row in D.tolist()],'flat_cylinder_trace':4,'flat_screw_trace':3,'shared_size_optimum':str(hs),'independent_h_optimum':str(hstar),'independent_d_optimum':str(dstar)}
(out/'structural_checks.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
