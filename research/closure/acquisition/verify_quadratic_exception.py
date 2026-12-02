#!/usr/bin/env python3
"""Polynomial certificate of the exceptional five-ray minimum at j=2."""
from __future__ import annotations
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import time
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix
import verify_block_acquisition as v

HERE=Path(__file__).parent

def canonical_three():
    q=v.constraints(2)
    def raw_longitudinal(p,r):
        k,_,angular=v.screen_data(p,r)
        derivative=np.array([v.multiplicity(indices)*math.prod(int(k[i]) for i in indices)
                             for indices in v.tuples(2)],dtype=np.int64)
        return np.kron(derivative[None,:],angular)
    optical=np.vstack([raw_longitudinal(p,r) for p in range(-2,3) for r in range(-2,3)])
    k=[1,0,0,-1];s=[0,1,0,0];t=[0,0,1,0]
    def wedge(a,b):return [a[i]*b[j]-a[j]*b[i] for i,j in v.PAIRS]
    def form(a,b):return [a[i]*b[j]+(a[j]*b[i] if i!=j else 0) for i,j in v.SYM]
    u,w=wedge(k,s),wedge(k,t)
    infinite=np.array([form(u,u),form(w,w),form(u,w)],dtype=np.int64)
    angular=np.vstack([v.screen_data(0,0)[2],v.screen_data(1,0)[2],infinite])
    fixed=np.kron(np.eye(10,dtype=np.int64),angular)
    complete=np.vstack([q,optical,fixed]);certificate=v.rank_certificate(complete)
    assert certificate['rank']==204
    # The geometric theorem gives dim ker(Q,O)=59. The Q,O block has
    # exact rank151 because its mod-p lower bound meets that upper bound.
    assert v.rank_certificate(np.vstack([q,optical]))['rank']==151
    independent=sp.Matrix(complete[certificate['selected_rows']])
    basis=DomainMatrix.from_Matrix(independent).convert_to(sp.QQ).nullspace().to_Matrix().T
    assert basis.shape==(210,6)
    for col in range(6):
        factor=sp.ilcm(*[x.q for x in basis[:,col]])
        basis[:,col]=basis[:,col]*factor
        gcd=sp.igcd(*[int(x) for x in basis[:,col]])
        basis[:,col]=basis[:,col]/gcd
    # Exact Q equalities also certify no extra real or rational constraint
    # was silently discarded when the independent rows were selected mod p.
    assert sp.Matrix(complete)*basis==sp.zeros(complete.shape[0],6)
    coordinate_rows=[191,201,202,203,205,209]
    coordinate_divisors=[3,9,3,2,3,1]
    normalized=sp.Matrix(6,6,lambda a,b:basis[coordinate_rows[a],b]/coordinate_divisors[a])
    assert normalized==sp.eye(6)
    return basis,certificate

def angular_polynomial(p,q):
    d=1+p*p+q*q;k=[d,2*p,2*q,1-p*p-q*q]
    s=[0,d-2*p*p,-2*p*q,-2*p];t=[0,-2*p*q,d-2*q*q,-2*q]
    def wedge(a,b):return [sp.cancel((a[i]*b[j]-a[j]*b[i])/d) for i,j in v.PAIRS]
    def form(a,b):return [sp.expand(a[i]*b[j]+(a[j]*b[i] if i!=j else 0)) for i,j in v.SYM]
    u,w=wedge(k,s),wedge(k,t)
    return sp.Matrix([form(u,u),form(w,w),form(u,w)])

def determinant_poly(matrix,p,q):
    # A permutation sum avoids expensive fraction-field simplification.
    value=sp.Poly(0,p,q)
    for perm in it.permutations(range(matrix.rows)):
        inversions=sum(perm[i]>perm[j] for i in range(len(perm)) for j in range(i+1,len(perm)))
        term=sp.Poly((-1)**inversions,p,q)
        for i,col in enumerate(perm):term*=sp.Poly(matrix[i,col],p,q)
        value+=term
    return value.as_expr()

def main():
    start=time.perf_counter();basis,three_certificate=canonical_three()
    print('Exact canonical kernel dimension 6',flush=True)
    p,q=sp.symbols('p q')
    restricted=(sp.kronecker_product(sp.eye(10),angular_polynomial(p,q))*basis).applyfunc(sp.expand)
    evaluated=np.array(restricted.subs({p:2,q:3}),dtype=np.int64)
    selected=v.rank_certificate(evaluated)
    assert selected['rank']==4
    rows=selected['selected_rows'];cols=selected['selected_columns']
    free=[i for i in range(6) if i not in cols]
    square=restricted.extract(rows,cols)
    det=determinant_poly(square,p,q)
    assert det!=0
    polynomial_kernel=sp.zeros(6,2)
    for z,col in enumerate(free):
        polynomial_kernel[col,z]=det
        for pivot_index,pivot_col in enumerate(cols):
            replaced=sp.Matrix(square);replaced[:,pivot_index]=-restricted.extract(rows,[col])
            polynomial_kernel[pivot_col,z]=determinant_poly(replaced,p,q)
    print('Cramer polynomial kernel constructed',flush=True)
    residual=(restricted*polynomial_kernel).applyfunc(sp.expand)
    assert residual==sp.zeros(30,2)
    # The free 2x2 submatrix equals det*I2, so the two columns are
    # independent over Q(p,q). Thus all 5x5 minors vanish identically.
    for z in range(2):
        gcd=sp.Poly(polynomial_kernel[0,z],p,q)
        for i in range(1,6):gcd=sp.gcd(gcd,sp.Poly(polynomial_kernel[i,z],p,q))
        if not gcd.is_zero:
            polynomial_kernel[:,z]=polynomial_kernel[:,z].applyfunc(lambda x:sp.cancel(x/gcd.as_expr()))
    polynomial_kernel=polynomial_kernel.applyfunc(sp.factor)
    assert (restricted*polynomial_kernel).applyfunc(sp.expand)==sp.zeros(30,2)
    output={'status':'PASS','order':2,'canonical_rays':['0','1','infinity'],
            'canonical_three_kernel_dimension':6,'fourth_ray_generic_rank':4,
            'fourth_ray_kernel_dimension_lower_bound_at_every_real_p_q':2,
            'minor_rows':rows,'minor_columns':cols,'minor_determinant':str(sp.factor(det)),
            'polynomial_kernel':[[str(polynomial_kernel[i,z]) for z in range(2)] for i in range(6)],
            'exact_identity':'M(p,q) N(p,q) = 0 over Q[p,q]',
            'three_ray_certificate':three_certificate,
            'basis':[[int(x) for x in basis.row(i)] for i in range(210)],
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'elapsed_seconds':time.perf_counter()-start}
    (HERE/'quadratic_exception_certificate.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({key:output[key] for key in ['status','minor_determinant','polynomial_kernel','elapsed_seconds']},indent=2),flush=True)

if __name__=='__main__':main()
