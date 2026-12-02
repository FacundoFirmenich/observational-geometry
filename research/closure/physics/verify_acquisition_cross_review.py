#!/usr/bin/env python3
"""Independent checks of the quadratic obstruction; no j=3 elimination.

The supplied rational B is a proof object. Only its serialized coordinates
are read; no acquisition-author program is imported or executed.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "acquisition"
OUT = ROOT / "acquisition_cross_review"
PAIRS = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
CP = list(itertools.combinations_with_replacement(range(6),2))
DER = list(itertools.combinations_with_replacement(range(4),2))
INDEX = {(uv,ab):21*i+j for i,uv in enumerate(DER) for j,ab in enumerate(CP)}
PRIME = 1000003


def bivector(a,b):
    if a==b:
        return None,0
    if (a,b) in PAIRS:
        return PAIRS.index((a,b)),1
    return PAIRS.index((b,a)),-1


def constraints():
    rows=[]
    for uv in DER:
        row=[0]*210
        for a in range(3):
            row[INDEX[(uv,(a,a+3))]]+=1
        rows.append(row)
    for i in range(4):
        for a,b,c in itertools.combinations(range(4),3):
            for P in range(6):
                row=[0]*210
                for d,e,f in [(a,b,c),(b,c,a),(c,a,b)]:
                    Q,sign=bivector(e,f)
                    row[INDEX[(tuple(sorted((i,d))),tuple(sorted((P,Q))))]]+=sign
                rows.append(row)
    return sp.Matrix(rows)


def wedge(x,y):
    return [x[a]*y[b]-x[b]*y[a] for a,b in PAIRS]


def screen_rows(u,w):
    def row(x,y):
        return [x[a]*y[b] if a==b else x[a]*y[b]+x[b]*y[a] for a,b in CP]
    return sp.Matrix([row(u,u),row(w,w),row(u,w)])


def modular_certificate(matrix):
    A=np.array(matrix.tolist(),dtype=np.int64)%PRIME
    identities=np.arange(A.shape[0])
    selected_rows=[];selected_columns=[];r=0
    for c in range(A.shape[1]):
        available=np.flatnonzero(A[r:,c])
        if not len(available):
            continue
        pivot=r+int(available[0])
        A[[r,pivot]]=A[[pivot,r]]
        identities[[r,pivot]]=identities[[pivot,r]]
        selected_rows.append(int(identities[r]));selected_columns.append(c)
        A[r,c:]=(A[r,c:]*pow(int(A[r,c]),-1,PRIME))%PRIME
        if r+1<A.shape[0]:
            A[r+1:,c:]=(A[r+1:,c:]-A[r+1:,c,None]*A[r,None,c:])%PRIME
        r+=1
        if r==min(A.shape):
            break
    square=np.array(matrix.extract(selected_rows,selected_columns).tolist(),dtype=np.int64)%PRIME
    determinant=1
    for c in range(r):
        pivot=c+int(np.flatnonzero(square[c:,c])[0])
        if pivot!=c:
            square[[c,pivot]]=square[[pivot,c]];determinant=-determinant
        value=int(square[c,c]);determinant=determinant*value%PRIME
        if c+1<r:
            multipliers=(square[c+1:,c]*pow(value,-1,PRIME))%PRIME
            square[c+1:,c:]=(square[c+1:,c:]-multipliers[:,None]*square[c,None,c:])%PRIME
    return {"rank_lower_bound":r,"prime":PRIME,"selected_rows":selected_rows,
            "selected_columns":selected_columns,"minor_determinant_mod_prime":determinant}


def main():
    OUT.mkdir(exist_ok=True)
    files=[SOURCE/"quadratic_exception_certificate.json"]
    before={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    data=json.loads(files[0].read_text())
    B=sp.Matrix(data["basis"])
    assert B.shape==(210,6)
    coord_rows=[191,201,202,203,205,209]
    divisors=[3,9,3,2,3,1]
    assert sp.Matrix(6,6,lambda a,b:B[coord_rows[a],b]/divisors[a])==sp.eye(6)
    C=constraints()
    assert C*B==sp.zeros(C.rows,6)
    bianchi_certificate=modular_certificate(C)
    assert bianchi_certificate["rank_lower_bound"]==84

    p,q=sp.symbols("p q",real=True)
    d=1+p*p+q*q
    k=sp.Matrix([d,2*p,2*q,1-p*p-q*q])
    s=sp.Matrix([0,d-2*p*p,-2*p*q,-2*p])
    t=sp.Matrix([0,-2*p*q,d-2*q*q,-2*q])
    g=sp.diag(-1,1,1,1)
    assert sp.expand((k.T*g*k)[0])==0
    assert all(sp.expand(v)==0 for v in [(s.T*s)[0]-d*d,(t.T*t)[0]-d*d,
                                        (s.T*t)[0],(k.T*s)[0],(k.T*t)[0]])
    u=[sp.div(sp.Poly(v,p,q),sp.Poly(d,p,q)) for v in wedge(k,s)]
    w=[sp.div(sp.Poly(v,p,q),sp.Poly(d,p,q)) for v in wedge(k,t)]
    assert all(rem.is_zero for quotient,rem in u+w)
    u=[quotient.as_expr() for quotient,rem in u]
    w=[quotient.as_expr() for quotient,rem in w]
    A=screen_rows(u,w).applyfunc(sp.expand)
    assert max(sp.Poly(v,p,q).total_degree() for v in A)<=4
    M=sp.kronecker_product(sp.eye(10),A)*B
    M=M.applyfunc(sp.expand)

    # Verify the full longitudinal polynomial, not just finitely many rays.
    O=sp.zeros(3,210)
    for n,(a,b) in enumerate(DER):
        O[:,21*n:21*(n+1)]=(1 if a==b else 2)*k[a]*k[b]*A
    assert (O*B).applyfunc(sp.expand)==sp.zeros(3,6)

    # Verify the other three canonical coefficient blocks.
    infinite=screen_rows(wedge([1,0,0,-1],[0,1,0,0]),
                         wedge([1,0,0,-1],[0,0,1,0]))
    angular=sp.Matrix.vstack(A.subs({p:0,q:0}),A.subs({p:1,q:0}),infinite)
    fixed=sp.kronecker_product(sp.eye(10),angular)
    assert fixed*B==sp.zeros(90,6)
    optical=sp.Matrix.vstack(*[O.subs({p:a,q:b}) for a in range(-2,3) for b in range(-2,3)])
    complete=sp.Matrix.vstack(C,optical,fixed)
    certificate=modular_certificate(complete)
    assert certificate["rank_lower_bound"]==204
    assert certificate["minor_determinant_mod_prime"]!=0

    rho=p*p+q*q
    N=sp.Matrix([[rho-2*p+1,-3*(rho-1)],[0,2*q],
                 [rho-1,-3*(rho+2*p+1)],[2*q,0],[0,2*q],[0,12*p]])
    assert (M*N).applyfunc(sp.expand)==sp.zeros(30,2)
    assert N.extract([1,3],[0,1]).det()==-4*q*q
    square=M.extract([0,1,2,3],[0,1,2,4])
    determinant=0
    for perm in itertools.permutations(range(4)):
        inversions=sum(perm[a]>perm[b] for a in range(4) for b in range(a+1,4))
        determinant+=(-1)**inversions*math.prod(square[a,perm[a]] for a in range(4))
    expected=4608*p*q**3*rho*(rho-2*p+1)*(31*p*p-4*p-41*q*q-41)
    assert sp.Poly(determinant-expected,p,q).is_zero

    # Symbolic conformal obstruction: coefficients of ell(k) and Q(k).
    j=sp.symbols("j",integer=True,positive=True)
    record={
        "status":"completed","all_passed":True,
        "input_sha256_before":before,
        "input_sha256_after":{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "canonical_basis_rank":6,"Bianchi_residual_exact_zero":True,
        "Bianchi_rank_certificate":bianchi_certificate,
        "full_longitudinal_polynomial_residual_exact_zero":True,
        "canonical_three_coefficient_residual_exact_zero":True,
        "canonical_kernel_exact_dimension":6,"canonical_rank_certificate":certificate,
        "MN_polynomial_identity_exact_zero":True,
        "N_columns_minor":"-4*q^2",
        "M_four_by_four_minor":str(sp.factor(expected)),
        "angular_degree_at_most":4,
        "rational_screens_and_wedge_cancellation_exact":True,
        "non_claims":["No order-three elimination was performed.",
                      "Unisolvence and prolongation are proved analytically in REVIEW_ACQUISITION.md.",
                      "Numerical coefficient singular values are outside this review scope.",
                      "The rational B proof object was independently checked; author scripts were not imported or executed."],
    }
    assert record["input_sha256_before"]==record["input_sha256_after"]
    (OUT/"checks.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:record[k] for k in ["all_passed","canonical_kernel_exact_dimension",
                                          "MN_polynomial_identity_exact_zero","angular_degree_at_most"]},indent=2))


if __name__=="__main__":
    main()
