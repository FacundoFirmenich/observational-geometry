#!/usr/bin/env python3
"""Exact rational-design certificates for grouped curvature acquisition.

No measured or simulated physical data are used. Rational configurations
are proposed deterministically, and ranks are certified over a prime field.
All matrices are explicit coefficient maps on homogeneous curvature jets.
The all-order four-ray consequence uses the prolongation lemma in the
accompanying proof, not extrapolation of the finite computations.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import platform
import time
import numpy as np

PRIME=1000003
PAIRS=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
LOOK={p:(i,1) for i,p in enumerate(PAIRS)}
LOOK.update({p[::-1]:(i,-1) for i,p in enumerate(PAIRS)})
SYM=list(it.combinations_with_replacement(range(6),2))
SYM_INDEX={p:i for i,p in enumerate(SYM)}
FOUR_RAYS=[(0,0),(1,0),(0,1),(2,3)]

def tuples(degree):
    return list(it.combinations_with_replacement(range(4),degree))

def multiplicity(indices):
    return math.factorial(len(indices))//math.prod(math.factorial(c) for c in Counter(indices).values())

def constraints(order):
    derivative=tuples(order);index={p:i for i,p in enumerate(derivative)}
    width=21*len(derivative);rows=[]
    for a in derivative:
        row=np.zeros(width,dtype=np.int64)
        for i in range(3):row[21*index[a]+SYM_INDEX[i,i+3]]=1
        rows.append(row)
    if order:
        for prefix in tuples(order-1):
            for b,c,d in it.combinations(range(4),3):
                for i in range(6):
                    row=np.zeros(width,dtype=np.int64)
                    for e,f,g in [(b,c,d),(c,d,b),(d,b,c)]:
                        q,sign=LOOK[f,g]
                        ind=index[tuple(sorted((*prefix,e)))]
                        row[21*ind+SYM_INDEX[tuple(sorted((i,q)))]]+=sign
                    rows.append(row)
    return np.asarray(rows,dtype=np.int64)

def rank_certificate(matrix,prime=PRIME):
    # Each elimination product is at most (prime-1)^2, safely below int64.
    assert prime*prime+prime<np.iinfo(np.int64).max
    a=np.asarray(matrix,dtype=np.int64).copy()%prime
    order=list(range(a.shape[0]));rank=0;pivots=[];minor=1
    for col in range(a.shape[1]):
        if rank==a.shape[0]:break
        candidates=np.flatnonzero(a[rank:,col])
        if not len(candidates):continue
        pivot=rank+int(candidates[0]);a[[rank,pivot]]=a[[pivot,rank]]
        order[rank],order[pivot]=order[pivot],order[rank]
        value=int(a[rank,col]);minor=minor*value%prime
        pivots.append(col)
        a[rank]=a[rank]*pow(value,-1,prime)%prime
        a[rank+1:]=(a[rank+1:]-a[rank+1:,col,None]*a[rank])%prime
        rank+=1
    rows=order[:rank]
    return {'rank':rank,'prime':prime,'selected_rows':rows,
            'selected_columns':pivots,'determinant_of_selected_minor_mod_prime':minor}

def screen_data(p,q):
    """Integer representatives of normalized k,s1,s2, each divided by d."""
    d=1+p*p+q*q
    k=np.array([d,2*p,2*q,1-p*p-q*q],dtype=np.int64)
    s=np.array([0,d-2*p*p,-2*p*q,-2*p],dtype=np.int64)
    t=np.array([0,-2*p*q,d-2*q*q,-2*q],dtype=np.int64)
    eta=np.diag([-1,1,1,1])
    assert int(k@eta@k)==0
    assert int(s@eta@k)==int(t@eta@k)==int(s@eta@t)==0
    assert int(s@eta@s)==int(t@eta@t)==d*d
    def wedge(a,b):return np.array([a[i]*b[j]-a[j]*b[i] for i,j in PAIRS],dtype=np.int64)
    # k_raw wedge s_raw has a common factor d. Remove it: after this
    # cancellation the angular block is d^2 times the normalized block.
    u,w=wedge(k,s),wedge(k,t)
    assert np.all(u%d==0) and np.all(w%d==0)
    u=u//d;w=w//d
    def form(a,b):return [a[i]*b[j]+(a[j]*b[i] if i!=j else 0) for i,j in SYM]
    return k,d,np.array([form(u,u),form(w,w),form(u,w)],dtype=np.int64)

def mixed_rows(order,v,p,q,prime=PRIME):
    _,_,angular=screen_data(p,q)
    derivative=np.array([multiplicity(indices)*math.prod(int(v[i]) for i in indices)%prime
                         for indices in tuples(order)],dtype=np.int64)
    return np.kron(derivative[None,:],angular%prime)%prime

def longitudinal_rows(order,p,q):
    k,_,_=screen_data(p,q)
    return mixed_rows(order,k,p,q)

def longitudinal_design(order):
    rng=np.random.default_rng(8149+order)
    available=[(p,q) for p in range(-20,21) for q in range(-20,21)]
    ids=rng.choice(len(available),(order+3)**2+4,replace=False)
    rays=[available[int(i)] for i in ids]
    return rays,np.vstack([longitudinal_rows(order,*r) for r in rays])

def digest_matrix(a):
    return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()

def check_fixed_rays(order):
    q=constraints(order);d=len(tuples(order))
    domain_certificate=rank_certificate(q)
    assert domain_certificate['rank']==21*d-(order+1)*(order+4)*(order+5)
    angular=np.vstack([screen_data(*r)[2] for r in FOUR_RAYS])
    readings=np.kron(np.eye(d,dtype=np.int64),angular)
    raw=np.vstack([q,readings])
    cert=rank_certificate(raw)
    item={'order':order,'ambient_dimension':21*d,
          'compatible_dimension':(order+1)*(order+4)*(order+5),
          'domain_constraint_certificate':domain_certificate,
          'unconstrained_four_ray_kernel_dimension':21*d-cert['rank'],
          'matrix_sha256':digest_matrix(raw),'certificate':cert}
    if order in (1,2):
        rays,optical=longitudinal_design(order)
        completed=np.vstack([raw,optical])
        item['with_longitudinal_certificate']=rank_certificate(completed)
        item['longitudinal_rays']=rays
        expected=21*d-(2 if order==2 else 0)
        assert item['with_longitudinal_certificate']['rank']==expected
        if order==2:
            fifth=screen_data(2,0)[2]
            five_completed=np.vstack([completed,np.kron(np.eye(d,dtype=np.int64),fifth)])
            item['fifth_ray']=[2,0]
            item['five_ray_with_longitudinal_certificate']=rank_certificate(five_completed)
            assert item['five_ray_with_longitudinal_certificate']['rank']==21*d
    if order==3:assert cert['rank']==21*d
    return item

def check_minimal(order):
    k=order**3+7*order**2+11*order+1
    count=(k+2)//3;q=constraints(order);rays,optical=longitudinal_design(order)
    partial=np.vstack([q,optical]);width=partial.shape[1]
    partial_cert=rank_certificate(partial)
    assert partial_cert['rank']==width-k
    rng=np.random.default_rng(2026120100+order)
    attempts=[]
    for attempt in range(20):
        configurations=[];rows=[]
        for _ in range(count):
            spatial=[int(x) for x in rng.integers(-9,10,size=3)]
            v=[20,*spatial]
            assert 20**2>sum(x*x for x in spatial)
            p,qsky=[int(x) for x in rng.integers(-20,21,size=2)]
            configurations.append({'v_integer':v,'sky_integer':[p,qsky]})
            rows.append(mixed_rows(order,v,p,qsky))
        complete=np.vstack([partial,*rows]);cert=rank_certificate(complete)
        attempts.append(cert['rank'])
        if cert['rank']==width:
            return {'order':order,'kernel_dimension':k,'supplementary_screen_count':count,
                    'minimality_lower_bound':count,'configuration_attempt':attempt,
                    'attempt_ranks':attempts,'longitudinal_rays':rays,
                    'configurations':configurations,'complete_matrix_sha256':digest_matrix(complete),
                    'partial_certificate':partial_cert,'certificate':cert}
    raise AssertionError(('No minimum screen design found',order,attempts))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--orders',type=int,nargs='*',default=[3,4,5]);args=parser.parse_args()
    start=time.perf_counter()
    result={'status':'PASS','prime':PRIME,'four_rays':FOUR_RAYS,'fixed_ray_orders':[],
            'minimum_screen_orders':[],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'software':{'Python':platform.python_version(),'NumPy':np.__version__}}
    for j in range(4):
        item=check_fixed_rays(j);result['fixed_ray_orders'].append(item)
        print(json.dumps({'fixed_ray_order':j,'remaining_dimension':item['unconstrained_four_ray_kernel_dimension']}),flush=True)
    for j in args.orders:
        item=check_minimal(j);result['minimum_screen_orders'].append(item)
        print(json.dumps({'minimum_screen_order':j,'screens':item['supplementary_screen_count'],
                          'ambient_rank':item['certificate']['rank']}),flush=True)
    result['elapsed_seconds']=time.perf_counter()-start
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','elapsed_seconds':result['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()
