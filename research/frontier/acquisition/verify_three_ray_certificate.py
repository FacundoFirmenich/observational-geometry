#!/usr/bin/env python3
"""Independent, standard-library-only verification of the rational certificate.

Rebuilds curvature components, the three physical screens and Bianchi rows
without importing the generation code or any base-project implementation.
Then replays the polynomial identities and every critical S pair exactly.
"""
from __future__ import annotations
from fractions import Fraction as Q
from pathlib import Path
import argparse, hashlib, itertools, json, math, platform, time

BV=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
SP=list(itertools.combinations_with_replacement(range(6),2))
ZERO=(0,0,0,0)

def index_pair(a,b):
    if a==b:return None,0
    for i,(c,d) in enumerate(BV):
        if (a,b)==(c,d):return i,1
        if (a,b)==(d,c):return i,-1
    raise AssertionError
def curvature_row(a,b,c,d):
    i,s=index_pair(a,b);j,t=index_pair(c,d);r=[Q(0)]*21
    if s*t:r[SP.index(tuple(sorted((i,j))))]=Q(s*t)
    return r
def screen_row(k,s,t):
    r=[Q(0)]*21
    for a,b,c,d in itertools.product(range(4),repeat=4):
        v=Q(s[a]*k[b]*t[c]*k[d])
        if v:
            u=curvature_row(a,b,c,d)
            r=[x+v*y for x,y in zip(r,u)]
    return r
def rank(rows):
    rows=[r[:] for r in rows];n=0
    for c in range(len(rows[0])):
        candidates=[i for i in range(n,len(rows)) if rows[i][c]]
        if not candidates:continue
        q=candidates[0];rows[n],rows[q]=rows[q],rows[n]
        s=rows[n][c];rows[n]=[a/s for a in rows[n]]
        for i in range(n+1,len(rows)):
            s=rows[i][c]
            if s:rows[i]=[a-s*b for a,b in zip(rows[i],rows[n])]
        n+=1
        if n==len(rows):break
    return n

def deserialize(f):return {(int(p),tuple(e)):Q(c) for p,e,c in f}
def term_key(k):
    p,e=k;return (sum(e),*(-x for x in e[::-1]),-p)
def lt(f):return max(f,key=term_key)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def max_exp(a,b):return tuple(max(x,y) for x,y in zip(a,b))
def divisible(a,b):return all(x>=y for x,y in zip(a,b))
def axpy(f,g,shift,scale):
    for (p,e),c in g.items():
        k=p,tuple(a+b for a,b in zip(e,shift));f[k]=f.get(k,Q(0))+scale*c
        if not f[k]:del f[k]
def remainder(f,basis):
    work=f.copy();out={}
    while work:
        k=lt(work);p,e=k
        matches=[g for g in basis if lt(g)[0]==p and divisible(e,lt(g)[1])]
        if matches:
            g=matches[0];a=lt(g);axpy(work,g,sub(e,a[1]),-work[k]/g[a])
        else:out[k]=work.pop(k)
    return out
def spoly(f,g):
    a,b=lt(f),lt(g);assert a[0]==b[0]
    m=max_exp(a[1],b[1]);out={}
    axpy(out,f,sub(m,a[1]),1/f[a]);axpy(out,g,sub(m,b[1]),-1/g[b]);return out

def check_inputs(cert):
    B=[[Q(x) for x in row] for row in cert['angular_kernel_basis']]
    assert len(B)==21 and all(len(row)==11 for row in B)
    algebraic=[Q(0)]*21
    for a in range(3):algebraic[SP.index((a,a+3))]=1
    screens=[([1,0,0,1],[0,1,0,0],[0,0,1,0]),
             ([1,1,0,0],[0,0,0,-1],[0,0,1,0]),
             ([1,0,0,-1],[0,1,0,0],[0,0,1,0])]
    rows=[algebraic]
    for k,s,t in screens:
        eta=lambda u,v:-u[0]*v[0]+sum(u[i]*v[i] for i in range(1,4))
        assert eta(k,k)==eta(k,s)==eta(k,t)==eta(s,t)==0
        assert eta(s,s)==eta(t,t)==1 and k[0]>0
        rows.extend([screen_row(k,s,s),screen_row(k,t,t),screen_row(k,s,t)])
    assert rank(rows)==10 and rank(B)==11
    assert all(sum(r[i]*B[i][p] for i in range(21))==0 for r in rows for p in range(11))
    generators=[]
    for a,b,c in itertools.combinations(range(4),3):
        for u,v in BV:
            f={}
            for derivative,y,z in [(a,b,c),(b,c,a),(c,a,b)]:
                row=curvature_row(u,v,y,z);exponent=tuple(int(i==derivative) for i in range(4))
                for p in range(11):
                    value=sum(row[i]*B[i][p] for i in range(21))
                    if value:f[p,exponent]=f.get((p,exponent),Q(0))+value
            f={k:v for k,v in f.items() if v}
            if f:generators.append(f)
    assert generators==[deserialize(f) for f in cert['input_generators']]
    return generators

def verify(cert):
    generators=check_inputs(cert);basis=[deserialize(f) for f in cert['groebner_basis']]
    for n,(g,h) in enumerate(zip(basis,cert['derivation_history'])):
        o=h['origin']
        if o['type']=='input':f=generators[o['index']].copy()
        else:
            a,b=o['indices'];assert a<n and b<n;f=spoly(basis[a],basis[b])
        for i,e,c in h['reductions']:
            assert i<n;axpy(f,basis[i],tuple(e),Q(c))
        f={k:Q(h['normalization'])*v for k,v in f.items()}
        assert f==g
    assert all(not remainder(f,basis) for f in generators)
    s_count=0
    for i,g in enumerate(basis):
        for f in basis[:i]:
            if lt(f)[0]==lt(g)[0]:assert not remainder(spoly(f,g),basis);s_count+=1
    minimum={}
    for p in range(11):
        exponents=sorted({lt(g)[1] for g in basis if lt(g)[0]==p},key=lambda e:(sum(e),e))
        small=[]
        for e in exponents:
            if not any(divisible(e,a) for a in small):small.append(e)
        minimum[str(p)]=[list(e) for e in small]
    assert minimum==cert['hilbert']['minimal_leading_monomials']
    numerator={}
    for exps in minimum.values():
        # Direct inclusion-exclusion over all subsets, distinct from generation.
        for mask in range(1<<len(exps)):
            m=ZERO;sign=1
            for i,e in enumerate(exps):
                if mask>>i&1:m=max_exp(m,e);sign=-sign
            n=sum(m);numerator[n]=numerator.get(n,0)+sign
    numerator={n:v for n,v in numerator.items() if v}
    assert numerator=={int(k):v for k,v in cert['hilbert']['numerator_over_one_minus_t_power_four'].items()}
    assert numerator=={0:11,1:-20,2:6,3:1,4:3,7:-1}
    q=[11,2,-1,-3,-2,-1];p=[0]*8
    for n,c in enumerate(q):p[n]+=c;p[n+1]-=2*c;p[n+2]+=c
    assert {n:c for n,c in enumerate(p) if c}==numerator
    assert sum(q)==6 and sum((1-n)*c for n,c in enumerate(q))==28
    counts=[]
    for degree in range(16):
        count=0
        for p in range(11):
            for a in range(degree+1):
                for b in range(degree-a+1):
                    for c in range(degree-a-b+1):
                        e=(a,b,c,degree-a-b-c)
                        if not any(divisible(e,v) for v in minimum[str(p)]):count+=1
        expected=sum(v*math.comb(degree-n+3,3) for n,v in numerator.items() if degree>=n)
        assert count==expected;counts.append(count)
    assert counts==cert['hilbert']['dimensions_orders_0_through_15']
    assert all(counts[j]==6*j+28 for j in range(4,16))
    return {'physical_screens_verified':3,'angular_rank':10,'angular_kernel_dimension':11,
            'bianchi_generators':len(generators),'groebner_elements':len(basis),'all_s_pairs':s_count,
            'hilbert_numerator':[11,2,-1,-3,-2,-1],'hilbert_denominator_power':2,
            'all_order_consequence':'h_j = 6*j+28 for every j>=4',
            'independent_standard_monomial_counts_0_through_15':counts}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('certificate',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    start=time.perf_counter();raw=args.certificate.read_bytes();cert=json.loads(raw);result=verify(cert)
    result.update({'status':'PASS','review_status':'Independent implementation over Q; all polynomial certificate identities verified.',
                   'certificate':str(args.certificate),'certificate_sha256_before':hashlib.sha256(raw).hexdigest(),
                   'certificate_sha256_after':hashlib.sha256(args.certificate.read_bytes()).hexdigest(),
                   'verifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'Python':platform.python_version(),'elapsed_seconds':time.perf_counter()-start})
    assert result['certificate_sha256_before']==result['certificate_sha256_after']
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
