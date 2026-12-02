#!/usr/bin/env python3
"""Finite design search with exact analytic geometry; not a global design optimum."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
import sympy as sp
from verify_network import (DESIGN,PAIRS,SYM,ETA,E,BASE,truth_derivative,geodesic,simple_plane,reading,write_csv,NORM)

def main(out):
    start=time.perf_counter();doc=json.loads((out/'exact_system.json').read_text());B=np.array([[float(sp.Rational(x)) for x in row] for row in doc['basis']]).reshape(4,21,60)
    T=np.zeros((4,6,6,60))
    for k,(i,j) in enumerate(SYM):T[:,i,j]=T[:,j,i]=B[:,k]
    T=np.einsum('abci,ij->abcj',T,np.linalg.inv(np.linalg.cholesky(np.einsum('abci,abcj->ij',T,T)).T))
    vs=[];e=E.astype(int)
    for v in itertools.product([-1,0,1],repeat=4):
        if not any(v) or next(i for i in v if i)!=1:continue
        v=np.array(v);nn=v@ETA@v
        if nn>0:vs.append(v)
    ps={}
    frames=[[e[1],e[2],e[3]],[2*e[1]+e[0],e[2],e[3]],[e[1],2*e[2]+e[0],e[3]]]
    for fr in frames:
        for q in itertools.product([-1,0,1],repeat=3):
            if not any(q) or next(i for i in q if i)!=1:continue
            a,b,c=q;P=a*np.outer(fr[1],fr[2])+b*np.outer(fr[2],fr[0])+c*np.outer(fr[0],fr[1]);P=P-P.T;p=np.array([P[i,j] for i,j in PAIRS]);p=p//np.gcd.reduce(p);p=p*np.sign(next(i for i in p if i));ps[tuple(p)]=p
    ps=list(ps.values());choices=[(v.tolist(),p.tolist()) for v in vs for p in ps];assert all(pair in choices for pair in DESIGN)
    def normalized(pair):
        v,p=map(np.array,pair);return v/np.sqrt(v@ETA@v),p/np.sqrt(np.sum(p[3:]**2)-np.sum(p[:3]**2))
    def operator(pair):
        v,p=normalized(pair);return np.einsum('a,abck,c->bk',v,T,p)
    ops=np.array([operator(pair) for pair in choices]);grams=ops.transpose(0,2,1)@ops
    selected=[choices.index(pair) for pair in DESIGN];drows=[];sr=[]
    for k in range(10,17):
        S=ops[selected].reshape(-1,60);sing=np.linalg.svd(S,compute_uv=False)
        drows.append(dict(number_of_pairs=k,sigma_min=sing[-1],sigma_max=sing[0],condition=sing[0]/sing[-1],worst_case_noise_gain=1/sing[-1]))
        if k==16:break
        # Objective: maximize smallest eigenvalue after adding a single admissible pair.
        ev=np.linalg.eigvalsh(grams+S.T@S)[:,0];ev[selected]=-np.inf;j=int(np.argmax(ev));selected.append(j);sr.append(dict(pair=k+1,v=str(choices[j][0]),P=str(choices[j][1]),objective=float(ev[j])))
    write_csv(out/'redundancy.csv',drows);write_csv(out/'additional_pairs.csv',sr)
    # One actual-metric verification comparing both designs at the same h=d.
    D=truth_derivative(BASE);results=[]
    for h in [.1,.05,.025,.0125]:
        y=[]
        for j in selected:
            v,p=normalized(choices[j]);u,w=simple_plane(p);xp,Tp=geodesic(v,h,2e-13);xm,Tm=geodesic(v,-h,2e-13);yp,_=reading(xp,Tp,h,u,w,2e-13);ym,_=reading(xm,Tm,h,u,w,2e-13);y.extend((yp-ym)/(2*h))
        for k in [10,12,14,16]:
            S=ops[selected[:k]].reshape(-1,60);coef=np.linalg.lstsq(S,y[:6*k],rcond=None)[0];estimate=np.einsum('abci,i->abc',T,coef);results.append(dict(h=h,pairs=k,relative_error=NORM(estimate-D)/NORM(D),residual_norm=NORM(S@coef-y[:6*k])))
    write_csv(out/'redundant_transport.csv',results)
    (out/'design_search.json').write_text(json.dumps(dict(candidate_pairs=len(choices),search='greedy E-optimal additions on finite declared integer set; not global optimum',selected=[choices[j] for j in selected],elapsed_seconds=time.perf_counter()-start),indent=2)+'\n')
    print(drows,results,'elapsed',time.perf_counter()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
