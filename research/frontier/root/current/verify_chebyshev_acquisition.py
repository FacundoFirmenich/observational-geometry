#!/usr/bin/env python3
"""Verify finite identities supporting the cubical reconstruction proof.

Contract: exact rational polynomial/moment identities at j=1..5, a=1/2,
and exact geometric witness/Hessian identities. Numerical DCT evaluations
are separately labelled floating-point checks. The universal and minimax
statements are proved in chebyshev_acquisition_EN.tex.
Run: python verify_chebyshev_acquisition.py NEW_OUTPUT_DIRECTORY
"""
from pathlib import Path
from itertools import product
from math import factorial, comb
import argparse, datetime, hashlib, json, os, platform, sys, time
import numpy as np
import sympy as sp

ROOT=Path(__file__).resolve().parent
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def multi3(j):
    return [(u,v,w) for total in range(j+1)
            for u in range(total+1) for v in range(total-u+1)
            for w in [total-u-v]]
def qtext(x): return str(sp.cancel(x))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args=parser.parse_args()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    tick=time.perf_counter()
    inputs=[Path(__file__).resolve()]
    before={str(f):sha(f) for f in inputs}
    checks=[]; exact_matrices={}
    z=sp.symbols("z1:4"); X=sp.symbols("x0:4")
    half=sp.Rational(1,2)
    for j in range(1,6):
        indices=multi3(j);d=len(indices);n=j+1;N=n**3
        weights=[sp.Integer(factorial(j))/
                 (factorial(j-sum(g))*sp.prod(factorial(t) for t in g))
                 for g in indices]
        C=sp.zeros(d)
        for col,alpha in enumerate(indices):
            polynomial=sp.Poly(sp.prod(sp.chebyshevt(alpha[b],z[b]/half)
                                       for b in range(3)),*z)
            for row,gamma in enumerate(indices):
                C[row,col]=polynomial.coeff_monomial(
                    sp.prod(z[b]**gamma[b] for b in range(3)))
        moments=sp.zeros(d)
        for row,gamma in enumerate(indices):
            for col,delta in enumerate(indices):
                powers=[gamma[b]+delta[b] for b in range(3)]
                if any(k%2 for k in powers): continue
                moments[row,col]=sp.prod(
                    half**k*sp.Rational(comb(k,k//2),4**(k//2))
                    for k in powers)
        diag=sp.diag(*[sp.Rational(1,2)**sum(k>0 for k in a)
                       for a in indices])
        assert C.T*moments*C==diag
        W=sp.diag(*weights);H=W.inv()*C
        synthesis_analysis=H*diag.inv()*C.T*moments*W
        assert synthesis_analysis==sp.eye(d)
        moment_gram=W*moments*W
        bb=H*diag.inv()*H.T/sp.Integer(N)
        assert bb*moment_gram==sp.eye(d)/N
        # Actual trigonometric nodes check the exact moment implementation.
        theta=(2*np.arange(n)+1)*np.pi/(2*n)
        nodes=np.array(list(product(*( [half.__float__()*np.cos(theta)]*3 ))))
        V=np.array([[float(weights[r])*np.prod(point**np.array(g))
                     for r,g in enumerate(indices)] for point in nodes])
        phi=np.array([[np.prod([np.cos(alpha[b]*theta[nu[b]])
                                for b in range(3)])
                       for alpha in indices] for nu in product(range(n),repeat=3)])
        B=np.array(H.tolist(),dtype=float) @ np.diag(
            [2**sum(k>0 for k in a) for a in indices]) @ phi.T / N
        inversion_defect=float(np.max(np.abs(B@V-np.eye(d))))
        assert inversion_defect<5e-11
        float_gram=np.sqrt(np.array(weights,dtype=float))[:,None]*np.array(
            bb.tolist(),dtype=float)*np.sqrt(np.array(weights,dtype=float))[None,:]
        norm=float(np.sqrt(np.linalg.eigvalsh(float_gram)[-1]))
        lower=4.0**j/np.sqrt(2*N)
        upper=np.sqrt(8)*d/np.sqrt(N)*4.0**j
        assert lower*(1-1e-12)<=norm<=upper*(1+1e-12)
        margin=float(np.min(1-np.sum(nodes**2,axis=1)))
        assert margin>.25
        pure=indices.index((j,0,0))
        target=indices.index((j,0,0))
        assert H[pure,target]==2**(j-1)/half**j
        # Geometric witness uses a genuine homogeneous metric perturbation.
        m=j+2
        P=sp.Poly(sp.chebyshevt(m,z[0]/half),z[0])
        hom=sum(coef*X[1]**power[0]*X[0]**(m-power[0])
                for power,coef in P.terms())
        h=sp.zeros(4);h[2,2]=hom
        R={}
        for a,b,c,e in product(range(4),repeat=4):
            R[a,b,c,e]=sp.expand((sp.diff(h[a,e],X[b],X[c])
                                 +sp.diff(h[b,c],X[a],X[e])
                                 -sp.diff(h[a,c],X[b],X[e])
                                 -sp.diff(h[b,e],X[a],X[c]))/2)
        assert sp.expand(R[1,2,1,2]+sp.diff(hom,X[1],2)/2)==0
        expected=-m*(m-1)*sp.Integer(2)**j/half**(j+2)
        pure_coefficient=sp.Poly(R[1,2,1,2],*X).coeff_monomial(X[1]**j)
        assert pure_coefficient==expected
        # Full algebraic and differential Bianchi, no selected-component filter.
        for a,b,c,e in product(range(4),repeat=4):
            assert sp.expand(R[a,b,c,e]+R[a,c,e,b]+R[a,e,b,c])==0
        for f,a,b,c,e in product(range(4),repeat=5):
            assert sp.expand(sp.diff(R[a,b,c,e],X[f])
                             +sp.diff(R[b,f,c,e],X[a])
                             +sp.diff(R[f,a,c,e],X[b]))==0
        r=sp.symbols("r")
        T=sp.chebyshevt(m,r)
        at={X[0]:1,X[1]:half*r}
        assert sp.expand(sp.diff(hom,X[1],2).subs(at)-sp.diff(T,r,2)/half**2)==0
        assert sp.expand(sp.diff(hom,X[0],X[1]).subs(at)-
                         ((m-1)*sp.diff(T,r)-r*sp.diff(T,r,2))/half)==0
        assert sp.expand(sp.diff(hom,X[0],2).subs(at)-
                         (m*(m-1)*T-2*(m-1)*r*sp.diff(T,r)+r*r*sp.diff(T,r,2)))==0
        # Endpoint identity supplies the standard second derivative constant.
        assert sp.diff(T,r,2).subs(r,1)==sp.Rational(m*m*(m*m-1),3)
        checks.append({"j":j,"a":"1/2","temporal_nodes":N,"tensor_dimension":d,
                       "exact_discrete_moment_identity":True,
                       "exact_reconstruction_identity":True,
                       "exact_gram_inverse_identity":True,
                       "exact_algebraic_and_differential_Bianchi":True,
                       "witness_pure_component":qtext(pure_coefficient),
                       "exact_witness_hessian_formulas":True,
                       "numerical_dct_inversion_defect":inversion_defect,
                       "numerical_operator_norm":norm,
                       "analytic_lower_bound":lower,
                       "analytic_upper_bound":upper,
                       "numerical_minimum_timelike_margin":margin})
        exact_matrices[str(j)]={"multiindices":indices,
                               "weights":[qtext(w) for w in weights],
                               "chebyshev_coefficients":[[qtext(x) for x in row]
                                                        for row in C.tolist()],
                               "monomial_moment_gram":[[qtext(x) for x in row]
                                                       for row in moments.tolist()]}
    results={"status":"passed","checks":checks,
             "all_order_assertions":"Written proofs; finite checks do not establish universality.",
             "data_status":"Mathematical basis matrices and constructed exact polynomial witnesses, not observations."}
    (out/"checks.json").write_text(json.dumps(results,indent=2)+"\n")
    (out/"exact_matrices.json").write_text(json.dumps(exact_matrices,indent=2)+"\n")
    runtime=time.perf_counter()-tick
    root=ROOT
    rel=lambda f:os.path.relpath(f,root)
    output_paths=[out/"checks.json",out/"exact_matrices.json"]
    manifest={"schema_version":2,"claim_id":"CUBICAL-ACQUISITION-EXACT-RATE",
              "repository":{"commit":"unavailable: source archive, not a Git checkout","dirty":True,"base_pdf_sha256":"addc75320a3eaad98e6a9383dd38ead6fe859f48bb3779be141dc5dd4430af1c"},
              "command":[sys.executable,str(Path(__file__).resolve()),str(out)],
              "environment":{"software":[{"name":"Python","version":platform.python_version()},
                                          {"name":"SymPy","version":sp.__version__},
                                          {"name":"NumPy","version":np.__version__}],
                             "hardware":f"{platform.machine()}; {os.cpu_count()} logical CPUs exposed"},
              "mathematics":{"assertion_tested":"Rational moment/DCT reconstruction identities and geometric Chebyshev witness at j=1..5, a=1/2.",
                             "coefficient_domain":"Q; numerical trigonometric evaluation and spectral norms separately labelled float64",
                             "conventions":"Signature -+++; positive ordered tetrad weights j!/mu!; Frobenius screens; v0=k0=1",
                             "inputs":["Chebyshev recurrence, exact arcsine moments, homogeneous metric h22=P_(j+2)"],
                             "bounds":{"jet_orders":[1,2,3,4,5],"half_width":"1/2",
                                       "algebraic_bianchi_index_tuples_per_order":4**4,
                                       "differential_bianchi_index_tuples_per_order":4**5,
                                       "numerical_inversion_tolerance":5e-11},
                             "non_claims":["No finite scan proves the all-order minimax theorem.",
                                           "No claim of optimality beyond the calibrated cubical domain."]},
              "randomness":{"used":False,"generator":"","seed":None},
              "run":{"started_at":started,"runtime_seconds":runtime,"exit_status":0,
                     "status":"completed","resource_limits":{"memory_bytes":None,
                       "cpu_seconds":None,"max_cores":1,"max_threads":1}},
              "outputs":[{"path":rel(f),"sha256":sha(f),"kind":"result"} for f in output_paths],
              "checks":["Exact moment orthogonality","Exact coefficient inversion","Exact covariance identity",
                        "Full finite Bianchi identities","Geometric witness normalization",
                        "Independent floating-point DCT evaluation"],
              "result":"implementation and finite assertions verified in the stated range",
              "residual_risks":["Universal and adaptive-minimax proofs require their mathematical audit."],
              "input_artifacts":[{"path":rel(f),"sha256":before[str(f)],"sha256_after":sha(f)} for f in inputs],
              "declared_results":[rel(f) for f in output_paths]}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"status":"passed","orders":[1,2,3,4,5],"runtime_seconds":runtime,
                      "manifest":str(out/"manifest.json")}))
if __name__=="__main__": main()
