"""Exact algebraic checks for the explicit finite temporal catalogue.

Inputs are polynomial bases and fixed directions. All arithmetic is exact;
no empirical or simulated physical observations are introduced.
The all-order proof is in finite_complement_EN.tex and finite_complement_ES.tex.
"""
from pathlib import Path
import argparse
import sys
sys.dont_write_bytecode = True
from portable_io import create_output
from itertools import product
from math import comb
import json
import hashlib
import platform
import sympy as s
from sympy.polys.matrices import DomainMatrix


def run(output_dir):
    records = []
    for j in range(1, 7):
        indices = sorted((a for a in product(range(j+1), repeat=3)
                          if sum(a) <= j), key=lambda a: (sum(a), a))
        V = s.Matrix([[s.prod(comb(a,b) if a >= b else 0
                             for a,b in zip(alpha,beta))
                       for beta in indices] for alpha in indices])
        Vinv = s.Matrix([[(-1)**(sum(beta)-sum(alpha)) *
                           s.prod(comb(b,a) if b >= a else 0
                                  for a,b in zip(alpha,beta))
                          for alpha in indices] for beta in indices])
        assert V*Vinv == s.eye(len(indices))
        assert all(V[i,i] == 1 for i in range(len(indices)))
        assert max(sum(abs(x) for x in Vinv.row(i))
                   for i in range(Vinv.rows)) == 2**j
        h = s.Rational(1,2*(j+1))
        metric_norms = [-1+h*h*sum(a*a for a in alpha) for alpha in indices]
        assert max(metric_norms) < 0
        records.append({
            'j':j,'temporal_vectors':len(indices),
            'screen_matrix_readings':9*len(indices),
            'newton_inverse_identity':True,
            'newton_inverse_infinity_norm':2**j,
            'largest_timelike_metric_norm':str(max(metric_norms)),
            'all_timelike':True,
        })
    raw=set()
    for v in product((-1,0,1),repeat=3):
        if sum(a*a for a in v)==2:
            raw.add(v)
    raw=sorted(raw)
    chosen=[raw[i-1] for i in (2,3,4,5,6,8,9,10,12)]
    M=s.Matrix([[1,x,y,z,x*x-z*z,y*y-z*z,x*y,x*z,y*z]
                for x,y,z in chosen])
    det=M.det()
    assert det==384
    # Independently recompute the full scalar-free design rank in the
    # invertibly equivalent trace / real-shear / imaginary-shear coordinates.
    # The shear quartic has five arbitrary complex coefficients; the explicit
    # coefficient map from E-iH is invertible (Appendix int:sup:null).
    root=s.sqrt(2)
    points=[tuple(s.Rational(c,2)*root for c in v) for v in chosen]
    zeta=[s.simplify((x+s.I*y)/(1+z)) for x,y,z in points]
    Z=s.Matrix([[s.simplify(s.expand(z**r /
                  (1+s.expand_complex(z*s.conjugate(z)))**2))
                 for r in range(5)] for z in zeta])
    Re=Z.applyfunc(lambda z:s.simplify(s.re(s.expand_complex(z))))
    Im=Z.applyfunc(lambda z:s.simplify(s.im(s.expand_complex(z))))
    W=Re.row_join(-Im).col_join(Im.row_join(Re))
    Mn=s.Matrix([[1,x,y,z,x*x-z*z,y*y-z*z,x*y,x*z,y*z]
                 for x,y,z in points])
    A=s.diag(Mn,W)
    exact_field=s.QQ.algebraic_field(root)
    trace_rank=DomainMatrix.from_Matrix(Mn).convert_to(exact_field).rank()
    shear_rank=DomainMatrix.from_Matrix(W).convert_to(exact_field).rank()
    total_rank=DomainMatrix.from_Matrix(A).convert_to(exact_field).rank()
    assert trace_rank==9 and shear_rank==10 and total_rank==19
    assert A.shape==(27,19)
    normalized_det=s.simplify(Mn.det())
    assert normalized_det==3*root
    result={
        'status':'PASS',
        'scope':'Exact finite-basis and direction checks; universal statements use the written proofs.',
        'arithmetic':'integer, rational and the exact real algebraic field Q(sqrt(2))',
        'randomness_used':False,
        'software':{'python':platform.python_version(),'sympy':s.__version__},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'temporal_catalogue':records,
        'null_design':{
            'integer_vectors':chosen,
            'trace_design_determinant':int(det),
            'normalized_trace_design_determinant':str(normalized_det),
            'trace_rank':trace_rank,
            'real_shear_rank':shear_rank,
            'scalar_free_design_shape':list(A.shape),
            'scalar_free_design_rank':total_rank,
            'coordinates':'trace and calibrated complex quartic shear; invertibly equivalent to the three screen-matrix entries',
        },
    }
    (output_dir/'finite_complement_checks.json').write_text(
        json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, help='A new output directory.')
    args = parser.parse_args()
    run(create_output(args.output_dir))
