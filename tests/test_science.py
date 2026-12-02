"""Unit tests exercise the actual mathematical constructors and file guards."""
import json, sys, tempfile, unittest
from pathlib import Path
from fractions import Fraction
import sympy as sp
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'verification'))
import portable_io as io
import verify_finite_stability as fs
import verify_local_geometry as lg
import verify_robust_ray_catalogue as rc

class ScientificTests(unittest.TestCase):
    def test_multiindices(self):
        self.assertEqual(len(fs.indices3(3)),20)
        self.assertTrue(all(sum(a)==3 for a in fs.indices4(3)))
    def test_newton_inverse(self):
        data=fs.temporal_check(2)
        self.assertEqual(data['V_inverse_infinity_norm'],'4')
        self.assertEqual(data['K_infinity_norm'],'18')
        self.assertEqual(data['B_infinity_norm'],'72')
        self.assertTrue(data['complete_temporal_inverse_identity'])
    def test_exact_null_screens(self):
        # The rational directions used by the scientific catalogue.
        for p,q in [(0,0),(1,0),(0,1),(2,3),(1,-1),(-3,-1),(-3,3)]:
            k,A=rc.screen(p,q)
            self.assertEqual(-k[0]**2+sum(x*x for x in k[1:]),0)
            self.assertEqual(A.shape,(3,21))
    def test_curvature_dimension(self):
        for j in (0,1,2):
            C=sp.Matrix(rc.constraints(j))
            self.assertEqual(C.cols-C.rank(),(j+1)*(j+4)*(j+5))
    def test_local_polynomial_differentiation(self):
        P={(1,2,0,0):Fraction(3,2)}
        self.assertEqual(lg.derivative(P,1),{(1,1,0,0):Fraction(3)})
        self.assertEqual(lg.restrict(P),{(0,2,0,0):Fraction(3,2)})
    def test_local_witness(self):
        result=lg.verify_minimax_witness(max_j=2)
        self.assertEqual([x['j'] for x in result],[1,2])
        self.assertTrue(all(x['passed'] and x['ordered_Frobenius_squared']=='1' and x['normalized_full_screen_bound']=='1/2' for x in result))
    def test_frozen_certificate_exists(self):
        cert=json.loads((ROOT/'verification/robust_ray_catalogue_certificate.json').read_text())
        self.assertTrue(cert)
    def test_fresh_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'new';self.assertEqual(io.create_output(p),p.resolve())
            with self.assertRaises(FileExistsError):io.create_output(p)
        with self.assertRaises(ValueError):io.create_output(ROOT/'verification'/'forbidden')
    def test_source_integrity(self):
        sys.path.insert(0,str(ROOT));import reproduce
        reproduce.integrity()
if __name__=='__main__':unittest.main()
