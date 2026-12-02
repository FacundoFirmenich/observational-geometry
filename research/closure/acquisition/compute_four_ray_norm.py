#!/usr/bin/env python3
"""Numerical evaluation of the explicitly defined four-ray coefficient map.

Positivity is proved by the exact rank certificate. This script reports
approximations and residuals; it does not replace that exact certificate.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import null_space,svdvals
import verify_block_acquisition as v

def main():
    j=3;derivatives=v.tuples(j);d=len(derivatives)
    domain_weights=np.array([4*v.multiplicity(inds)*(1 if a==b else 2)
                            for inds in derivatives for a,b in v.SYM],dtype=float)
    q=v.constraints(j).astype(float)
    basis=null_space(q/np.sqrt(domain_weights)[None,:])
    assert basis.shape==(420,224)
    calibrated=[]
    for ray in v.FOUR_RAYS:
        _,scale,angular=v.screen_data(*ray)
        calibrated.append(angular.astype(float)/scale**2)
    angular=np.vstack(calibrated)
    coefficients=np.kron(np.eye(d),angular)
    output_weights=np.array([v.multiplicity(inds)*w for inds in derivatives
                             for _ in v.FOUR_RAYS for w in (1,1,2)],dtype=float)
    matrix=np.sqrt(output_weights)[:,None]*coefficients/np.sqrt(domain_weights)[None,:]@basis
    singular=svdvals(matrix)
    zero_weights=np.array([4*(1 if a==b else 2) for a,b in v.SYM],dtype=float)
    zero_basis=null_space(v.constraints(0)/np.sqrt(zero_weights)[None,:])
    zero_output=np.tile(np.array([1.,1.,2.]),4)
    zero_matrix=np.sqrt(zero_output)[:,None]*angular/np.sqrt(zero_weights)[None,:]@zero_basis
    zero_norm=float(svdvals(zero_matrix)[0])
    np.savez_compressed(Path(__file__).parent/'four_ray_norm_matrices.npz',
                        domain_constraints=q,domain_weights=domain_weights,
                        orthonormal_domain_basis=basis,calibrated_angular_matrix=angular,
                        output_weights=output_weights,orthonormal_map=matrix)
    result={'norms':{'domain':'Ordered derivative slots and all 256 curvature entries, positive tetrad Frobenius.',
                     'codomain':'Ordered derivative slots and four full symmetric screen matrices, Frobenius with off-diagonal weight 2.'},
            'order':3,'four_rays':v.FOUR_RAYS,'dimension':224,'output_dimension':240,
            'tau_3_approx':float(singular[-1]),'sigma_max_3_approx':float(singular[0]),
            'condition_3_approx':float(singular[0]/singular[-1]),
            'algebraic_screen_operator_norm_approx':zero_norm,
            'uniform_upper_condition_bound_approx':zero_norm/float(singular[-1]),
            'basis_orthogonality_residual':float(np.linalg.norm(basis.T@basis-np.eye(224))),
            'domain_constraint_residual':float(np.linalg.norm((q/np.sqrt(domain_weights)[None,:])@basis)),
            'exact_positivity_source':'verify_block_acquisition.py, full column rank at order 3 over F1000003.',
            'status':'Numerical approximation, exact positivity independently certified',
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (Path(__file__).parent/'four_ray_norm.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
