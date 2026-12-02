# Observational geometry — computational supplement

**Facundo Firmenich** · [ORCID](https://orcid.org/0009-0002-6578-3811)

This repository contains computational verification material associated with the observational geometry and curvature reconstruction research programme. The manuscript, its LaTeX source, written proofs and theorem atlas are reserved for the separate private editorial archive.

## Current release scope

The initial deposited modules are exact symbolic and finite-catalogue checks. This is a partial computational deposit, not yet the complete supplementary release. Finite checks do not substitute for all-order proofs or formal certification.

## Reproduction

Use Python 3.12 and install the pinned scientific dependencies:

```sh
python -m pip install -r verification/requirements.txt
python reproduce.py runs/first
```

The output path must not already exist. The verifier exits with a nonzero status if an assertion fails. It produces separate JSON results for the two modules and a replay receipt. No empirical or simulated physical observations are generated.

| Module | Entry point |
| --- | --- |
| Local symbolic identities | `verification/verify_local_revisions.py` |
| Finite temporal and angular design | `verification/verify_finite_complement.py` |

The manuscript is not deposited here.
