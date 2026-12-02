# Observational geometry — computational supplement

**Facundo Firmenich** · [ORCID](https://orcid.org/0009-0002-6578-3811)

This repository contains the computational verification material associated with the observational geometry and curvature reconstruction research programme. The manuscript, LaTeX source and written proofs remain in the private editorial archive.

## Local execution

This initial deposit contains two exact scientific verifiers and their tests. It is not yet the complete supplementary release. Finite checks do not substitute for the written proofs or formal certification.

With Python 3.12 and the listed dependencies installed, execute locally:

```sh
python -m pip install -r verification/requirements.txt
python -m unittest discover -s tests -v
python reproduce.py runs/first
```

The output path must not already exist. Assertions cause a nonzero exit status on failure. The runner produces separate JSON results and a replay receipt. No hosted CI or GitHub Actions is required.

| Module | Entry point |
| --- | --- |
| Local symbolic identities | `verification/verify_local_revisions.py` |
| Finite temporal and angular design | `verification/verify_finite_complement.py` |
| Local tests | `tests/test_verification.py` |

The manuscript is not deposited here.
