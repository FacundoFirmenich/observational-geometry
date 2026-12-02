# Observational geometry — computational supplement

**Facundo Firmenich** · [ORCID 0009-0002-6578-3811](https://orcid.org/0009-0002-6578-3811)

Computational supplement reconstructed from the author's 1 December 2026 v7 scientific source archive. The private manuscript, its LaTeX files, written proofs, editorial correspondence, working-paper materials and exploratory decimal/cosmological corpus are not included.

**[Castellano](README_ES.md)** · **[Epistemic atlas](docs/index.html)** · **[Atlas instructions / instrucciones](docs/README.md)**

## Interactive scientific atlas

Open `docs/index.html` in a browser after downloading the repository. The standalone bilingual atlas contains 42 scientific nodes, 56 semantic relations, a guided reading route, manuscript locators, the nine appendices, a formula-based acquisition explorer and links to all 22 scientific replay tasks. It runs offline with no MathBox, external JavaScript or hosted CI. GitHub's file view shows the HTML source; use the local browser for the interactive view. The optional browser check and its receipt are in `docs/`.

## Run locally

Install Python (3.12 or 3.13) and the pinned scientific dependencies in a virtual environment of your choice. The original source archive records Python 3.12.14; the release replay here was performed using Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0 and mpmath 1.3.0.

```sh
python -m pip install -r verification/requirements.txt
python -m unittest discover -s tests -v
python reproduce.py runs/replay_001
```

On POSIX systems, `./run.sh runs/replay_001` runs both the tests and the replay; on Windows, `run.bat runs\replay_001` does the same. These are local entry points, not hosted workflows. Use a fresh output directory. The launcher checks distributed input hashes before and after the replay and records each task's exit code and log. It returns nonzero if any selected task fails. Limit concurrency with `--jobs 1` if needed. No network is needed after dependencies are installed.

Use `python reproduce.py runs/unused --list` to list the tasks, or `python reproduce.py runs/select_001 --only optical_spectrum local_geometry` to run a subset. Run from the package root or use the absolute launcher path. A full replay uses an output directory inside the package because the retained closure launcher has that explicit requirement.

## Scientific coverage

| Replay task | Computation |
| --- | --- |
| `finite_catalogue` | Exact finite temporal inverse and nine-ray ranks, orders 1–6. |
| `finite_stability` | Exact Stirling/Newton conversion and Bianchi identities, orders 1–4. |
| `angular_norms` | Exact nine-ray basis and Gram; numerical singular values with high-precision diagnostics. |
| `optical_spectrum` | Exact squared singular spectra and multiplicities, orders 0–3. |
| `local_revisions` | Exact FLRW, Jacobi, curvature, spin and local identities. |
| `cone_and_sampling` | Cone/Einstein and spherical sampling/Jacobi identities. |
| `historical_identities` | Earlier baseline, geometric-optical and additional symbolic identities. |
| `historical_certificates` | Stages 17, 19, 20, 21: exact ranks, geometric designs and analytic-metric checks. |
| `historical_transport` | Finite-loop and Brinkmann transport integrations in the declared analytic metrics. |
| `expansion` | All-order spectral formula finite checks, kernel parametrisation and cap weak-sector computations. |
| `closure` | Finite block acquisition, quadratic obstruction, four-ray norm, Bianchi norms, constitutive/FLRW identities and independent normal-metric constructions. |
| `temporal_lattice` | 18 rational temporal cases and certified rate roundings. |
| `chebyshev` | Exact moment/DCT identities, coefficient inversion and finite geometric witnesses. |
| `three_ray_module` | Independent rational verification of the supplied Gröbner module certificate. |
| `plane_wave` | Exact smooth vacuum plane-wave identities. |
| `granular_optics` | Exact primal/dual local-error certificate for the nine-ray operator. |
| `local_geometry` | Exact local Euler–Bianchi, polynomial sampling and minimax witness checks. |
| `robust_catalogue` | 91 exact modular minor certificates for the rational resilient design. |
| `robust_independent` | Independent elimination check of all 91 minors. |
| `conformal_parameter` | Exact homogeneous representative identities and nonconformal counterexample. |
| `independent_norms` | Independent finite norm and tensor identities. |
| `independent_regressions` | Exact spherical series and full-rank minor; independent numerical angular singular-value calculation. |

## Evidence and limits

The mathematical inputs are exact constructed bases, analytic metrics and certificate matrices, not empirical observations. Exact identities, finite arithmetic and numerical approximations are different forms of verification. General theorems rely on the written proofs in the separately maintained manuscript; this computational supplement is not a Lean certificate or a claim of independent human peer review.

`SOURCE_PROVENANCE.json` records the SHA-256 of the scientific source archive, each copied original and the seven small adaptations needed to omit the private proof-source reads. The adapted operations affect provenance or path selection, not the mathematical computations. The historical parent report hash is retained as a historical record, not a byte-comparison made in this public package. `SHA256SUMS.txt` protects the distributed files. The execution record in `release_evidence/replay.json` and the task logs document the actual local replay. `release_evidence/` contains results, logs and receipts, not an assertion that the mathematical source has been formally certified. Original historical records in `evidence/` are retained as inputs where needed and should not be confused with fresh output.

No public licence has been selected in this package; publication or licensing decisions remain with the author. No GitHub Actions workflow is included.
