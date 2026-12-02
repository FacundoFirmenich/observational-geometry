#!/usr/bin/env python3
"""Replay the closure certificates in a new directory inside this package.

Usage: python verification/replay_closure.py runs/closure_001
Every verifier executes on a copied input. Distributed evidence is preserved.
The configured finite orders are part of the computation's scope.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "research/closure"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    output = Path(sys.argv[1]).resolve()
    try:
        output.relative_to(PROJECT)
    except ValueError:
        raise SystemExit("Choose a new output directory inside the extracted package.")
    output.mkdir(parents=True, exist_ok=False)
    work = output / "work"
    work.mkdir()
    start = datetime.now(timezone.utc).isoformat()
    timer = time.perf_counter()
    inputs = []
    copies = {
        "acquisition": [
            "verify_block_acquisition.py", "verify_quadratic_exception.py",
            "compute_four_ray_norm.py",
        ],
        "norms": ["verify_physical_norms.py"],
        "physics": ["verify_physics.py", "verify_acquisition_cross_review.py"],
        "root": ["independent_four_ray_check.py"],
    }
    for folder, names in copies.items():
        target = work / folder
        target.mkdir()
        for name in names:
            src = SOURCE / folder / name
            shutil.copy2(src, target / name)
            inputs.append({"path": str(src.relative_to(PROJECT)),
                           "sha256": digest(src)})
    inputs.append({"path": str(Path(__file__).resolve().relative_to(PROJECT)),
                   "sha256": digest(Path(__file__).resolve())})
    env = os.environ.copy()
    env.update({"PYTHONDONTWRITEBYTECODE": "1",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1"})
    # Explicit import roots also support Python installations using safe-path.
    env["PYTHONPATH"] = str(work / "acquisition") + os.pathsep + env.get("PYTHONPATH", "")
    python = sys.executable
    tasks = [
        ("blocks", "acquisition", [
            python, "verify_block_acquisition.py", "--output",
            str(work / "acquisition/block_acquisition_checks.json"),
            "--orders", "1", "2", "3", "4", "5"]),
        ("quadratic", "acquisition", [python, "verify_quadratic_exception.py"]),
        ("four_ray_norm", "acquisition", [python, "compute_four_ray_norm.py"]),
        ("norms", "norms", [python, "verify_physical_norms.py", "--output",
                           str(work / "norms/checks.json")]),
        ("physics", "physics", [python, "verify_physics.py", "--output",
                               str(work / "physics/checks.json")]),
        ("independent_order_three", "root", [
            python, "independent_four_ray_check.py",
            str(work / "root/normal_metric_check")]),
    ]

    def run_task(task):
        name, folder, command = task
        t0 = time.perf_counter()
        with (output / (name + ".stdout.txt")).open("w") as out, \
             (output / (name + ".stderr.txt")).open("w") as err:
            result = subprocess.run(command, cwd=work / folder, env=env,
                                    stdout=out, stderr=err, check=False)
        return {"name": name, "command": command, "cwd": str(work / folder),
                "exit_status": result.returncode,
                "runtime_seconds": time.perf_counter() - t0}

    runs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(run_task, task): task[0] for task in tasks}
        for future in as_completed(futures):
            receipt = future.result()
            runs.append(receipt)
            print(json.dumps({"task": receipt["name"],
                              "exit_status": receipt["exit_status"]}), flush=True)
    if all(r["exit_status"] == 0 for r in runs):
        receipt = run_task(("independent_quadratic", "physics",
                            [python, "verify_acquisition_cross_review.py"]))
        runs.append(receipt)
        print(json.dumps({"task": receipt["name"],
                          "exit_status": receipt["exit_status"]}), flush=True)
    passed = all(r["exit_status"] == 0 for r in runs) and len(runs) == 7
    for item in inputs:
        item["sha256_after"] = digest(PROJECT / item["path"])
        passed = passed and item["sha256_after"] == item["sha256"]
    result = {
        "status": "PASS" if passed else "FAIL", "runs": runs,
        "scope": {
            "fixed_ray_base_orders": [0, 1, 2, 3],
            "minimum_full_screen_orders": [1, 2, 3, 4, 5],
            "quadratic_exception": "Exact identity over Q[p,q], independently checked against the complete longitudinal polynomial.",
            "independent_order_three": "Direct homogeneous normal-metric construction over F_65521.",
            "temporal_norm_orders": [1, 2, 3, 4],
            "Bianchi_Gram_orders": [1, 2, 3, 4, 5, 6],
            "physics": "Symbolic constitutive, principal-symbol and FLRW identities.",
            "numerical_values": "Four-ray singular values are floating-point approximations; positivity is certified separately.",
            "general_proofs": "Prolongation, universal grouped-rank reduction and asymptotic rates are proved in the manuscript.",
        },
        "configuration_search": {
            "type": "Seeded pseudorandom search for exact rational design witnesses; no empirical or simulated physical observations.",
            "generator": "NumPy default_rng/PCG64",
            "seeds": {str(j): 2026120100 + j for j in range(1, 6)},
            "validation": "Each retained witness has an exact nonzero modular minor.",
        },
    }
    result_path = output / "replay_result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    # Normalize the path-only metadata produced by the immutable independent
    # verifier. Its numerical outputs, hashes and measured run stay unchanged.
    inner_path = work / "root/normal_metric_check/manifest.json"
    if inner_path.exists():
        inner = json.loads(inner_path.read_text())
        for record in inner["outputs"]:
            record["path"] = str((inner_path.parent / Path(record["path"]).name).relative_to(PROJECT))
            record["kind"] = "result"
        for record in inner["input_artifacts"]:
            record["path"] = str((work / "root/independent_four_ray_check.py").relative_to(PROJECT))
        inner["declared_results"] = [x["path"] for x in inner["outputs"]]
        inner["manifest_note"] = "Path/kind metadata normalized by replay_closure; inputs and results unchanged."
        inner_path.write_text(json.dumps(inner, indent=2) + "\n")

    outputs = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".npz", ".txt"):
            continue
        outputs.append({"path": str(path.relative_to(PROJECT)), "sha256": digest(path),
                        "kind": "log" if path.name.endswith((".stdout.txt", ".stderr.txt")) else "result"})
    manifest = {
        "schema_version": 2, "claim_id": "CLOSURE-PORTABLE-REPLAY",
        "repository": {"commit": "unversioned-release-package", "dirty": True},
        "command": [python, str(Path(__file__).resolve()), str(output)],
        "environment": {
            "software": [{"name": "Python", "version": platform.python_version()}] + [
                {"name": name, "version": importlib.metadata.version(name)}
                for name in ("numpy", "scipy", "sympy", "mpmath")],
            "hardware": f"{platform.machine()}; {os.cpu_count()} logical CPUs exposed; at most 3 verifier processes, one BLAS thread each",
        },
        "mathematics": {
            "assertion_tested": "Packaged verifiers reproduce the specified finite exact certificates and symbolic identities.",
            "coefficient_domain": "Q, Q[p,q], F_1000003 and F_65521; separately labelled floating-point spectra",
            "conventions": "Signature -+++; ordered tetrad weights; Frobenius screens with off-diagonal multiplicity two",
            "inputs": ["Immutable copied verification programs and proof modules"],
            "bounds": result["scope"],
            "non_claims": ["No finite computation proves the all-order extensions alone.",
                           "No independent human or author verification is implied."],
        },
        "randomness": {"used": True, "generator": "NumPy default_rng/PCG64",
                       "seed": 2026120101, "per_order_seeds": result["configuration_search"]["seeds"]},
        "run": {"started_at": start, "runtime_seconds": time.perf_counter() - timer,
                "exit_status": 0 if passed else 1,
                "status": "completed" if passed else "failed",
                "resource_limits": {"memory_bytes": None, "cpu_seconds": None,
                                    "max_cores": 3, "max_threads": 1}},
        "outputs": outputs, "input_artifacts": inputs,
        "declared_results": [o["path"] for o in outputs if o["kind"] == "result"],
        "checks": ["Distributed source hashes unchanged", "Verifier exit statuses recorded",
                   "All finite degrees and numerical approximations stated"],
        "result": "implementation and finite assertions verified in the stated ranges" if passed else "replay failed; inspect task logs",
        "residual_risks": ["The all-order proofs and literature priority require their separate assessment."],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "output": str(output),
                      "runtime_seconds": manifest["run"]["runtime_seconds"]}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
