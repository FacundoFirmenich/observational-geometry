"""Filesystem utilities for the packaged mathematical replay entry points.

The mathematical verifiers are unchanged; this module gives their callers
explicit fresh output directories and records copied input hashes.
"""
from pathlib import Path
import hashlib
import json
import shutil

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_output(path):
    out = Path(path).expanduser().resolve()
    protected = [PACKAGE_ROOT / name for name in
                 ('EN', 'ES', 'evidence', 'research', 'verification')]
    protected.append(PACKAGE_ROOT / 'validation/math_audit')
    if out == PACKAGE_ROOT or any(out == p or p in out.parents for p in protected):
        raise ValueError('Output must be outside the protected package input directories.')
    if out.exists():
        raise FileExistsError(f'Choose a new output directory; this path exists: {out}')
    out.mkdir(parents=True, exist_ok=False)
    return out


def copy_verified(source, destination, root=PACKAGE_ROOT):
    source, destination = Path(source), Path(destination)
    if source.is_dir():
        shutil.copytree(source, destination)
        files = sorted(p for p in source.rglob('*') if p.is_file())
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        files = [source]
    records = []
    for path in files:
        copied = destination / path.relative_to(source) if source.is_dir() else destination
        checksum = digest(path)
        if digest(copied) != checksum:
            raise RuntimeError(f'Copy hash mismatch: {path}')
        records.append({'source': str(path.relative_to(root)),
                        'sha256': checksum, 'bytes': path.stat().st_size})
    return records


def assert_inputs_unchanged(records, root=PACKAGE_ROOT):
    for record in records:
        if digest(root / record['source']) != record['sha256']:
            raise RuntimeError(f"Packaged input changed: {record['source']}")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def choose_output(parser, args):
    if bool(args.output) == bool(args.output_dir):
        parser.error('Specify exactly one output path, positional or --output-dir.')
    return create_output(args.output_dir or args.output)
