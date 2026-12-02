#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -m unittest discover -s tests -v
exec python3 reproduce.py "${1:-runs/$(date -u +%Y%m%dT%H%M%SZ)}"
