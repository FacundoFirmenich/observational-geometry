#!/usr/bin/env python3
"""Rebuild the standalone atlas from the checked JSON and template. Standard library only."""
from pathlib import Path
import json
HERE = Path(__file__).resolve().parent

def render():
    data = json.loads((HERE / 'atlas-data.json').read_text(encoding='utf-8'))
    template = (HERE / 'atlas-template.html').read_text(encoding='utf-8')
    assert template.count('__DATA__') == 1
    return template.replace('__DATA__', json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/'))

if __name__ == '__main__':
    (HERE / 'index.html').write_text(render(), encoding='utf-8')
