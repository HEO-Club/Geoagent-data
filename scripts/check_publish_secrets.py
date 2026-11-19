"""Check staged blobs without printing credential values; not a complete secret detector."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> bytes:
    return subprocess.check_output(['git', *args], cwd=ROOT)


def main() -> int:
    from dotenv import dotenv_values
    values = {**dotenv_values(ROOT / '.env'), **os.environ}
    secrets = {value.encode() for key, value in values.items()
               if re.search(r'key|token|secret|password', key, re.I)
               and not re.search(r'(?:endpoint|url|host|path|file|dir)$', key, re.I)
               and isinstance(value, str) and len(value) >= 16}
    patterns = [rb'\bgh[pousr]_[A-Za-z0-9]{30,}', rb'\bgithub_pat_[A-Za-z0-9_]{40,}',
                rb'\bAIzaSy[A-Za-z0-9_-]{33}', rb'\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{40,}']
    forbidden = ('.env', 'data/dataset/', '.cache/', 'web_demo/test-results/', 'auth.json')
    paths = [p.decode('utf-8') for p in git('diff', '--cached', '--name-only', '-z', '--diff-filter=ACMR').split(b'\0') if p]
    failures = []
    for name in paths:
        if name == '.env' or name.startswith(forbidden[1:4]) or name.endswith('/auth.json') or name == 'auth.json':
            failures.append((name, 'excluded local data/credentials'))
            continue
        content = git('show', ':' + name)
        if any(value in content for value in secrets):
            failures.append((name, 'matches a configured local credential'))
        elif any(re.search(pattern, content) for pattern in patterns):
            failures.append((name, 'credential-shaped token; review required'))
    for name, reason in failures:
        print(f'BLOCKED: {name}: {reason}')
    print(f'Staged files checked: {len(paths)}; findings: {len(failures)}. No secret values printed.')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
