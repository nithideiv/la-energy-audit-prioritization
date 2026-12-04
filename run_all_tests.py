#!/usr/bin/env python3
"""Place in the project root and run: python run_all_tests.py.

Discovers all tests under tests/. Extra arguments are forwarded to pytest,
for example: python run_all_tests.py -v
Requires the project's dependencies and pytest in the active environment.
"""
from pathlib import Path
import importlib.util
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    tests = ROOT / 'tests'
    if not tests.is_dir():
        print('Missing tests/ folder. Put this runner in your project root and test files in tests/.', file=sys.stderr)
        return 2
    if importlib.util.find_spec('pytest') is None:
        print('pytest is missing. Install it in this Python environment: python -m pip install pytest', file=sys.stderr)
        return 2
    command = [sys.executable, '-m', 'pytest', '-q', str(tests), *sys.argv[1:]]
    print('Running all tests in tests/ ...', flush=True)
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
