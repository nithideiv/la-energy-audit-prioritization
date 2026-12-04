#!/usr/bin/env python3
"""Run the weather comparison, then the project's tests using existing data.

Place this file in the project root and run:
    python run_weather_tests.py
Or specify the project folder:
    python run_weather_tests.py --repo /path/to/project

Requires the existing project dependencies, processed data, and
scripts/18_weather_comparison.py from the weather update.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', type=Path, help='Project root (defaults to the folder containing this runner).')
    parser.add_argument('--dry-run', action='store_true', help='Show the two commands without running them.')
    args = parser.parse_args()
    root = (args.repo or Path(__file__).resolve().parent).resolve()
    steps = (
        ('Weather comparison', [sys.executable, '-u', 'scripts/18_weather_comparison.py']),
        ('Tests', [sys.executable, '-m', 'pytest', '-q', 'tests']),
    )
    print(f'Project: {root}', flush=True)
    if not args.dry_run:
        missing = [name for name in ('scripts/18_weather_comparison.py', 'config.yml', 'tests')
                   if not (root / name).exists()]
        if missing:
            parser.error('Missing project files: ' + ', '.join(missing) + '. Put this runner in the complete project root or use --repo.')
    for label, command in steps:
        print(f'\n{label}: {shlex.join(command)}', flush=True)
        if args.dry_run:
            continue
        try:
            subprocess.run(command, cwd=root, check=True)
        except subprocess.CalledProcessError as error:
            print(f'\n{label} failed (exit {error.returncode}).', file=sys.stderr)
            return 1
    if not args.dry_run:
        print('\nWeather comparison and tests passed.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\nInterrupted.', file=sys.stderr)
        raise SystemExit(130)
    except OSError as error:
        print(f'\nCould not run: {error}', file=sys.stderr)
        raise SystemExit(1)
