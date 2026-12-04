#!/usr/bin/env python3
"""Run the energy project from its root, preserving the existing script names."""
from pathlib import Path
import argparse
import csv
import json
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ORDER = (
    '01_download_buildings.py',
    '02_download_weather.py',
    '03_clean_buildings.py',
    '04_geocode_buildings.py',
    '05_build_model_table.py',
    '06_eda.py',
    '07_model_and_rank.py',
    '08_cluster.py',
    '10_peer_compare.py',
    '09_report_figures.py',
    '11_fairness_evaluation.py',
    '12_property_type_results.py',
    '13_property_type_extras.py',
    '14_feature_ablation.py',
    '15_type_exclusion_experiment.py',
    '16_type_exclusion_figures.py',
    '17_final_report.py',
    '18_weather_comparison.py',
)
STATE = ROOT / 'outputs/pipeline_state.json'


def run_script(name, *arguments):
    command = [sys.executable, '-u', str(ROOT / 'scripts' / name), *arguments]
    print('\n> ' + shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def save_progress(completed):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps({'order': list(ORDER), 'completed': completed}, indent=2) + '\n')
    temporary.replace(STATE)


def no_batch_summary():
    """Provide script 09's required report when no Census parse was necessary."""
    with (ROOT / 'data/processed/buildings_clean.csv').open(newline='', encoding='utf-8-sig') as handle:
        building_ids = {row['building_id'] for row in csv.DictReader(handle)}
    cache = ROOT / 'data/interim/geocodes.csv'
    matched_ids = set()
    if cache.exists():
        with cache.open(newline='', encoding='utf-8-sig') as handle:
            matched_ids = {row['building_id'] for row in csv.DictReader(handle)} & building_ids
    count = len(matched_ids)
    report = {
        'latest_batch_submitted': 0, 'latest_batch_matched': 0,
        'cumulative_matched': count, 'total_buildings': len(building_ids),
        'cumulative_match_rate': count / len(building_ids) if building_ids else None,
        'note': 'No batch needed: source coordinates and/or cached geocodes cover pending addresses.',
    }
    (ROOT / 'outputs/geocoding_report.json').write_text(json.dumps(report, indent=2) + '\n')


def geocode(result):
    run_script('04_geocode_buildings.py', '--prepare')
    batch = ROOT / 'data/interim/census_batch_input.csv'
    if result is not None:
        run_script('04_geocode_buildings.py', '--parse', str(result))
    elif batch.stat().st_size:
        print('\nPaused for Census geocoding. Review data/interim/census_batch_input.csv,\n'
              'upload it to the Census batch geocoder, and save the returned CSV as\n'
              'data/raw/census_batch_result.csv. Then continue with:\n\n'
              '  python run_all.py --resume --geocode-result data/raw/census_batch_result.csv\n', flush=True)
        return False
    else:
        no_batch_summary()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Skip successful scripts from this run; inputs must be unchanged.')
    parser.add_argument('--geocode-result', type=Path, help='Reviewed Census batch CSV, relative to the project root or absolute.')
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument('--tests', dest='tests', action='store_true', help='Run tests after all scripts succeed (default).')
    tests.add_argument('--skip-tests', dest='tests', action='store_false', help='Skip the default test run.')
    parser.set_defaults(tests=True)
    parser.add_argument('--dry-run', action='store_true', help='Print the full plan without reading state or running/writing anything.')
    args = parser.parse_args()
    if args.dry_run:
        for position, name in enumerate(ORDER, 1):
            suffix = ' --prepare; --parse RESULT if needed (manual Census checkpoint)' if name.startswith('04_') else ''
            print(f'{position:2}. python scripts/{name}{suffix}')
        if args.tests:
            print(f'{len(ORDER) + 1:2}. python -m pytest -q tests')
        print('Preview only. Resume may skip completed scripts; project prerequisites were not checked.')
        return 0

    required = [ROOT / 'scripts' / name for name in ORDER]
    required += [ROOT / 'config.yml', ROOT / 'src/project.py', ROOT / 'src/features.py',
                 ROOT / 'src/property_models.py', ROOT / 'src/audit_reporting.py']
    if args.tests:
        required.append(ROOT / 'tests')
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        parser.error('Missing project files: ' + ', '.join(missing) + '. Put run_all.py in the complete project root.')
    result = args.geocode_result
    if result is not None:
        result = (ROOT / result).resolve()
        if not result.is_file() or result.stat().st_size == 0:
            parser.error(f'Geocoding result is missing or empty: {result}')
    completed = []
    if args.resume:
        if not STATE.exists():
            parser.error('No saved pipeline progress. Start with python run_all.py.')
        try:
            state = json.loads(STATE.read_text())
            completed = state['completed']
            if state['order'] not in (list(ORDER), list(ORDER[:-1])) or not isinstance(completed, list) or completed != list(ORDER[:len(completed)]):
                raise ValueError('Progress is incompatible with this runner.')
        except (ValueError, KeyError, TypeError) as error:
            parser.error(f'Cannot resume: {error}. Start a fresh run.')
    for folder in ('data/raw/weather', 'data/interim', 'data/processed', 'outputs/figures', 'docs'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    save_progress(completed)
    for position, name in enumerate(ORDER, 1):
        if name in completed:
            print(f'[{position}/{len(ORDER)}] Already completed: {name}', flush=True)
            continue
        print(f'\n[{position}/{len(ORDER)}] Running {name}', flush=True)
        try:
            if name.startswith('04_'):
                if not geocode(result):
                    return 2
            else:
                run_script(name)
        except subprocess.CalledProcessError as error:
            print(f'\nStopped at {name} (exit {error.returncode}). Fix the cause, then use --resume.', file=sys.stderr)
            return 1
        completed.append(name)
        save_progress(completed)
    if args.tests:
        try:
            subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests'], cwd=ROOT, check=True)
        except subprocess.CalledProcessError:
            print('Tests failed. Fix the cause, then use --resume --tests.', file=sys.stderr)
            return 1
    print(f'\nAll {len(ORDER)} scripts completed. Report: outputs/final_report/final_results_report.html', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\nInterrupted. Use --resume to retry the unfinished script.', file=sys.stderr)
        raise SystemExit(130)
    except OSError as error:
        print(f'\nPipeline stopped: {error}. Fix the cause, then use --resume.', file=sys.stderr)
        raise SystemExit(1)
