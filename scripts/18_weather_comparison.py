#!/usr/bin/env python3
"""Compare building-only models with matched building-plus-weather models.

Run from the complete project: python scripts/18_weather_comparison.py
Writes only outputs/weather_comparison/<cohort>/. Uses no water predictors.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
ARMS = {'building_only': ['base'], 'building_plus_weather': ['base', 'weather']}
FAMILIES = ('ridge', 'random_forest', 'absolute_boosting')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(frame, prediction):
    import numpy as np
    error = frame.site_eui.to_numpy() - prediction
    denominator = ((frame.site_eui - frame.site_eui.mean()) ** 2).sum()
    return {'rows': len(frame), 'buildings': int(frame.building_id.nunique()),
            'MAE': float(np.abs(error).mean()), 'RMSE': float(np.sqrt(np.mean(error ** 2))),
            'R2': float(1 - np.sum(error ** 2) / denominator) if denominator else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=['stable_single_building', 'all_eligible', 'common_types'],
                        default='stable_single_building')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    import pandas as pd
    from project import load_config
    from features import engineer, columns_for
    from property_models import assign_splits, cohort_masks, fit_model, predict, cluster_interval

    cfg = load_config()
    seed = int(cfg['random_state'])
    settings = cfg['property_type_analysis']
    trees = int(settings['forest_trees'])
    source = ROOT / 'data/processed/model_table.csv'
    raw = pd.read_csv(source, dtype={'building_id': str, 'ain': str}, low_memory=False)
    # Match script 12's eligible population and building split before filtering cohorts.
    valid = (raw.site_eui.gt(0) & raw.site_eui.le(cfg['site_eui_model_max'])
             & raw.floor_area.gt(0) & raw.station_id.notna()
             & raw.mean_temp_f.notna() & raw.building_id.notna())
    frame = raw.loc[valid].reset_index(drop=True).copy()
    if frame.duplicated(['building_id', 'year']).any():
        raise ValueError('Duplicate building/year records; resolve them before modeling.')
    # Remove water values even before shared row-wise engineering. No fitted pipeline receives them.
    frame = engineer(frame.drop(columns=['total_water_use_kgal'], errors='ignore'))
    frame['split'] = assign_splits(frame, seed)
    masks = cohort_masks(frame, settings['common_type_min_train_buildings'])
    frame = frame.loc[masks[args.cohort]].copy()
    if frame.empty:
        raise ValueError('No eligible rows in the requested cohort.')
    if frame.groupby('building_id').split.nunique().gt(1).any():
        raise AssertionError('A building crossed evaluation splits.')
    parts = {role: frame.loc[frame.split.eq(role)].copy()
             for role in ['train', 'validation', 'calibration', 'test']}
    if any(parts[role].empty for role in ['train', 'validation', 'test']):
        raise ValueError('Training, validation, and test sets must be nonempty.')
    train, validation, test = (parts[role] for role in ['train', 'validation', 'test'])
    predictors = {arm: sum(columns_for(blocks), []) for arm, blocks in ARMS.items()}
    assert set(predictors['building_only']) < set(predictors['building_plus_weather'])
    assert all('water' not in column.lower() for columns in predictors.values() for column in columns)
    print(f'{args.cohort}: {len(test):,} test records; {test.building_id.nunique():,} unseen buildings.', flush=True)
    print('Predictors:', json.dumps(predictors), flush=True)

    # Fit on training buildings only. Validation selects a family using building-only inputs.
    # Both arms of that same family form the primary matched comparison.
    models, validation_rows = {}, []
    for family in FAMILIES:
        for arm, blocks in ARMS.items():
            print(f'Fitting {family}: {arm}', flush=True)
            columns = predictors[arm]
            # Restrict input columns as well as passing explicit blocks: water cannot enter a model.
            model = fit_model(family, train[columns + ['site_eui']], seed, trees, blocks=blocks)
            models[(family, arm)] = model
            validation_rows.append({'family': family, 'arm': arm,
                                    **metrics(validation, predict(model, validation[columns]))})
    winner = min(FAMILIES, key=lambda family: next(
        row['MAE'] for row in validation_rows if row['family'] == family and row['arm'] == 'building_only'))
    predictions = test[['building_id', 'year', 'property_type', 'site_eui']].copy()
    metric_rows, comparison_rows, type_rows = [], [], []
    for family in FAMILIES:
        paired = {}
        for arm in ARMS:
            prediction = predict(models[(family, arm)], test[predictors[arm]])
            predictions[f'pred_{family}_{arm}'] = prediction
            paired[arm] = np.abs(test.site_eui.to_numpy() - prediction)
            metric_rows.append({'family': family, 'arm': arm, 'primary_family': family == winner,
                                **metrics(test, prediction)})
        delta = paired['building_plus_weather'] - paired['building_only']
        low, high = cluster_interval(test, delta, seed)
        before, after = (float(paired[arm].mean()) for arm in ARMS)
        comparison_rows.append({'family': family, 'primary_family': family == winner,
                                'building_only_MAE': before, 'building_plus_weather_MAE': after,
                                'weather_minus_building_MAE': float(delta.mean()),
                                'delta_ci95_low': float(low), 'delta_ci95_high': float(high),
                                'MAE_reduction_pct': 100 * (before - after) / before if before else None,
                                'test_rows': len(test), 'test_buildings': int(test.building_id.nunique())})
        for typ, group in test.groupby('property_type'):
            positions = test.index.get_indexer(group.index)
            type_rows.append({'family': family, 'property_type': typ,
                              'test_rows': len(group), 'test_buildings': int(group.building_id.nunique()),
                              'building_only_MAE': float(paired['building_only'][positions].mean()),
                              'building_plus_weather_MAE': float(paired['building_plus_weather'][positions].mean()),
                              'limited_test_support': group.building_id.nunique() < settings['min_report_test_buildings']})
    baseline = fit_model('property_type_median', train[['property_type', 'site_eui']], seed, trees)
    baseline_prediction = predict(baseline, test[['property_type']])
    predictions['pred_property_type_median'] = baseline_prediction
    metric_rows.append({'family': 'property_type_median', 'arm': 'reference', 'primary_family': False,
                        **metrics(test, baseline_prediction)})
    chosen = next(row for row in comparison_rows if row['primary_family'])
    delta, low, high = (chosen[key] for key in ['weather_minus_building_MAE', 'delta_ci95_low', 'delta_ci95_high'])
    interpretation = ('The paired interval lies below zero: adding weather lowered MAE in this evaluation.'
                      if high < 0 else 'The paired interval lies above zero: adding weather raised MAE in this evaluation.'
                      if low > 0 else 'The paired interval includes zero: this evaluation does not establish a clear MAE change from adding weather.')
    out = ROOT / 'outputs/weather_comparison' / args.cohort
    out.mkdir(parents=True, exist_ok=True)
    (out / 'COMPLETE').unlink(missing_ok=True)
    pd.DataFrame(validation_rows).to_csv(out / 'validation_metrics.csv', index=False)
    pd.DataFrame(metric_rows).to_csv(out / 'test_metrics.csv', index=False)
    pd.DataFrame(comparison_rows).to_csv(out / 'weather_effect.csv', index=False)
    pd.DataFrame(type_rows).to_csv(out / 'per_type_weather_effect.csv', index=False)
    predictions.to_csv(out / 'heldout_predictions.csv', index=False)
    frame[['building_id', 'year', 'property_type', 'split']].to_csv(out / 'split_membership.csv', index=False)
    split_counts = {role: {'rows': len(part), 'buildings': int(part.building_id.nunique())}
                    for role, part in parts.items()}
    lines = ['# Weather-focused comparison', '',
             f'Cohort: {args.cohort}. Test sample: {len(test):,} records from {test.building_id.nunique():,} buildings.', '',
             f'Primary family: **{winner}**, selected by building-only validation MAE before inspecting test scores.', '',
             '| Model family | Building-only MAE | Building + weather MAE | Weather minus building MAE | 95% paired interval |',
             '|---|---:|---:|---:|---|']
    for row in comparison_rows:
        lines.append(f"| {row['family']} | {row['building_only_MAE']:.4f} | {row['building_plus_weather_MAE']:.4f} | {row['weather_minus_building_MAE']:+.4f} | [{row['delta_ci95_low']:+.4f}, {row['delta_ci95_high']:+.4f}] |")
    lines += ['', interpretation, '',
              'Negative weather-minus-building MAE favors weather. MAE is in kBtu/ft²/year.', '',
              'Both arms use log floor area, building age, latitude, longitude, reporting year, occupancy, and property type. '
              'The weather arm additionally uses mean temperature, precipitation, heating degree days, cooling degree days, and hot-day count. '
              'Neither arm uses water, benchmark filer, or the broad property-type group.', '',
              'All preprocessing is fitted on training buildings. Calibration buildings remain reserved and unused. '
              'The same test buildings and rows are used for each pair. Intervals resample entire test buildings 500 times; '
              'they are conditional on this split and the fitted models. Other model families and property-type rows are sensitivity diagnostics.', '',
              'This is a follow-up analysis using an already examined test sample; it is not a new independent confirmation. '
              'It measures prediction for unseen buildings in the recorded period, not future-year forecasting or the causal effect of weather. '
              'Annual weather from three stations over three years has limited variation; a small gain does not show that weather has no physical effect.', '',
              'Existing water-inclusive results remain in their original folders. The paper and original final HTML report are not rewritten by this script.']
    (out / 'weather_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    inputs = [source, ROOT / 'config.yml', Path(__file__), ROOT / 'src/project.py',
              ROOT / 'src/features.py', ROOT / 'src/property_models.py']
    manifest = {'cohort': args.cohort, 'seed': seed, 'forest_trees': trees,
                'site_eui_model_max': cfg['site_eui_model_max'], 'feature_blocks': ARMS,
                'predictor_columns': predictors, 'primary_family': winner,
                'selection_rule': 'lowest building-only validation MAE among ridge, forest, boosting',
                'split_counts': split_counts, 'bootstrap_replicates': 500,
                'input_sha256': {str(path.relative_to(ROOT)): digest(path) for path in inputs},
                'artifact_sha256': {path.name: digest(path) for path in sorted(out.iterdir())
                                   if path.is_file() and path.name not in ['run_manifest.json', 'COMPLETE']}}
    (out / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'COMPLETE').write_text('Weather comparison finished.\n')
    print('\n' + '\n'.join(lines[:14]), flush=True)
    print(f'\nSaved report: {out / "weather_results.md"}', flush=True)


if __name__ == '__main__':
    main()
