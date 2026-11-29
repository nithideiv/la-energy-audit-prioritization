"""Remove each use from training and evaluation; compare on fixed retained test rows.

Exploratory sensitivity on the project's existing building-grouped 20% holdout.
All years of any building ever reporting the excluded type are omitted. Original
rankings and model outputs are never overwritten. Negative delta MAE is better.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/type_exclusion'


def bootstrap_delta(y, before, after, ids, seed=461, n=2000):
    """Paired building bootstrap, with pooled row-weighted MAE in every draw."""
    loss = pd.DataFrame({'building': ids, 'delta': np.abs(y-after)-np.abs(y-before)})
    g = loss.groupby('building').delta.agg(['sum', 'size'])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        positions = rng.integers(0, len(g), len(g))
        values.append(g['sum'].to_numpy()[positions].sum()/g['size'].to_numpy()[positions].sum())
    return np.quantile(values, [.025, .975])


def baseline_median(train, test):
    return test.property_type.map(train.groupby('property_type').site_eui.median()).fillna(train.site_eui.median()).to_numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'COMPLETE').unlink(missing_ok=True)
    (OUT / 'experiment_script.py').write_bytes(Path(__file__).read_bytes())
    spec = importlib.util.spec_from_file_location('models', ROOT / 'scripts/07_model_and_rank.py')
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    cfg = models.load_config()
    seed = cfg['random_state']
    source = ROOT / 'outputs/oof_predictions.csv'
    df = pd.read_csv(source, dtype={'building_id': str})
    # Reconstruct the model sample and verify the saved OOF file matches it.
    raw = pd.read_csv(ROOT / 'data/processed/model_table.csv', dtype={'building_id': str})
    raw = raw[raw.site_eui.notna() & raw.floor_area.gt(0) & raw.station_id.notna()
              & raw.mean_temp_f.notna() & raw.site_eui.le(cfg['site_eui_model_max'])].reset_index(drop=True)
    pd.testing.assert_frame_equal(df[['building_id','year','site_eui','property_type']],
                                  raw[['building_id','year','site_eui','property_type']])
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(df, groups=df.building_id))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    assert set(train.building_id).isdisjoint(test.building_id)
    features = models.BASE_NUM + models.WEATHER + models.CAT
    factories = {
        'linear_weather': lambda: models.pipeline(LinearRegression(), models.BASE_NUM + models.WEATHER),
        'rf_weather': lambda: models.pipeline(RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=8, random_state=seed), models.BASE_NUM + models.WEATHER),
    }
    baseline = {}
    metric_file = pd.read_csv(ROOT / 'outputs/model_metrics.csv')
    for name, factory in factories.items():
        fit = factory().fit(train[features], train.site_eui)
        baseline[name] = fit.predict(test[features])
        actual = models.metrics(test.site_eui, baseline[name])
        expected = metric_file[(metric_file.model == name) & (metric_file.scope == 'fixed_20pct_heldout_buildings')].iloc[0]
        for key, value in actual.items():
            assert np.isclose(value, expected[key], rtol=1e-8, atol=1e-8), (name, key, value, expected[key])
        print('Reproduced baseline:', name, actual, flush=True)
    baseline['property_type_median'] = baseline_median(train, test)
    test[['building_id', 'year', 'property_type', 'site_eui']].to_csv(OUT / 'heldout_rows.csv', index=False)
    types = df.property_type.value_counts().index.tolist()
    metadata = {
        'scope': 'fixed_20pct_heldout_buildings', 'seed': seed, 'types': types,
        'sklearn_version': sklearn.__version__, 'modeled_rows': len(df),
        'training_rows': len(train), 'test_rows': len(test),
        'training_buildings': train.building_id.nunique(), 'test_buildings': test.building_id.nunique(),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'script_snapshot': 'experiment_script.py',
        'bootstrap_replicates': 2000,
        'interpretation': 'Exploratory, one fixed split; intervals conditional on fitted models, not adjusted for multiple comparisons. Negative after-minus-before MAE indicates improvement on identical retained test rows.',
        'exclusion': 'Remove all years of buildings ever observed with the omitted type, from both original training and original test partitions.',
    }
    (OUT / 'experiment.json').write_text(json.dumps(metadata, indent=2))
    rows, subgroup_rows, arrays = [], [], {f'baseline_{k}': v for k,v in baseline.items()}
    started = time.monotonic()
    for pos, omitted in enumerate(types):
        excluded_ids = set(df.loc[df.property_type == omitted, 'building_id'])
        tr = train.loc[~train.building_id.isin(excluded_ids)]
        keep = ~test.building_id.isin(excluded_ids)
        te = test.loc[keep]
        assert not set(tr.building_id) & excluded_ids
        assert not set(te.building_id) & excluded_ids
        assert set(tr.building_id).isdisjoint(te.building_id)
        y = te.site_eui.to_numpy()
        for name in [*factories, 'property_type_median']:
            if name == 'property_type_median':
                pred = baseline_median(tr, te)
            elif len(tr) == len(train):
                pred = baseline[name][keep]
            else:
                fit = factories[name]().fit(tr[features], tr.site_eui)
                pred = fit.predict(te[features])
            before = baseline[name][keep]
            pre, post = models.metrics(y, before), models.metrics(y, pred)
            ci = bootstrap_delta(y, before, pred, te.building_id.to_numpy(), seed)
            row = {'omitted_type': omitted, 'model': name, 'omitted_type_rows': int((df.property_type == omitted).sum()),
                   'excluded_buildings': len(excluded_ids), 'remaining_train_rows': len(tr),
                   'remaining_test_rows': len(te), 'remaining_test_buildings': te.building_id.nunique(),
                   **{f'before_{k}':v for k,v in pre.items()}, **{f'after_{k}':v for k,v in post.items()},
                   'delta_MAE': post['MAE']-pre['MAE'], 'delta_MAE_ci95_low':ci[0], 'delta_MAE_ci95_high':ci[1]}
            rows.append(row)
            full = np.full(len(test), np.nan); full[keep] = pred
            arrays[f'exclude_{pos}_{name}'] = full
            for target in te.property_type.unique():
                mask = te.property_type.eq(target).to_numpy()
                subgroup_rows.append({'omitted_type': omitted, 'model': name, 'evaluated_type': target,
                    'test_rows': int(mask.sum()), 'test_buildings': te.loc[mask].building_id.nunique(),
                    'before_MAE': float(np.abs(y[mask]-before[mask]).mean()),
                    'after_MAE': float(np.abs(y[mask]-pred[mask]).mean())})
        pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
        pd.DataFrame(subgroup_rows).to_csv(OUT / 'by_evaluated_type.csv', index=False)
        np.savez_compressed(OUT / 'predictions.npz', **arrays)
        rf = rows[-2]
        print(f"{pos+1}/{len(types)} excluded {omitted}: RF MAE {rf['before_MAE']:.4f} -> {rf['after_MAE']:.4f}, delta {rf['delta_MAE']:+.4f}; elapsed {(time.monotonic()-started)/60:.1f}m", flush=True)
    (OUT / 'COMPLETE').write_text('All exclusions completed.\n')


if __name__ == '__main__':
    main()
