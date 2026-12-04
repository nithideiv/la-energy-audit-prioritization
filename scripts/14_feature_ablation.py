"""Which feature blocks lower error? Repeated building-grouped cross-validation on development buildings.

Uses only the training and validation buildings of the step-11 split, so the calibration and test
buildings never influence which features are kept. The model is the same absolute-error boosting
candidate that step 11 selects. Fold assignment is reshuffled for each repeat and every comparison
is paired (same folds), because single-split differences below about 0.1 kBtu/ft2 are within noise.

Writes outputs/feature_ablation.csv. Run steps 03 and 05 first.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import DEFAULT_BLOCKS, LEGACY_BLOCKS, NOT_ADOPTED, columns_for, engineer
from project import load_config
from property_models import assign_splits, cohort_masks, fit_model, predict

COHORTS = ["stable_single_building", "all_eligible"]
DEFAULT_LABEL = "4. + benchmark filer (= default)"
OLD_LABEL = "1. old features (base + weather)"


def configurations():
    """Name -> blocks: a ladder from the old features, then leave-one-out and add-one around the default."""
    configs = {OLD_LABEL: LEGACY_BLOCKS,
               "2. + water": LEGACY_BLOCKS + ["water"],
               "3. + property-type group": LEGACY_BLOCKS + ["water", "type_group"],
               DEFAULT_LABEL: DEFAULT_BLOCKS}
    for block in DEFAULT_BLOCKS:
        if block != "base":
            configs[f"default minus {block}"] = [b for b in DEFAULT_BLOCKS if b != block]
    for block in NOT_ADOPTED:
        configs[f"default plus {block} (not adopted)"] = DEFAULT_BLOCKS + [block]
    return configs


def oof_mae(dev, blocks, folds, seed, trees):
    prediction = np.zeros(len(dev))
    for train_ix, test_ix in folds:
        model = fit_model("absolute_boosting", dev.iloc[train_ix], seed, trees, blocks=blocks)
        prediction[test_ix] = predict(model, dev.iloc[test_ix])
    return mean_absolute_error(dev.site_eui, prediction)


def main():
    cfg = load_config()
    settings = cfg["property_type_analysis"]
    seed, repeats = cfg["random_state"], settings.get("ablation_repeats", 5)
    df = pd.read_csv(ROOT / "data/processed/model_table.csv", dtype={"building_id": str, "ain": str})
    valid = (df.site_eui.gt(0) & df.site_eui.le(cfg["site_eui_model_max"]) & df.floor_area.gt(0)
             & df.station_id.notna() & df.mean_temp_f.notna() & df.building_id.notna())
    df = engineer(df.loc[valid].reset_index(drop=True))
    df["split"] = assign_splits(df, seed)
    masks = cohort_masks(df, settings["common_type_min_train_buildings"])
    configs = configurations()
    rows = []
    for cohort in COHORTS:
        frame = df[masks[cohort]]
        dev = frame[frame.split.isin(["train", "validation"])].reset_index(drop=True)
        print(f"{cohort}: {len(dev):,} rows, {dev.building_id.nunique():,} development buildings, "
              f"{repeats} repeats x 5 folds", flush=True)
        splits = [list(GroupKFold(n_splits=5, shuffle=True, random_state=seed + r).split(dev, groups=dev.building_id))
                  for r in range(repeats)]
        # Reference points: the training-fold property-type median and the old feature set.
        medians = []
        for folds in splits:
            prediction = np.zeros(len(dev))
            for train_ix, test_ix in folds:
                train = dev.iloc[train_ix]
                median = train.groupby("property_type").site_eui.median()
                prediction[test_ix] = dev.iloc[test_ix].property_type.map(median).fillna(train.site_eui.median())
            medians.append(mean_absolute_error(dev.site_eui, prediction))
        scores = {name: np.array([oof_mae(dev, blocks, folds, seed, settings["forest_trees"]) for folds in splits])
                  for name, blocks in configs.items()}
        reference = scores[DEFAULT_LABEL]
        old = scores[OLD_LABEL]
        medians = np.array(medians)
        for name, blocks in configs.items():
            s = scores[name]
            diff = s - reference
            vs_old = s - old
            rows.append({
                "cohort": cohort, "configuration": name, "blocks": "+".join(blocks),
                "n_columns": sum(len(c) for c in columns_for(blocks)), "repeats": repeats,
                "cv_MAE": s.mean(), "cv_MAE_sd_over_repeats": s.std(ddof=1) if repeats > 1 else np.nan,
                "minus_default": diff.mean(), "minus_default_se": diff.std(ddof=1) / np.sqrt(repeats) if repeats > 1 else np.nan,
                "minus_old_features": vs_old.mean(),
                "minus_old_features_se": vs_old.std(ddof=1) / np.sqrt(repeats) if repeats > 1 else np.nan,
                "type_median_cv_MAE": medians.mean(), "development_rows": len(dev),
                "development_buildings": dev.building_id.nunique(),
            })
            print(f"  {name:<52} MAE {s.mean():7.3f}   vs default {diff.mean():+.3f} (se {rows[-1]['minus_default_se']:.3f})",
                  flush=True)
        print(f"  {'property-type median reference':<52} MAE {medians.mean():7.3f}", flush=True)
    out = ROOT / "outputs/feature_ablation.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
