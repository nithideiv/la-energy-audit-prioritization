"""Checks that engineered features carry no target information and behave on messy inputs."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import (DEFAULT_BLOCKS, NUMERIC_BLOCKS, CATEGORICAL_BLOCKS, columns_for, engineer,
                      type_group, vintage_era)
from property_models import BLOCKS, FEATURES, fit_model, predict


def frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    types = np.array(["Multifamily Housing", "Office", "Hotel", "Self-Storage Facility", "Supermarket/Grocery Store"])
    return pd.DataFrame({
        "building_id": np.repeat(np.arange(n // 3).astype(str), 3),
        "year": np.tile([2023, 2024, 2025], n // 3),
        "property_type": rng.choice(types, n),
        "postal_code": rng.choice([90001, 90002, 91401], n),
        "ain": rng.choice(["028", "054", "035"], n),
        "year_built": rng.choice([1925., 1965., 1990., 2015., np.nan], n),
        "floor_area": rng.uniform(5000, 300000, n),
        "number_of_buildings": rng.choice([1., 2., 5.], n),
        "occupancy": rng.choice([60., 95., 100., np.nan], n),
        "latitude": rng.uniform(33.9, 34.2, n), "longitude": rng.uniform(-118.5, -118.2, n),
        "station_id": rng.choice(["USW00093134", "USW00023174"], n),
        "station_distance_miles": rng.uniform(1, 10, n),
        "building_age": rng.uniform(1, 100, n),
        "mean_temp_f": 65., "total_prcp_mm": 400., "hdd65": 1000., "cdd65": 1100., "hot_days_90f": 10.,
        "total_water_use_kgal": rng.choice([0., 150., 5000., np.nan, -3.], n),
        "benchmark_entity": rng.choice(["Vert Energy Group, Inc.", "Bay Efficiency, LLC", "Bay Efficiency", None], n),
        "ladbs_category": "20,000 to 49,999 sqft",
        "site_eui": rng.uniform(5, 200, n),
    })


def test_engineered_features_do_not_depend_on_the_target():
    f = frame()
    shuffled = f.assign(site_eui=f.site_eui.sample(frac=1, random_state=1).to_numpy())
    pd.testing.assert_frame_equal(engineer(f)[FEATURES], engineer(shuffled)[FEATURES])


def test_features_are_row_independent_so_nothing_crosses_building_splits():
    f = frame()
    whole = engineer(f)[FEATURES]
    for i in (0, 7, 31):
        pd.testing.assert_frame_equal(engineer(f.iloc[[i]])[FEATURES], whole.iloc[[i]])


def test_no_feature_is_named_after_energy_or_emissions():
    banned = ("eui", "emission", "star", "energy", "excess", "predicted", "residual")
    assert not [c for c in FEATURES if any(b in c.lower() for b in banned)]


def test_every_block_column_exists_after_engineering():
    out = engineer(frame())
    for blocks in (NUMERIC_BLOCKS, CATEGORICAL_BLOCKS):
        missing = [c for cols in blocks.values() for c in cols if c not in out.columns]
        assert not missing
    assert not [c for cols in BLOCKS.values() for c in cols if c not in out.columns]
    assert set(FEATURES) == set(sum(columns_for(DEFAULT_BLOCKS), []))


def test_bad_water_values_become_missing_not_infinite():
    out = engineer(frame())
    for column in ("log_water_kgal", "log_water_gal_per_ft2"):
        assert not np.isinf(out[column]).any()
    zero_or_negative_or_missing = ~out.total_water_use_kgal.gt(0)
    assert out.loc[zero_or_negative_or_missing, "log_water_gal_per_ft2"].isna().all()
    assert out.loc[~zero_or_negative_or_missing, "log_water_gal_per_ft2"].notna().all()


def test_water_columns_may_be_absent_from_an_older_model_table():
    f = frame().drop(columns=["total_water_use_kgal", "benchmark_entity", "ladbs_category", "ain"])
    out = engineer(f)
    assert out.log_water_kgal.isna().all() and (out.benchmark_entity_g == "none").all()


def test_type_groups_cover_common_types_and_fall_back_for_new_ones():
    assert type_group("Multifamily Housing") == "Residential"
    assert type_group("Refrigerated Warehouse") == "Cold storage"
    assert type_group("Non-Refrigerated Warehouse") == "Storage and logistics"
    assert type_group("Hospital (General Medical & Surgical)") == "Healthcare"
    assert type_group("Some Type Added Next Year") == "Other"


def test_vintage_eras_follow_code_milestones_and_missing_is_explicit():
    assert [vintage_era(y) for y in (1900, 1950, 1977, 1978, 1999, 2000, 2012, 2013)] == [
        "pre-1950", "1950-1977", "1950-1977", "1978-1999", "1978-1999", "2000-2012", "2000-2012", "2013+"]
    assert vintage_era(np.nan) == "unknown"


def test_entity_names_are_normalised_so_llc_variants_merge():
    out = engineer(frame())
    assert "bay efficiency" in set(out.benchmark_entity_g) and "bay efficiency llc" not in set(out.benchmark_entity_g)


def test_models_predict_for_unseen_categories_and_missing_water():
    train = engineer(frame(90, seed=1))
    new = engineer(frame(30, seed=2)).iloc[:6].copy()
    new["property_type"] = "A Type Never Seen In Training"
    new["type_group"] = "Other"
    new["benchmark_entity_g"] = "an entity never seen"
    new["log_water_gal_per_ft2"] = np.nan
    for name in ("ridge", "absolute_boosting", "random_forest", "property_type_median"):
        result = predict(fit_model(name, train, 461, 20), new)
        assert result.shape == (6,) and np.isfinite(result).all() and (result >= 0).all()


def test_a_model_with_fewer_blocks_ignores_extra_columns_in_the_frame():
    train = engineer(frame(90, seed=1))
    model = fit_model("absolute_boosting", train, 461, 20, blocks=["base"])
    assert predict(model, train.head(5)).shape == (5,)


def test_config_can_drop_water_and_bad_block_names_are_rejected(monkeypatch):
    import features
    import pytest
    monkeypatch.setattr(features, "load_config", lambda: {"property_type_analysis": {"feature_blocks": ["base", "weather", "type_group"]}})
    blocks = features.configured_blocks()
    numeric, _ = columns_for(blocks)
    assert "water" not in blocks and not [c for c in numeric if "water" in c]
    monkeypatch.setattr(features, "load_config", lambda: {"property_type_analysis": {"feature_blocks": ["base", "wather"]}})
    with pytest.raises(ValueError, match="Unknown feature block"):
        features.configured_blocks()
    monkeypatch.setattr(features, "load_config", lambda: {"property_type_analysis": {"feature_blocks": ["water"]}})
    with pytest.raises(ValueError, match="must include 'base'"):
        features.configured_blocks()


def test_default_blocks_match_config_yml():
    import features
    from project import load_config
    assert features.DEFAULT_BLOCKS == load_config()["property_type_analysis"]["feature_blocks"]
