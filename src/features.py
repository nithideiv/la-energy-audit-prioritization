"""Row-level feature engineering shared by the legacy (step 07) and property-type (step 11) models.

Every feature here is computed from a building's own reported characteristics, its location, or
same-year weather. None uses Site EUI, emissions, ENERGY STAR scores, or weather-normalized EUI,
and nothing is learned across rows, so these functions cannot leak targets between train and test
buildings. Anything that does learn from rows (rare-category grouping, target encoding) lives in
the model pipeline and is fit on training buildings only.
"""
import numpy as np
import pandas as pd

from project import haversine_miles, load_config

# Downtown Los Angeles (City Hall); distance from here is a crude urban-core / climate-gradient proxy.
DOWNTOWN = (34.0537, -118.2428)

# Coarse use groups. Thin property types (a few dozen of the 70+ types have under 10 buildings) borrow
# strength from their group instead of resting on an almost-empty one-hot column. Matching is by
# keyword so a type that appears in a later download still lands somewhere sensible.
TYPE_GROUP_RULES = [
    ("Residential", ["multifamily", "senior living", "residence hall", "residential care", "dormitory"]),
    ("Lodging", ["hotel", "lodging"]),
    # "non-refrigerated" must be caught before the cold-storage keyword, which it contains.
    ("Storage and logistics", ["non-refrigerated"]),
    ("Cold storage", ["refrigerated warehouse"]),
    ("Storage and logistics", ["warehouse", "distribution", "storage", "parking"]),
    ("Data and labs", ["data center", "laboratory", "technology/science"]),
    ("Healthcare", ["hospital", "medical", "outpatient", "urgent care", "surgical", "clinic"]),
    ("Food service and sales", ["supermarket", "grocery", "restaurant", "food", "bar/nightclub", "convenience"]),
    ("Retail", ["retail", "mall", "strip", "lifestyle", "dealership", "wholesale", "personal services",
                "other - services"]),
    ("Education", ["school", "college", "university", "education", "daycare"]),
    ("Public safety and civic", ["fire station", "police", "courthouse", "post office", "public services",
                                 "mailing"]),
    ("Office and finance", ["office", "bank", "financial", "veterinary"]),
    ("Industrial and utility", ["manufacturing", "industrial", "energy/power", "utility", "vehicle repair",
                                "repair services"]),
    ("Assembly and recreation", ["worship", "theater", "performing", "museum", "fitness", "bowling", "rink",
                                 "arena", "convention", "meeting", "community center", "recreation",
                                 "entertainment", "transportation"]),
]

# California energy code milestones: Title 24 first applied in 1978, and the 2013 revision was a large step.
ERA_BREAKS = [(1950, "pre-1950"), (1978, "1950-1977"), (2000, "1978-1999"), (2013, "2000-2012")]

# Feature blocks, so each group can be ablated on its own. Order matters only for reporting.
NUMERIC_BLOCKS = {
    "base": ["log_floor_area", "building_age", "latitude", "longitude", "year", "occupancy"],
    "weather": ["mean_temp_f", "total_prcp_mm", "hdd65", "cdd65", "hot_days_90f"],
    "water": ["log_water_kgal", "log_water_gal_per_ft2"],
    "composition": ["log_number_of_buildings", "log_area_per_building"],
    "geography": ["dist_downtown_mi", "station_distance_miles"],
    "vintage": ["pre_code_1978", "year_built_missing"],
}
CATEGORICAL_BLOCKS = {
    "base": ["property_type"],
    "type_group": ["type_group"],
    "vintage": ["vintage_era"],
    "geography": ["station_id"],
    "ownership": ["city_owned"],
    "filer": ["benchmark_entity_g"],
    "location_codes": ["postal_code_g", "ain_g"],
}
# Categorical columns with hundreds of values. The model pipeline folds values seen in under ~1% of
# training rows into one "infrequent" level; low-cardinality columns such as property type keep every level.
HIGH_CARDINALITY = {"benchmark_entity_g", "postal_code_g", "ain_g"}

# Blocks switched on by default, chosen by repeated building-grouped cross-validation on the training and
# validation buildings only (scripts/14_feature_ablation.py). Water and the property-type group clearly lower
# error; the filer is marginal. "composition", "geography", "vintage", "ownership" and "location_codes" are
# defined but off, because adding them to the default changed error by less than its standard error (or
# raised it). Water is on by default but always reported with and without it, because it is a second
# consumption record from the same filing (see README, "Feature blocks and the water caveat").
# config.yml (property_type_analysis.feature_blocks) overrides this list, so dropping water is a one-line edit.
FALLBACK_BLOCKS = ["base", "weather", "water", "type_group", "filer"]
ALL_BLOCKS = ["base", "weather", "water", "type_group", "filer",
              "composition", "geography", "vintage", "ownership", "location_codes"]


def configured_blocks():
    try:
        blocks = load_config()["property_type_analysis"].get("feature_blocks")
    except (OSError, KeyError):
        blocks = None
    blocks = list(blocks) if blocks else list(FALLBACK_BLOCKS)
    unknown = [b for b in blocks if b not in ALL_BLOCKS]
    if unknown:
        raise ValueError(f"Unknown feature block(s) in config.yml: {unknown}. Choose from {ALL_BLOCKS}.")
    if "base" not in blocks:
        raise ValueError("feature_blocks must include 'base' (floor area, age, location, year, occupancy, property type).")
    return blocks


DEFAULT_BLOCKS = configured_blocks()
NOT_ADOPTED = [b for b in ALL_BLOCKS if b not in DEFAULT_BLOCKS]
# The feature set before this change, kept so every comparison has an exact reference point.
LEGACY_BLOCKS = ["base", "weather"]


def type_group(property_type) -> str:
    text = str(property_type).lower()
    for group, keywords in TYPE_GROUP_RULES:
        if any(k in text for k in keywords):
            return group
    return "Other"


def vintage_era(year_built) -> str:
    if pd.isna(year_built):
        return "unknown"
    for limit, label in ERA_BREAKS:
        if year_built < limit:
            return label
    return "2013+"


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the derived columns the models use."""
    out = df.copy()
    out["property_type"] = out["property_type"].fillna("Unknown")
    out["log_floor_area"] = np.log(out["floor_area"])

    # Water: a separate utility record, not energy. Intensity is gallons per square foot per year.
    water = out["total_water_use_kgal"] if "total_water_use_kgal" in out else pd.Series(np.nan, index=out.index)
    out["log_water_kgal"] = np.log1p(water.where(water.gt(0)))
    gallons_per_ft2 = water.where(water.gt(0)) * 1000.0 / out["floor_area"]
    out["log_water_gal_per_ft2"] = np.log(gallons_per_ft2)

    buildings = out["number_of_buildings"].where(out["number_of_buildings"].ge(1))
    out["log_number_of_buildings"] = np.log(buildings)
    out["log_area_per_building"] = out["log_floor_area"] - out["log_number_of_buildings"]

    out["dist_downtown_mi"] = haversine_miles(out["latitude"], out["longitude"], *DOWNTOWN)
    if "station_distance_miles" not in out:
        out["station_distance_miles"] = np.nan

    out["pre_code_1978"] = np.where(out["year_built"].notna(), (out["year_built"] < 1978).astype(float), np.nan)
    out["year_built_missing"] = out["year_built"].isna().astype(float)
    out["vintage_era"] = out["year_built"].map(vintage_era)
    out["type_group"] = out["property_type"].map(type_group)
    out["station_id"] = out["station_id"].astype("object").where(out["station_id"].notna(), "none")

    category = out["ladbs_category"] if "ladbs_category" in out else pd.Series("", index=out.index)
    out["city_owned"] = category.astype("string").str.contains("CITY OWNED", na=False).map(
        {True: "city", False: "private"})

    # Code-like identifiers become strings here; rare values are grouped inside the model pipeline.
    def code(column, width=0):
        if column not in out:
            return pd.Series("none", index=out.index)
        text = out[column].astype("string").str.replace(r"\.0$", "", regex=True).str.strip()
        text = text.str.zfill(width) if width else text
        return text.fillna("none").astype(object)
    out["postal_code_g"] = code("postal_code")
    out["ain_g"] = code("ain", 3)
    entity = out["benchmark_entity"] if "benchmark_entity" in out else pd.Series("none", index=out.index)
    out["benchmark_entity_g"] = entity.astype("string").str.lower().str.replace(
        r"[,.]|\b(llc|inc|corp|co)\b", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip().fillna("none").astype(object)
    return out


def columns_for(blocks):
    """Numeric and categorical column lists for a set of feature blocks."""
    numeric = [c for b in blocks for c in NUMERIC_BLOCKS.get(b, [])]
    categorical = [c for b in blocks for c in CATEGORICAL_BLOCKS.get(b, [])]
    return numeric, categorical
