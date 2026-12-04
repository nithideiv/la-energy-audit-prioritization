# LA Building Energy Audit Prioritization

Project downloads 2023–2025 Los Angeles EBEWE records and NOAA GHCN-Daily observations, cleans and joins them, compares building-only and building-plus-weather regression models using building-grouped validation, and produces a cautious audit-priority ranking. A second analysis (`12_property_type_results.py`, `13_property_type_extras.py`, `17_final_report.py`) asks whether per-property-type models beat one general model, recommends which model to use for which property type, and reports feature importance and fairness by property type.

## Research question

Can building characteristics, location, reporting year, and annual weather predict Site Energy Use Intensity (Site EUI), and which buildings show repeated positive out-of-fold residuals during 2023–2025?

The ranking is a screening tool—not proof of inefficiency or guaranteed retrofit savings. Large residuals can reflect occupancy, operating hours, unusual uses, or reporting errors.

## 1. Setup

Use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run order

Script numbers refer to filename prefixes. The main held-out analysis runs `12_property_type_results.py`, `13_property_type_extras.py`, then `17_final_report.py`; `11_fairness_evaluation.py` belongs to the separate legacy path. Use the execution order below for dependencies.

### Path A: the canonical results (what the final report and paper use)

Run these in order. Each line needs everything above it.

```bash
python scripts/01_download_buildings.py
python scripts/02_download_weather.py
python scripts/03_clean_buildings.py
python scripts/04_geocode_buildings.py --prepare
# Upload data/interim/census_batch_input.csv at the Census batch geocoder. Here's the set up:
#   Address file: census_batch_input.csv
#   Benchmark:    Public_AR_Current
#   Vintage:      Current_Current
# Save its result as data/raw/census_batch_result.csv, then run:
python scripts/04_geocode_buildings.py --parse data/raw/census_batch_result.csv
python scripts/05_build_model_table.py
python scripts/06_eda.py                       # writes eda_manifest.json, which step 17 checks
python scripts/12_property_type_results.py     # per-type models, portfolio, held-out test, importance, HTML report
python scripts/13_property_type_extras.py      # recommendation table, fairness, interval coverage, audit cards
python scripts/17_final_report.py              # canonical report with checked figures, tables, and provenance
python scripts/14_feature_ablation.py          # optional: evidence for the feature blocks; independent of 12/13/17
python scripts/18_weather_comparison.py        # optional: building-only vs building+weather with no water inputs (the weather question)
pytest -q tests
```

`17_final_report.py` refuses to run if the model table changed after step 12 fitted. Whenever steps 3 to 5 change `model_table.csv`, rerun `06`, `12`, `13`, `17` in that order.

### Path B: the original out-of-fold analysis and ranking (legacy)

These need only steps 1 to 5 and do not feed Path A. Order matters inside this path: `09` reads the outputs of `07`, `08` and `10`, and `11_fairness_evaluation` reads `07` and `10`.

```bash
python scripts/07_model_and_rank.py            # models, OOF predictions, audit ranking (slow: about 25 minutes on 2 cores)
python scripts/08_cluster.py                   # exploratory k-means
python scripts/10_peer_compare.py              # like-for-like peer comparisons and peer ranking
python scripts/09_report_figures.py            # report figures + report_stats.json (seconds; trains nothing)
python scripts/11_fairness_evaluation.py       # descriptive peer-shortlist and per-type error tables
```

`07` is the only script here that takes long. On a small machine run it detached (`nohup setsid python scripts/07_model_and_rank.py > step07.log 2>&1 &`) so a closed terminal does not kill it.

### Path C: the type-exclusion experiment (optional, exploratory)

Needs `outputs/oof_predictions.csv` and `outputs/model_metrics.csv` from `07`, so run Path B's step `07` first. It is long (two models refit for each of the 72 property types).

```bash
python scripts/15_type_exclusion_experiment.py   # writes outputs/type_exclusion/, ends with a COMPLETE marker
python scripts/16_type_exclusion_figures.py      # paired before/after bars; refuses to run without COMPLETE
```

### Everything at a glance

| Order | Script | Path | Needs | Writes |
|---|---|---|---|---|
| 1 | `01_download_buildings.py` | all | LA open-data portal | `data/raw/ebewe_all.csv` |
| 2 | `02_download_weather.py` | all | NOAA GHCN-Daily, `config.yml` | `data/raw/weather/*.csv`, `data/interim/weather_daily.csv`, `data/processed/weather_annual.csv` |
| 3 | `03_clean_buildings.py` | all | raw EBEWE | `data/processed/buildings_clean.csv`, `outputs/data_quality_report.json` |
| 4 | `04_geocode_buildings.py` | all | cleaned buildings, Census batch result (manual step) | `data/interim/census_batch_input.csv`, `data/interim/geocodes.csv`, `outputs/geocoding_report.json` |
| 5 | `05_build_model_table.py` | all | cleaned buildings, geocodes, annual weather | `data/processed/model_table.csv`, `outputs/join_report.json`, building review flags |
| 6 | `06_eda.py` | A | model table | EDA figures, `outputs/missingness.csv`, `outputs/eda_manifest.json` |
| 7 | `12_property_type_results.py` | A | model table (needs `number_of_buildings`, `needs_data_review`, `total_water_use_kgal`, `benchmark_entity`), `config.yml` | `outputs/property_type_results/`: held-out predictions, per-type metrics, calibration predictions, importance, `feature_set_comparison_<cohort>.csv`, HTML report, `run_manifest.json` |
| 8 | `13_property_type_extras.py` | A | outputs of `12_property_type_results.py` | recommendation table, interval coverage, selection fairness, held-out audit screen, figures 08 to 12, building audit cards |
| 9 | `17_final_report.py` | A | scripts 06, 12, 13 and their manifests | `outputs/final_report/` (HTML report, tables, figures, cards, manifest), `docs/final_results.md` |
| 10 | `14_feature_ablation.py` | A (optional) | model table, `config.yml` | `outputs/feature_ablation.csv`: repeated building-grouped CV on development buildings only |
| 11 | `18_weather_comparison.py` | A (optional) | model table, `config.yml` | `outputs/weather_comparison/<cohort>/`: `weather_effect.csv` (MAE change from adding weather, with bootstrap interval), `test_metrics.csv`, `per_type_weather_effect.csv`, `weather_results.md` (tracked snapshot: [docs/weather_results.md](docs/weather_results.md)). Uses no water, filer or type-group inputs |
| B1 | `07_model_and_rank.py` | B | model table | `model_metrics.csv`, `oof_predictions.csv`, `audit_priority_ranking.csv`, `model_ranking_stability.csv`, `extreme_site_eui_review.csv`. Also scores absolute-error boosting on the old (`hgb_weather`) and engineered (`hgb_full`) feature sets on the same folds; the ranking still uses `rf_weather` |
| B2 | `08_cluster.py` | B | model table | cluster tables |
| B3 | `10_peer_compare.py` | B | model table | `peer_comparisons_annual.csv`, `audit_peer_ranking.csv`, peer sensitivity files |
| B4 | `09_report_figures.py` | B | outputs of 03, 04, 05, 07, 08, 10 | `report_fig1` to `report_fig5`, `outputs/report_stats.json` |
| B5 | `11_fairness_evaluation.py` | B | `07` and `10` outputs | `outputs/fairness_*.csv` (peer-shortlist rates by property type and size quartile, per-type prediction errors) |
| C1 | `15_type_exclusion_experiment.py` | C | `07` outputs, model table | `outputs/type_exclusion/` (`summary.csv`, `by_evaluated_type.csv`, `heldout_rows.csv`, `predictions.npz`, `COMPLETE`) |
| C2 | `16_type_exclusion_figures.py` | C | `outputs/type_exclusion/` | `outputs/figures/report_fig6_type_exclusion.*`, `type_exclusion_all_types.*` |

Script 13 options:

```bash
python scripts/13_property_type_extras.py --cohort stable_single_building   # default; other cohorts: all_eligible, common_types
python scripts/13_property_type_extras.py --building-id 10353               # card for a specific building (repeatable)
python scripts/13_property_type_extras.py --interval scaled                 # type-scaled interval radius instead of constant
python scripts/13_property_type_extras.py --no-report                       # do not insert the extras into the HTML report
```

Script 12 reads the `property_type_analysis` block of `config.yml` (forest size, minimum buildings for a specialist model, minimum validation gain, enabled `feature_blocks`, ablation repeats). `13_property_type_extras.py` reads only what `12_property_type_results.py` wrote, so rerun that first if it reports a missing file. `17_final_report.py` must be run with script 13 using its default cohort, because it uses the stable-single-building cohort.

The three root runners are intentional: `run_all.py` runs the full pipeline, including slow scripts 07 and 15 and the manual geocoding checkpoint; `run_all_tests.py` runs only the tests; `run_weather_tests.py` runs the weather comparison and tests.

The Census batch geocoder is deliberately a manual checkpoint so no addresses are sent without a team member reviewing the file. If the LA download already includes reliable latitude/longitude, Step 4 will use those and may not need a batch upload. Geocodes accumulate in `data/interim/geocodes.csv`, so after a fresh download only addresses not yet matched are prepared for upload.

## 3. Outputs

Data files:

- `data/processed/buildings_clean.csv`: cleaned building-year rows
- `data/processed/buildings_excluded.csv`: excluded building-years with a specific exclusion reason
- `data/processed/weather_annual.csv`: station-year weather features
- `data/processed/model_table.csv`: modeling table after nearest-station join

Reports and tables in `outputs/`:

- `data_quality_report.json`: exclusions, duplicates, coverage, the source column used for the year (`year_source_column`), and usable rows per year (`usable_rows_by_year`).
  `excluded_rows_by_year_and_compliance_status` counts excluded records by year and compliance status after duplicate removal.
  Each excluded record is counted once, even if both floor area and Site EUI are invalid.
  Status labels are trimmed and upper-cased. Missing or blank statuses (including a missing source column) use `UNKNOWN`.
  Only year/status groups with exclusions are included.
- `geocoding_report.json`: match rate
- `join_report.json`: rows geocoded and joined to weather, median station distance
- `missingness.csv`: missing fraction per column in the model table
- `model_metrics.csv`: grouped out-of-fold and fixed held-out metrics, including baselines
- `oof_predictions.csv`: predictions made without training on the scored building
- `extreme_site_eui_review.csv`: rows above the Site EUI cap (`site_eui_model_max` in `config.yml`), set aside for review and not modeled
- `audit_priority_ranking.csv`: three-year candidate ranking, with `actual_to_predicted_ratio` and a `check_data_first` flag (ratio above 5) for likely data problems or special uses; the flag does not change `priority_rank`. `rank_excluding_flagged` numbers only the unflagged rows (blank for flagged ones); use it for any shortlist shown to a reader. In the committed ranking, 67 of 2,572 candidates are flagged, but 53 of them fall in the top decile (258 buildings), so the unfiltered top of the list is full of probable reporting errors
- `building_consistency_flags.csv`, `building_data_review_queue.csv`: buildings whose reported area, year built, property type, or number of buildings need review, with the reported values for each year.
- `peer_comparisons_annual.csv`, `audit_peer_ranking.csv`: direct comparisons with the 10 nearest same-type, same-year peers, matched on size, age, location, and occupancy. Only stable one-building records with at least 8 peers are compared. `check_data_first` flags an average actual-to-peer-median ratio above 5.
- `peer_outlier_review.csv`: annual peer comparisons for every `check_data_first` candidate, to review before recommending an audit.
- `peer_ranking_sensitivity.csv`, `peer_sensitivity_summary.csv`: rankings for 8, 10, and 15 peers and the overlap of their top deciles.
- `model_ranking_stability.csv`: top-decile overlap (Jaccard) across models
- `fairness_building_evaluation.csv`, `fairness_property_type.csv`, `fairness_size_quartile.csv`, `fairness_prediction_errors.csv`: descriptive peer-shortlist selection rates and OOF error by property type and size quartile (`11_fairness_evaluation.py`); no demographic fairness claim
- `feature_ablation.csv`: feature-block evidence (`14_feature_ablation.py`)
- `cluster_selection.csv`, `cluster_summary.csv`, `building_year_clusters.csv`: exploratory k-means results
- `report_stats.json`: every number quoted in the report (variable summaries, weather-effect bootstrap, residual persistence, ranking concentration, top 10, plus the metrics and reports above)

Figures in `outputs/figures/`:

- `site_eui_by_year.png`, `site_eui_by_property_type.png`, `cdd_vs_site_eui.png`: exploratory plots (step 6)
- `report_fig1_eui_distribution.png`, `report_fig2_correlations.png`, `report_fig3_model_mae.png`, `report_fig4_residual_persistence.png`, `report_fig5_ranking.png`: report figures (step 9)

### Per-property-type analysis (`12_property_type_results.py` and `13_property_type_extras.py`), in `outputs/property_type_results/`

Question: does fitting models for subsets of building types predict better than one general model, and which model should be used for which property type?

**Design.** Buildings are split into train / validation / calibration / test (50 / 20 / 10 / 20 %), with all years of a building in the same split. Models are frozen after the validation step, and the test set never influences which model is chosen for a type. The analysis is repeated on three cohorts (different ways to filter the data):

- `all_eligible`: every building that passes the basic modeling filters
- `common_types`: only property types with at least 100 training buildings
- `stable_single_building` (primary): one-building reporting boundary, floor area at least 1,000 ft², and no `needs_data_review` flag

**Candidate models.** Property-type median, ridge, random forest, and absolute-error gradient boosting. The best general model is selected on validation data.

**Thin buckets.** A property type is routed to its own specialist model only if it has at least 60 training and 20 validation buildings and the specialist improves validation MAE by at least 5% over the selected general model. Otherwise the type uses the general model. Types below `min_report_test_buildings` (20) test buildings are not reported separately.

**Intervals.** 90% split-conformal intervals from the calibration buildings (the largest absolute annual error per building), with a constant radius by default or a type-scaled radius with `--interval scaled`. Coverage varies by type, which is reported in `interval_coverage_by_type.csv` rather than hidden.

**Main files** (script 12):

- `heldout_predictions.csv`: general and portfolio prediction for every test building-year
- `per_type_test_metrics.csv`: per-type error for the general model, the portfolio, and the type median
- `calibration_predictions_<cohort>.csv`: calibration-split predictions used by script 13 for intervals
- `feature_block_importance.csv`: permutation importance by feature block and, for script 13, single columns and within-type scopes
- the HTML results report

**Main files** (script 13):

- `recommendations_by_type.csv`, `recommendations.md`: for each property type, which model to use and why (the takeaway table)
- `interval_coverage_by_type.csv`: observed coverage of the 90% interval by type
- `selection_fairness_by_type.csv`: error and audit-selection rate by property type
- `heldout_screen.csv`: audit screen applied to held-out buildings only
- Figures: 08 recommendation by type, 09 fairness by type, 10 interval coverage, 11 actual vs. predicted, 12 feature importance
- `figures/building_cards/<building_id>_audit_card.png`: the view for an individual building manager (reported vs. expected energy per year, typical error band, and why the building does or does not meet the audit screen)

Limitations to state when reporting these results: the analysis uses one split, so a specialist route that wins by a small margin is provisional; the common-types cohort depends on which buildings land in training; the audit ranking from script 13 covers held-out buildings only; interval coverage is uneven across property types.

### Rerunning with new data

Everything downstream of the download is recomputed from the data, so rerunning Path A (and Path B if you use it) updates all tables and figures. `09_report_figures.py` computes its labels (counts, medians, flagged totals, best model) from the outputs, so the figures stay consistent with the data. The property-type summary and final results are regenerated by scripts 12 and 17, respectively. Review the remaining narrative after a rerun using `outputs/report_stats.json` and `outputs/property_type_results/`. The LA portal is updated over time, so a later download can change counts slightly (an earlier download had 21,418 usable rows and the October 26, 2026 download had 21,523).

## 4. Methodological guardrails

- All rows from one building stay in the same fold or split.
- Imputation, one-hot encoding, scaling, and model fitting occur inside each training fold.
- Energy-derived variables (ENERGY STAR score, weather-normalized EUI, emissions, total energy) are not predictors. Engineered features (`src/features.py`) are computed row by row from a building's own reported characteristics, location, water use and same-year weather; nothing is learned across rows, and `tests/test_features.py` checks that shuffling Site EUI leaves every feature unchanged.
- Feature blocks were chosen from the training and validation buildings only (script 14), never from calibration or test buildings. Rare-category grouping for filer, ZIP and AIN uses training-row counts only.
- Rows with Site EUI above `site_eui_model_max` are set aside for review instead of being modeled.
- Buildings are ranked only if they have usable records in all three years and positive residuals in at least two years.
- `excess_kbtu = (actual Site EUI − predicted Site EUI) × floor area`.
- Negative residuals are retained in annual predictions; they are not silently set to zero.
- Rankings include model-choice sensitivity and top-decile overlap, not just one final ordered list.
- Treat `check_data_first` buildings as records to verify before treating them as audit candidates. When quoting a top-N list, use `rank_excluding_flagged` (or `top10_excluding_flagged` in `report_stats.json`), and note that special uses such as data centers, airports and museums can legitimately sit far above a general model's prediction.
- The legacy ranking is sorted by absolute excess kBtu, which favors large buildings, and it uses `rf_weather`, whose top-decile overlap with `hgb_full` is only about 0.62. Report the ranking as a screen, not a precise ordering.
- The peer ranking excludes records with changing reported core characteristics, multiple-building reporting boundaries, or floor area below 1,000 ft². It ranks only buildings above their peer median in at least two years and on average.
- Occupancy (`OCCUPANCY` in the raw file, a self-reported 0-100 percent) is tested only in the `*_occ` models, which are scored on the same folds and seed as their non-occupancy counterparts. It is blank only for buildings that never filed energy data, so it is missing in 0% of modeled rows. Values outside 0-100 are treated as missing. The ranking still uses `rf_weather`.
- In scripts 12–13, the test split never alters which model is routed to a property type, and a property type is never fit on its own below the training and validation thresholds in `config.yml`.

## 5. Interpreting the results

Compare models on the grouped out-of-fold rows of `model_metrics.csv` (the held-out rows use a different subset, so the two scopes are not directly comparable). The numbers below are the ones in the committed `outputs/model_metrics.csv` and `outputs/report_stats.json`; if you rerun, take new values from those files:

- Among the original candidates, a per-property-type median had the lowest MAE (22.4 kBtu/ft²), ahead of linear regression (24.7) and random forest (24.8); linear regression had the best RMSE and R² (0.15) of the three. Those models used only floor area, age, location, year and weather, so they could not beat knowing the property type.
- With the engineered features (`hgb_full`, absolute-error boosting, same folds) grouped out-of-fold MAE is 19.2, versus 21.6 for the same model on the old features (`hgb_weather`) and 22.4 for the median. On the fixed 20% held-out buildings it is 18.1 versus 20.8. Most of that gain comes from water use (see "Feature blocks and the water caveat").
- Annual weather barely moves error. Grouped out-of-fold MAE changes by +0.005 kBtu/ft² for linear regression (interval includes zero) and by -0.053 for random forest (interval [-0.104, -0.008]), about 0.2% of MAE. Treat weather as a negligible effect in these models, not a driver of prediction error. `scripts/18_weather_comparison.py` repeats the comparison with no water inputs on the held-out buildings ([tracked weather results](docs/weather_results.md)). In that follow-up, the validation-selected boosting family had MAE 19.6041 with building inputs and 19.8589 after adding weather: a +0.2548 change (95% paired building-bootstrap interval [+0.0413, +0.4727]). Adding weather worsened prediction in this comparison; these results do not estimate its physical or causal effect on energy use.
- The ranking is therefore best read as a screen for persistent unexplained use, not as a measure of inefficiency. `07_model_and_rank.py` uses the random forest with weather as its primary model, which is not the lowest-MAE model, so check `model_ranking_stability.csv` before relying on exact rank positions.

- Adding occupancy (`linear_weather_occ`, `rf_weather_occ`) lowered grouped out-of-fold MAE by 0.03 (linear) and 0.11 (random forest) kBtu/ft², and the bootstrap intervals in `occupancy_effect_bootstrap` include zero, so the gain is not distinguishable from noise. Random forest RMSE and R² were slightly worse with it. Occupancy is 95-100% for most buildings, so it carries little signal; the exception is the few buildings below 50% occupied, which have much lower EUI.

Per-property-type results (scripts 12, 13 and 17, stable single-building cohort). These use 3,684 annual test records from 1,398 unseen buildings and a separate training/validation/calibration/test design; their MAE values must not be compared directly with the legacy grouped OOF results above. The numbers are copied from `docs/final_results.md`, which `17_final_report.py` writes, so take updates from that file:

- Validation selects absolute-error gradient boosting as the general model. Test MAE is 17.329 for that model, 17.359 for the routed portfolio, and 20.477 for the property-type median baseline. R² and RMSE are in `outputs/property_type_results/test_metrics.csv`.
- General minus baseline MAE is −3.148, with a paired building-bootstrap 95% interval of [−4.063, −2.340]. The interval excludes zero, so the general model now clearly beats the type median (it did not before the feature work: −0.09, interval [−0.60, +0.49]).
- Portfolio minus general MAE is +0.030, with interval [−0.016, +0.089]. This test does not establish an overall gain from specialization.
- Feature sets, same general family and same test records: old features 19.859, new features without water 19.535, new features with water 17.329. New minus old is −2.530 (interval [−3.438, −1.764]); water accounts for −2.206 of that, so most of the gain comes from water (see the caveat below). Water drives the gain in the all-eligible and common-types cohorts too. Without water, the other new features change test MAE by only a few tenths of a kBtu/ft², and the direction differs by cohort (`feature_set_comparison_<cohort>.csv`).
- Distribution Center is routed to a validation-selected specialist (absolute-error gradient boosting). All other types fall back to the general model. Test results do not alter that route.
- The calibrated 90% prediction interval covers all recorded years for 90.1% of test buildings overall; group coverage is reported separately and is not guaranteed.
- The "equal-weight average of type errors" (macro MAE) in the filtering-experiment figure gives tiny property types the same weight as large ones, so it swings a lot from run to run. Use the row-weighted MAE for conclusions and the per-type table (types with at least 20 test buildings) for type-level claims.
- The canonical illustrated report is `outputs/final_report/final_results_report.html`; its manifest checks the provenance of the tables, nine figures, and example audit cards.

See `docs/final_results.md` and the regenerated files in `outputs/final_report/` for current results. Earlier 19.42 / 19.39 / 20.53 and 19.708 / 19.713 / 19.794 results describe older runs and are superseded.

### Feature blocks and the water caveat

`src/features.py` defines the model inputs as blocks, and `property_type_analysis.feature_blocks` in `config.yml` selects which are on. The default is `base` (log floor area, age, latitude and longitude, reporting year, occupancy, property type), `weather`, `water`, `type_group` and `filer`.

`scripts/14_feature_ablation.py` scores each block with five reshuffled repeats of 5-fold building-grouped CV on the training and validation buildings only (stable single-building cohort; values are CV MAE in kBtu/ft², and the standard errors are of paired differences):

| Change to the default | CV MAE | Verdict |
|---|---|---|
| Old features only (`base` + `weather`) | 21.50 | Property-type median is 21.92 |
| Default (all five blocks) | 19.24 | |
| Remove water | 21.02 (+1.78, se 0.05) | Water is the main gain |
| Remove property-type group | 19.59 (+0.35, se 0.07) | Real; thin types borrow strength from their group |
| Remove filer | 19.33 (+0.09, se 0.03) | Small |
| Remove weather | 19.23 (−0.01, se 0.03) | No measurable effect; kept because weather is the project's research question |
| Add composition, geography, vintage, city-owned, or ZIP/AIN codes | 19.23 to 19.31 | No gain, so not adopted |

Two further ideas were tried on development data and dropped because they raised error: building-level averages of water intensity across years, and out-of-fold property-type target encoding with type-relative water. Boosting hyperparameters were left unchanged because retuning them on the final features gained about 0.05.

**Water.** Total water use is a separate utility record from the same annual filing, available for about 98% of rows. It is not energy-derived, so it does not break the guardrail above, but it measures how intensively a building is operated, and a model that conditions on it expects more energy from high-water buildings. The audit residual then means "more energy than similar buildings with similar water use". That is a fairer peer comparison for some purposes, and it can hide waste that shows up in both utilities. If you prefer the stricter reading, remove `water` from `feature_blocks`: test MAE on the primary cohort is then 19.535 rather than 17.329, still slightly better than the old 19.859.

**How to describe this in the report.** The project question is about weather. The legacy OOF models show small changes, while the separate [held-out weather comparison](docs/weather_results.md) shows higher error after adding weather for the validation-selected boosting family. The headline improvement comes from water use, which is not weather; it works as a control for how intensively a building is operated. Report the with-water and without-water numbers together, state that the weather result does not depend on water (`scripts/18_weather_comparison.py` uses no water inputs), and avoid presenting the drop from about 19.9 to 17.3 as a weather finding. Script 12 always reports old, without-water, and default feature sets side by side.

The legacy ranking (`rf_weather`) is unchanged; moving it to the engineered features is a separate decision, and `model_ranking_stability.csv` shows the top-decile overlap between `hgb_full` and the existing models (about 0.62 with `rf_weather`).

### Building-type exclusion experiment

The previously saved exclusion results describe the earlier 21,178-row snapshot and are historical; they must not be pooled with the refreshed specialist evaluation. Path C above (`15_type_exclusion_experiment.py`, then `16_type_exclusion_figures.py`) runs after `07_model_and_rank.py` and tests whether each property type affects predictions for other buildings. It reproduces the existing fixed 20% building-held-out results, then removes each type in turn and retrains the weather linear model, weather random forest, and property-type median baseline. All years of any building ever reporting the omitted type are removed. The original split, model settings, and retained evaluation buildings stay fixed for each paired comparison.

Results are saved separately in `outputs/type_exclusion/`: `summary.csv`, `by_evaluated_type.csv`, `heldout_rows.csv`, `predictions.npz`, and `experiment.json`. The `COMPLETE` marker confirms that every type finished. Negative `delta_MAE` means retraining improved error on the same retained test rows. Comparing these errors directly with the full-population MAE would confound retraining with changes in the evaluation population. Building-bootstrap intervals describe evaluation uncertainty conditional on these fitted models; this is an exploratory single-split experiment with multiple comparisons, not an independent final test or an estimate of variability across training seeds.

## 6. Tests

```bash
pytest -q tests
```

This includes `tests/test_property_extras.py`, which checks the Wilson interval, the type-scaled conformal radius, and the audit-screen rule and ranking used in script 13.

## 7. Data sources

- LA EBEWE: https://data.lacity.org/d/9yda-i4ya
- NOAA GHCN-Daily: https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily
- Census Geocoder: https://geocoding.geo.census.gov/geocoder/

## 8. Year definition

The current portal export labels the year field `Program Year` (the portal description calls it the "Compliance Year"). The cleaning script reads it as `year` and also accepts the aliases `Compliance Year` and `Reporting Year`; the column actually used is recorded as `year_source_column` in `outputs/data_quality_report.json`.

**Decision:** `Program Year` N is treated as the calendar year N of energy consumption, not a later filing year, so each building-year is matched to NOAA weather from the same calendar year.

**Evidence:**
- LADBS compliance instructions say utility data must be entered "for the applicable calendar year" matching the program year (e.g., PY 2019, 2020, 2021), and that PY 2019 data cannot be reused for PY 2020 or 2021. The 2018 scope-and-instructions document likewise ties Benchmark Year 2019 to calendar year 2019.
- The data.lacity.org / data.gov dataset description says only that owners file a benchmark report "for the Compliance Year" and does not define it further.

**Caveats for the final report:**
- The evidence comes from LADBS instruction documents for earlier program years. We did not find a statement specific to PY 2023–2025, so confirm with LADBS (ladbs.ebewe@lacity.org) if the exact wording matters.
- Filing for the most recent program year lags the consumption year. PY 2025 (calendar-2025 data, filed in 2026) has fewer usable rows than earlier years (6,603 against 7,566 for 2023 in the October 26, 2026 download), so the three-year ranking eligibility rule may exclude more buildings than it otherwise would.
- The original year field is kept unchanged in `buildings_clean.csv`.

### Tracked report documents

[Final results](docs/final_results.md), [property-type results](docs/property_type_results.md), [weather results](docs/weather_results.md), and the [report outline](docs/report_outline.md) are available in the repository. The detailed HTML report is generated at `outputs/final_report/final_results_report.html`; `scripts/17_final_report.py` also refreshes all nine canonical figure snapshots under `docs/report_figures/`. The preliminary paper source and PDF are no longer included. Review the narrative and tables after rerunning the analysis.
