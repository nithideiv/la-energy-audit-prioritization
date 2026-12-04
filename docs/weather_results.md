# Weather-focused comparison

Cohort: stable_single_building. Test sample: 3,684 records from 1,398 buildings.

Primary family: **absolute_boosting**, selected by building-only validation MAE before inspecting test scores.

| Model family | Building-only MAE | Building + weather MAE | Weather minus building MAE | 95% paired interval |
|---|---:|---:|---:|---|
| ridge | 22.0815 | 22.0834 | +0.0020 | [-0.0600, +0.0599] |
| random_forest | 24.2010 | 24.1480 | -0.0530 | [-0.1416, +0.0348] |
| absolute_boosting | 19.6041 | 19.8589 | +0.2548 | [+0.0413, +0.4727] |

The paired interval lies above zero: adding weather raised MAE in this evaluation.

Negative weather-minus-building MAE favors weather. MAE is in kBtu/ft²/year.

Both arms use log floor area, building age, latitude, longitude, reporting year, occupancy, and property type. The weather arm additionally uses mean temperature, precipitation, heating degree days, cooling degree days, and hot-day count. Neither arm uses water, benchmark filer, or the broad property-type group.

All preprocessing is fitted on training buildings. Calibration buildings remain reserved and unused. The same test buildings and rows are used for each pair. Intervals resample entire test buildings 500 times; they are conditional on this split and the fitted models. Other model families and property-type rows are sensitivity diagnostics.

This is a follow-up analysis using an already examined test sample; it is not a new independent confirmation. It measures prediction for unseen buildings in the recorded period, not future-year forecasting or the causal effect of weather. Annual weather from three stations over three years has limited variation; a small gain does not show that weather has no physical effect.

Existing water-inclusive results remain in their original folders. The paper and original final HTML report are not rewritten by this script.
