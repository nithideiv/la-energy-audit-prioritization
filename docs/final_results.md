# Final results

Primary evaluation: 3,684 annual records from 1,398 unseen buildings; stable single-building cohort.

General model selected on validation MAE: MAE gradient boosting.

Test MAE: median baseline 20.477; general 17.329; portfolio 17.359 kBtu/ft²/year.

Portfolio minus general MAE: +0.0303; 95% paired building-bootstrap interval [-0.0158, +0.0892]. The interval includes zero, so the test does not establish an overall improvement from specialization.

General minus median-baseline MAE: -3.1480; interval [-4.0634, -2.3398]. The paired general-minus-baseline interval excludes zero.

Feature sets (same general family, same test records): old 19.859; new without water 19.535; new with water 17.329. New minus old -2.530, interval [-3.438, -1.764]; water accounts for -2.206 of that.

Validation-selected specialist routes: Distribution Center: MAE gradient boosting. All other routes fall back to the selected general model.

Open `outputs/final_report/final_results_report.html` for the coherent illustrated report. The tables, figures, card metadata, and checksums are in that directory.
