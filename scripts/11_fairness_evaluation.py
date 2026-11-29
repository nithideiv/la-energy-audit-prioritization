"""Descriptive peer-shortlist representation; no demographic fairness claims."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'outputs'
p = pd.read_csv(out / 'peer_comparisons_annual.csv')
r = pd.read_csv(out / 'audit_peer_ranking.csv')
o = pd.read_csv(out / 'oof_predictions.csv')
b = p.groupby('building_id').agg(property_type=('property_type', 'last'), floor_area=('floor_area', 'mean'), years=('year', 'nunique'))
b = b[b.years == 3].copy()
k = (len(r) + 9) // 10
b['selected'] = b.index.isin(r.nsmallest(k, 'peer_priority_rank').building_id)
assert b.selected.sum() == k
b['size_quartile'] = pd.qcut(b.floor_area, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
b.to_csv(out / 'fairness_building_evaluation.csv')
for key in ['property_type', 'size_quartile']:
    s = b.groupby(key, observed=True).selected.agg(eligible='count', selected='sum', selection_rate='mean')
    s.to_csv(out / ('fairness_' + key + '.csv'))
o['absolute_error'] = (o.site_eui - o.pred_rf_weather).abs()
o['signed_residual'] = o.site_eui - o.pred_rf_weather
o.groupby('property_type').agg(rows=('year', 'size'), mae=('absolute_error', 'mean'), mean_residual=('signed_residual', 'mean')).to_csv(out / 'fairness_prediction_errors.csv')
print(f'{len(b)} eligible buildings; {k} shortlisted')
