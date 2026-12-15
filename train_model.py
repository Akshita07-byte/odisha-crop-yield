"""Train and evaluate crop-yield models with a time-based split.
Run: python train_model.py
Input : data/processed/panel.csv
Output: models/model.pkl, models/metrics.json, models/feature_importance.csv, models/results_by_crop.csv
"""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'models'); os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(os.path.join(BASE, 'data/processed/panel.csv'))

CAT = ['district', 'crop', 'season']
LAG = ['yield_lag1', 'yield_lag2', 'yield_lag3', 'yield_roll3', 'yield_hist_mean',
       'district_crop_mean', 'area_change_pct']
WX = ['log_area', 'rain_season_mm', 'rain_monsoon_mm', 'rainy_days', 'dry_spell_days',
      'rain_heavy_days', 'rain_m6', 'rain_m7', 'rain_m8', 'rain_m9', 'rain_m10',
      'tmax_max', 'tmin_min', 'tmean', 'heat_days_35', 'year_index']
TARGET = 'yield_t_ha'
SPLIT_YEAR = 2019          # pehla test saal: train < 2019, test >= 2019

def metrics(y, p):
    return {'rmse': round(float(np.sqrt(mean_squared_error(y, p))), 3),
            'mape': round(float(mean_absolute_percentage_error(y, p) * 100), 1),
            'r2': round(float(r2_score(y, p)), 3),
            'n': int(len(y))}

def make_model(kind, feats):
    num = [f for f in feats if f not in CAT]
    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
        ('num', SimpleImputer(strategy='median'), num)])
    if kind == 'linear':
        est = LinearRegression()
    elif kind == 'rf':
        est = RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                    max_features=0.5, random_state=42, n_jobs=-1)
    else:
        est = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                            max_leaf_nodes=15, l2_regularization=1.0,
                                            random_state=42)
    return Pipeline([('pre', pre), ('est', est)])

results = {}
# ---------- feature sets ----------
sets = {'weather_only': WX, 'weather_plus_history': WX + LAG}
rows = []
cands = []
for name, feats in sets.items():
    d = df.dropna(subset=['rain_season_mm']).copy()
    if name == 'weather_plus_history':
        d = d.dropna(subset=['yield_lag1', 'yield_roll3', 'yield_hist_mean'])
    tr, te = d[d.start_year < SPLIT_YEAR], d[d.start_year >= SPLIT_YEAR]
    # baseline: train mean by district+crop+season (fallback district+crop)
    key1 = tr.groupby(['district', 'crop', 'season'])[TARGET].mean()
    key2 = tr.groupby(['district', 'crop'])[TARGET].mean()
    base = te.set_index(['district', 'crop', 'season']).index.map(key1)
    base = pd.Series(base, index=te.index).fillna(
        pd.Series(te.set_index(['district', 'crop']).index.map(key2), index=te.index))
    results[f'{name}__baseline_mean'] = metrics(te[TARGET], base.values)
    rows.append({'feature_set': name, 'model': 'baseline_mean', **results[f'{name}__baseline_mean']})
    for kind in ['linear', 'rf', 'gbm']:
        m = make_model(kind, feats)
        m.fit(tr[feats + CAT], tr[TARGET])
        p = m.predict(te[feats + CAT])
        r = metrics(te[TARGET], p)
        results[f'{name}__{kind}'] = r
        rows.append({'feature_set': name, 'model': kind, **r})
        if name == 'weather_plus_history':
            cands.append((r['rmse'], kind, m, te.assign(pred=p)))
        joblib.dump(m, os.path.join(OUT, f'model_{name}_{kind}.pkl'))

cands.sort(key=lambda t: t[0])
best_rmse, best_kind, best, best_pred = cands[0]
print('\nbest model on test:', best_kind, best_rmse)

res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT, 'results.csv'), index=False)

# ---------- per-crop table for the best model ----------
per = []
for crop, g in best_pred.groupby('crop'):
    per.append({'crop': crop, **metrics(g[TARGET], g['pred'])})
per = pd.DataFrame(per); print('\nper crop (best model):'); print(per.to_string(index=False))
per.to_csv(os.path.join(OUT, 'results_by_crop.csv'), index=False)

# ---------- feature importance ----------
pre = best.named_steps['pre']; est = best.named_steps['est']
names = list(pre.get_feature_names_out())
if hasattr(est, 'feature_importances_'):
    imp = pd.DataFrame({'feature': names, 'importance': est.feature_importances_}) \
        .sort_values('importance', ascending=False)
    imp.head(20).to_csv(os.path.join(OUT, 'feature_importance.csv'), index=False)
    print('\ntop features:'); print(imp.head(12).to_string(index=False))
else:
    cf = pd.DataFrame({'feature': names, 'coef': est.coef_})
    cf = cf.reindex(cf['coef'].abs().sort_values(ascending=False).index)
    cf.head(20).to_csv(os.path.join(OUT, 'feature_importance.csv'), index=False)
    print('\ntop coefficients:'); print(cf.head(12).to_string(index=False))

# ---------- district group split (unseen district) ----------
gs = []
for held in df.district.unique():
    tr, te = df[df.district != held].dropna(subset=LAG), df[df.district == held].dropna(subset=LAG)
    m = make_model('gbm', WX + LAG); m.fit(tr[WX + LAG + CAT], tr[TARGET])
    gs.append({'held_out_district': held, **metrics(te[TARGET], m.predict(te[WX + LAG + CAT]))})
gs = pd.DataFrame(gs); print('\nunseen-district check:'); print(gs.to_string(index=False))

meta = {
    'target': TARGET, 'split': {'train': '1997-2018', 'test': '2019-2022', 'split_year': SPLIT_YEAR},
    'features': WX + LAG + CAT, 'metrics': results,
    'per_crop': per.to_dict('records'),
    'unseen_district': gs.to_dict('records'),
    'best_model': best_kind,
    'best_model_label': best_kind + ' (weather + yield history features)',
    'train_rows': int((df.start_year < SPLIT_YEAR).sum()),
    'test_rows': int((df.start_year >= SPLIT_YEAR).sum()),
    'data_years': [int(df.start_year.min()), int(df.start_year.max())],
    'districts': sorted(df.district.unique()), 'crops': sorted(df.crop.unique()),
    'seasons': sorted(df.season.unique()),
}
json.dump(meta, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=2)
joblib.dump(best, os.path.join(OUT, 'model.pkl'))
print('\nsaved models/model.pkl + metrics.json')
