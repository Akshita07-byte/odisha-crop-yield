"""Build the Odisha crop-yield panel: crop data + Open-Meteo weather.
Run: python build_dataset.py
Inputs : data/raw/crop-seasons.csv, data/raw/wx_<District>.json
Outputs: data/processed/panel.csv, data/processed/weather_daily.csv, data/processed/build_report.txt
"""
import json, glob, os
import pandas as pd, numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RAW, PROC = os.path.join(BASE, 'data/raw'), os.path.join(BASE, 'data/processed')
os.makedirs(PROC, exist_ok=True)

DISTRICTS = {'Khordha': 362, 'Cuttack': 350, 'Ganjam': 354,
             'Bargarh': 347, 'Balasore': 346, 'Sambalpur': 371}
CROPS = ['Rice', 'Maize', 'Groundnut']

# season label -> (start month-day in start_year, end month-day, end year offset)
SEASON_WINDOW = {
    'Kharif':    ((6, 1), (10, 31), 0),
    'Rabi':      ((11, 1), (3, 31), 1),
    'Summer':    ((3, 1), (6, 30), 0),
    'Autumn':    ((9, 1), (11, 30), 0),
    'Winter':    ((11, 1), (2, 28), 1),
    'Whole Year':((1, 1), (12, 31), 0),
}

report = []
def log(*a):
    line = ' '.join(str(x) for x in a)
    print(line); report.append(line)

# ---------- 1. crop data ----------
crop = pd.read_csv(os.path.join(RAW, 'crop-seasons.csv'))
log('crop file rows:', len(crop))
od = crop[crop.state_name == 'Odisha'].copy()
log('Odisha rows:', len(od), '| districts:', od.district_name.nunique(),
    '| crops:', od.crop_name.nunique(), '| years:', od.year.min(), '-', od.year.max())

sub = od[od.district_name.isin(DISTRICTS) & od.crop_name.isin(CROPS)].copy()
log('scope rows (6 districts x 3 crops):', len(sub))
sub['start_year'] = sub.year.str[:4].astype(int)
sub['yield_t_ha'] = sub['yield']

before = len(sub)
sub = sub[(sub.area > 0) & (sub.production.notna()) & (sub.production > 0)]
log('dropped rows with bad area/production:', before - len(sub))
before = len(sub)
sub = sub[(sub.yield_t_ha > 0.05) & (sub.yield_t_ha < 10)]
log('dropped rows with implausible yield (<0.05 or >10 t/ha):', before - len(sub))
sub = sub.drop_duplicates(['district_name', 'crop_name', 'season', 'year'])
log('panel rows after cleaning:', len(sub))
sub['district_code'] = sub.district_name.map(DISTRICTS)

# ---------- 2. weather daily ----------
rows = []
for f in sorted(glob.glob(os.path.join(RAW, 'wx_*.json'))):
    name = os.path.basename(f)[3:-5]
    d = json.load(open(f))['daily']
    df = pd.DataFrame({'date': pd.to_datetime(d['time']),
                       'precip': d['precipitation_sum'],
                       'tmax': d['temperature_2m_max'],
                       'tmin': d['temperature_2m_min']})
    df['district_name'] = name
    rows.append(df)
wx = pd.concat(rows, ignore_index=True)
wx['precip'] = wx['precip'].fillna(0.0)
wx.to_csv(os.path.join(PROC, 'weather_daily.csv'), index=False)
log('weather daily rows:', len(wx), '| districts:', wx.district_name.nunique(),
    '|', wx.date.min().date(), 'to', wx.date.max().date(),
    '| missing tmax:', int(wx.tmax.isna().sum()))

# ---------- 3. seasonal weather features ----------
def season_features(d, label, sy):
    (sm, sd), (em, ed), off = SEASON_WINDOW[label]
    start = pd.Timestamp(year=sy, month=sm, day=sd)
    end = pd.Timestamp(year=sy + off, month=em, day=ed)
    if label == 'Winter' and off == 1:  # 29 Feb
        end = pd.Timestamp(year=sy + 1, month=3, day=1) - pd.Timedelta(days=1)
    w = d[(d.date >= start) & (d.date <= end)]
    if len(w) == 0:
        return None
    p = w.precip.values
    wet = p >= 2.5
    # longest dry spell
    best = cur = 0
    for x in wet:
        cur = 0 if x else cur + 1
        best = max(best, cur)
    out = {
        'rain_season_mm': round(float(p.sum()), 1),
        'rainy_days': int(wet.sum()),
        'dry_spell_days': int(best),
        'rain_heavy_days': int((p >= 50).sum()),
        'tmax_max': float(w.tmax.max()),
        'tmin_min': float(w.tmin.min()),
        'heat_days_35': int((w.tmax >= 35).sum()),
        'tmean': round(float(((w.tmax + w.tmin) / 2).mean()), 2),
        'season_days': len(w),
    }
    # month buckets inside the window, keyed by calendar month
    for m in [6, 7, 8, 9, 10]:
        mm = w[w.date.dt.month == m]
        out[f'rain_m{m}'] = round(float(mm.precip.sum()), 1) if len(mm) else 0.0
    out['rain_monsoon_mm'] = round(sum(out[f'rain_m{m}'] for m in [6, 7, 8, 9]), 1)
    return out

feat_rows = []
for name, d in wx.groupby('district_name'):
    d = d.sort_values('date')
    for label, sy in sub[['season', 'start_year']].drop_duplicates().itertuples(index=False):
        f = season_features(d, label, sy)
        if f:
            f.update({'district_name': name, 'season': label, 'start_year': sy})
            feat_rows.append(f)
feat = pd.DataFrame(feat_rows)
log('weather feature rows:', len(feat))

# ---------- 4. merge ----------
panel = sub.merge(feat, on=['district_name', 'season', 'start_year'], how='left')
log('merged rows:', len(panel), '| rows missing weather:', int(panel.rain_season_mm.isna().sum()))

# ---------- 5. engineered features ----------
panel = panel.sort_values(['district_name', 'crop_name', 'season', 'start_year'])
g = panel.groupby(['district_name', 'crop_name', 'season'])
panel['area_ha'] = panel.area
panel['log_area'] = np.log1p(panel.area)
panel['area_change_pct'] = g['area'].pct_change().replace([np.inf, -np.inf], np.nan) * 100
panel['yield_lag1'] = g['yield_t_ha'].shift(1)
panel['yield_lag2'] = g['yield_t_ha'].shift(2)
panel['yield_lag3'] = g['yield_t_ha'].shift(3)
panel['yield_roll3'] = g['yield_t_ha'].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
# expanding mean of the same district-crop-season, only past years (no leakage)
panel['yield_hist_mean'] = g['yield_t_ha'].transform(lambda s: s.shift(1).expanding().mean())
panel['district_crop_mean'] = panel.groupby(['district_name', 'crop_name'])['yield_t_ha'] \
    .transform(lambda s: s.shift(1).expanding().mean())
panel['year_index'] = panel.start_year - panel.start_year.min()

panel = panel.rename(columns={'district_name': 'district', 'crop_name': 'crop'})
keep = ['district', 'district_code', 'crop', 'crop_type', 'season', 'year', 'start_year',
        'area_ha', 'log_area', 'production', 'yield_t_ha', 'area_change_pct',
        'yield_lag1', 'yield_lag2', 'yield_lag3', 'yield_roll3', 'yield_hist_mean',
        'district_crop_mean', 'year_index',
        'rain_season_mm', 'rain_monsoon_mm', 'rainy_days', 'dry_spell_days',
        'rain_heavy_days', 'rain_m6', 'rain_m7', 'rain_m8', 'rain_m9', 'rain_m10',
        'tmax_max', 'tmin_min', 'tmean', 'heat_days_35', 'season_days']
panel = panel[keep].sort_values(['district', 'crop', 'season', 'start_year'])
panel.to_csv(os.path.join(PROC, 'panel.csv'), index=False)

log('')
log('=== final panel ===')
log('rows:', len(panel), '| columns:', len(panel.columns))
log('years:', int(panel.start_year.min()), '-', int(panel.start_year.max()))
log('rows per crop:', panel.crop.value_counts().to_dict())
log('rows per season:', panel.season.value_counts().to_dict())
log('rows per district:', panel.district.value_counts().to_dict())
log('null yield_lag1:', int(panel.yield_lag1.isna().sum()))
log('yield stats by crop:')
log(panel.groupby('crop')['yield_t_ha'].describe()[['count', 'mean', 'min', '50%', 'max']].round(2).to_string())
log('rain_season_mm range:', round(panel.rain_season_mm.min(), 1), '-', round(panel.rain_season_mm.max(), 1))

open(os.path.join(PROC, 'build_report.txt'), 'w').write('\n'.join(report))
