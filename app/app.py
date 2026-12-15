"""Streamlit app: Odisha district crop yield explorer.
Run: streamlit run app.py
"""
import json, os
import joblib, numpy as np, pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PANEL = os.path.join(ROOT, 'data/processed/panel.csv')
MODEL = os.path.join(ROOT, 'models/model.pkl')
META = os.path.join(ROOT, 'models/metrics.json')

RAIN_COLS = ['rain_season_mm', 'rain_monsoon_mm', 'rainy_days', 'rain_heavy_days',
             'rain_m6', 'rain_m7', 'rain_m8', 'rain_m9', 'rain_m10']

@st.cache_data
def load_data():
    return pd.read_csv(PANEL)

@st.cache_resource
def load_model():
    return joblib.load(MODEL), json.load(open(META))

def prepare_row(df, district, crop, season, year, rain_factor=1.0):
    """Ek row nikaalo aur rainfall ko rain_factor se scale karo."""
    row = df[(df.district == district) & (df.crop == crop) &
             (df.season == season) & (df.start_year == year)]
    if len(row) == 0:
        return None
    row = row.iloc[[0]].copy()
    for c in RAIN_COLS:
        row[c] = row[c] * rain_factor
    return row

def predict(model, meta, row):
    # linear model kabhi kabhi negative de deta hai, use 0.05 t/ha pe clip karte hain
    return max(0.05, float(model.predict(row[meta['features']])[0]))

def main():
    st.set_page_config(page_title='Odisha Crop Yield Explorer', page_icon='🌾', layout='centered')
    df = load_data(); model, meta = load_model()
    best = meta['best_model']
    bkey = f'weather_plus_history__{best}'
    rmse = meta['metrics'][bkey]['rmse']
    # ek valid combination default me rakho, warna app khaali warning dikhata hai
    d = df.sort_values('start_year').iloc[-1]
    d_district, d_crop, d_season = d.district, d.crop, d.season

    st.title('🌾 Odisha Crop Yield Explorer')
    st.caption('DES crop statistics + Open-Meteo weather se banaya gaya final-year project. '
               'Ye statistical estimate hai, farming advice nahi.')

    c1, c2, c3, c4 = st.columns(4)
    districts = sorted(df.district.unique())
    district = c1.selectbox('District', districts, index=districts.index(d_district))
    crops = sorted(df.crop.unique())
    crop = c2.selectbox('Crop', crops, index=crops.index(d_crop))
    seasons = sorted(df[df.district == district].season.unique())
    season = c3.selectbox('Season', seasons, index=seasons.index(d_season) if d_season in seasons else 0)
    years = sorted(df[(df.district == district) & (df.season == season)].start_year.unique())
    year = c4.selectbox('Year', years, index=len(years) - 1)

    row = prepare_row(df, district, crop, season, year)
    if row is None:
        st.warning('Is combination ka data nahi hai. Doosra crop ya season chuno.')
        return

    pred = predict(model, meta, row)
    st.metric('Predicted yield', f'{pred:.2f} t/ha', f'± {rmse:.2f} t/ha (test RMSE)')

    hist = df[(df.district == district) & (df.crop == crop) & (df.season == season)] \
        .sort_values('start_year').tail(12)
    st.subheader('Pichhle saalon ka actual yield')
    st.line_chart(hist.set_index('start_year')['yield_t_ha'], height=240)

    st.subheader('Us season ka mausam')
    w1, w2, w3 = st.columns(3)
    w1.metric('Season rainfall', f"{row['rain_season_mm'].iloc[0]:.0f} mm")
    w2.metric('Rainy days', f"{int(row['rainy_days'].iloc[0])}")
    w3.metric('Max temp', f"{row['tmax_max'].iloc[0]:.1f} C")

    st.subheader('Model kitna sahi hai? (2019-2022 ke test saal)')
    test = df[(df.start_year >= 2019) & (df.district == district) & (df.crop == crop)]
    if len(test):
        test = test.copy()
        test['predicted'] = model.predict(test[meta['features']])
        st.dataframe(test[['start_year', 'season', 'yield_t_ha', 'predicted']]
                     .rename(columns={'yield_t_ha': 'actual', 'start_year': 'year'})
                     .round(2).sort_values('year'), use_container_width=True, height=220)

    st.caption('Rainfall ka "what if" slider jaan bujh ke nahi rakha: is model me rainfall ka asar '
               'chhota aur confounded hai (barish wale saal me doosri cheezein bhi badalti hain), to slider '
               'galat message dega. Notebook me partial dependence plot se asar dikhaya gaya hai.')

    with st.expander('Model kaise kaam karta hai (viva ke liye)'):
        st.write(f"Model: {meta.get('best_model_label', best)} - chuna gaya kyunki test RMSE sabse kam tha. "
                 'Features: pichhle 3 saal ka yield, 3-saal ka rolling mean, district-crop ka historical mean, area, '
                 'season rainfall (total, monsoon, monthly), rainy days, dry spell, max/min temperature, heat days, '
                 'year trend, district/crop/season category.')
        st.write(f"Time split: train 1997-2018, test 2019-2022. Test R2 {meta['metrics'][bkey]['r2']}, "
                 f"MAPE {meta['metrics'][bkey]['mape']}%. Naive baseline RMSE "
                 f"{meta['metrics']['weather_plus_history__baseline_mean']['rmse']} tha.")
        st.write('Random Forest aur gradient boosting bhi try kiye, par is data pe linear se behtar nahi nikle '
                 '(data chhota hai, aur lag-yield features almost linear hain).')
        st.write('Maize ke predictions kam reliable hain (kam rows). Rice aur Groundnut theek chalte hain.')

if __name__ == '__main__':
    main()
