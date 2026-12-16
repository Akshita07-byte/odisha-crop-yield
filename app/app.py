"""Streamlit app: Odisha district crop yield explorer.
Run: streamlit run app.py
"""
import json, os
import altair as alt
import joblib, numpy as np, pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PANEL = os.path.join(ROOT, 'data/processed/panel.csv')
MODEL = os.path.join(ROOT, 'models/model.pkl')
META = os.path.join(ROOT, 'models/metrics.json')

RAIN_COLS = ['rain_season_mm', 'rain_monsoon_mm', 'rainy_days', 'rain_heavy_days',
             'rain_m6', 'rain_m7', 'rain_m8', 'rain_m9', 'rain_m10']

MONTH_COLS = [('rain_m6', 'Jun'), ('rain_m7', 'Jul'), ('rain_m8', 'Aug'),
              ('rain_m9', 'Sep'), ('rain_m10', 'Oct')]

GREEN = '#1d6b45'
GREEN_LIGHT = '#9bb8a6'
BLUE = '#4f8fa8'
INK_MUTED = '#5d6f63'
AVG_LABEL = 'Saare districts ka average'

# altair streamlit ke saath hi aata hai, isliye requirements me kuch naya nahi

# per-crop test numbers, straight from models/metrics.json
CROP_CAVEAT = {
    'Maize': 'Maize ke predictions sabse kam reliable hain: test R2 0.02, MAPE 36% (kam rows).',
    'Rice': 'Rice ke predictions theek chalte hain: test R2 0.42, MAPE 24%.',
    'Groundnut': 'Groundnut ke predictions theek chalte hain: test R2 0.22, MAPE 22%.',
}

CSS = """
<style>
  :root {
    --ink: #17241c;
    --muted: #5d6f63;
    --line: #e2ebe3;
    --green: #1d6b45;
    --green-soft: #eef5ef;
  }
  .block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1040px; }
  html, body, [class*="css"] { color: var(--ink); }

  .eyebrow {
    font-size: 0.74rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--green); font-weight: 600; margin-bottom: 0.35rem;
  }
  .app-title {
    font-size: clamp(1.7rem, 5vw, 2.4rem); font-weight: 700; line-height: 1.15;
    letter-spacing: -0.02em; margin: 0 0 0.4rem 0; color: var(--ink);
  }
  .app-sub { font-size: 1rem; color: var(--muted); margin: 0 0 0.9rem 0; max-width: 46rem; }
  .howto {
    font-size: 0.87rem; line-height: 1.5; color: #3c4d43;
    background: var(--green-soft); border-left: 3px solid var(--green);
    border-radius: 6px; padding: 0.6rem 0.85rem; margin: 0 0 1.4rem 0;
  }
  .howto b { color: var(--green); }

  .hero {
    background: linear-gradient(150deg, #16412c 0%, #1f6b47 60%, #2b7f57 100%);
    border-radius: 16px; padding: 1.35rem 1.5rem 1.4rem 1.5rem;
    color: #f2f8f3; margin-bottom: 1.2rem;
  }
  .hero-label {
    font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: #b9d8c6; margin-bottom: 0.3rem;
  }
  .hero-value {
    font-size: clamp(2.4rem, 9vw, 3.4rem); font-weight: 700; line-height: 1.02;
    letter-spacing: -0.03em; margin: 0;
  }
  .hero-unit { font-size: 0.36em; font-weight: 500; letter-spacing: 0; margin-left: 0.35rem; color: #d5e9dd; }
  .hero-band {
    display: inline-block; margin-top: 0.7rem; padding: 0.28rem 0.6rem;
    background: rgba(255,255,255,0.13); border-radius: 999px;
    font-size: 0.84rem; color: #eaf5ee;
  }
  .hero-foot {
    font-size: 0.79rem; color: #bcd7c7; margin-top: 0.75rem; line-height: 1.45;
  }
  .chips { margin-top: 0.9rem; }
  .chip {
    display: inline-block; font-size: 0.78rem; padding: 0.22rem 0.55rem;
    border: 1px solid rgba(255,255,255,0.28); border-radius: 999px;
    margin: 0 0.35rem 0.35rem 0; color: #eaf5ee;
  }

  .section-note { font-size: 0.82rem; color: var(--muted); margin-top: -0.35rem; }
  .footnote { font-size: 0.78rem; color: var(--muted); line-height: 1.5; }

  h3 { letter-spacing: -0.01em; }
  [data-testid="stMetric"] {
    background: #fbfdfb; border: 1px solid var(--line);
    border-radius: 12px; padding: 0.8rem 0.9rem;
  }
  [data-testid="stMetricValue"] { font-size: 1.45rem; }
  [data-testid="stMetricLabel"] { color: var(--muted); }
  .stTabs [data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--line); }
  .stTabs [data-baseweb="tab"] { font-size: 0.9rem; padding: 0.5rem 0.9rem; }
  .stTabs [aria-selected="true"] { color: var(--green); font-weight: 600; }
  section[data-testid="stSidebar"] { background: #fbfdfb; border-right: 1px solid var(--line); }
  section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
</style>
"""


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


def trend_chart(trend, district):
    """Do lines: chuna gaya district aur saare districts ka average."""
    long = (trend.rename_axis('Year').reset_index()
            .melt(id_vars='Year', var_name='series', value_name='yield'))
    long['yield'] = pd.to_numeric(long['yield'], errors='coerce')
    base = alt.Chart(long).encode(
        x=alt.X('Year:O', title=None, axis=alt.Axis(labelAngle=0, labelFontSize=11,
                                                    labelColor=INK_MUTED, tickColor='#d8e2da')),
        y=alt.Y('yield:Q', title='t/ha', scale=alt.Scale(zero=False),
                axis=alt.Axis(labelFontSize=11, labelColor=INK_MUTED, gridColor='#eef3ef')),
        color=alt.Color('series:N', title=None,
                        scale=alt.Scale(domain=[district, AVG_LABEL],
                                        range=[GREEN, GREEN_LIGHT]),
                        legend=alt.Legend(orient='bottom', labelFontSize=11)),
        tooltip=[alt.Tooltip('Year:O', title='Year'),
                 alt.Tooltip('series:N', title='Series'),
                 alt.Tooltip('yield:Q', title='t/ha', format='.2f')],
    )
    chart = (base.mark_line(strokeWidth=2.4)
             + base.mark_point(filled=True, size=26, opacity=1))
    return chart.properties(height=300).configure_view(strokeOpacity=0)


def district_chart(same):
    """Us saal ka actual yield, district ke hisaab se (horizontal bars)."""
    bars = same[['district', 'yield_t_ha']].sort_values('yield_t_ha')
    top = float(bars['yield_t_ha'].max()) if len(bars) else 1.0
    base = alt.Chart(bars).encode(
        y=alt.Y('district:N', title=None, sort=None,
                axis=alt.Axis(labelFontSize=11.5, labelColor='#2f3f35', tickColor='#d8e2da')),
        x=alt.X('yield_t_ha:Q', title='actual yield (t/ha)',
                scale=alt.Scale(domain=(0, top * 1.16)),
                axis=alt.Axis(labelFontSize=11, labelColor=INK_MUTED, gridColor='#eef3ef')),
        tooltip=[alt.Tooltip('district:N', title='District'),
                 alt.Tooltip('yield_t_ha:Q', title='t/ha', format='.2f')],
    )
    bar = base.mark_bar(color=GREEN, height=22, cornerRadiusTopRight=4,
                        cornerRadiusBottomRight=4)
    label = base.mark_text(align='left', dx=6, fontSize=11, color=INK_MUTED).encode(
        text=alt.Text('yield_t_ha:Q', format='.2f'))
    return (bar + label).properties(height=max(180, 46 * len(bars))).configure_view(strokeOpacity=0)


def monthly_chart(monthly):
    """Season ka mahina-wise rainfall (panel me sirf Jun-Oct hai)."""
    data = monthly.reset_index()
    peak = float(data['Rainfall (mm)'].max())
    base = alt.Chart(data).encode(
        x=alt.X('Month:N', title=None, sort=[label for _, label in MONTH_COLS],
                axis=alt.Axis(labelAngle=0, labelFontSize=11, labelColor=INK_MUTED,
                              tickColor='#d8e2da')),
        y=alt.Y('Rainfall (mm):Q', title='mm',
                scale=alt.Scale(domain=(0, max(peak * 1.2, 10))),
                axis=alt.Axis(labelFontSize=11, labelColor=INK_MUTED, gridColor='#eef3ef')),
        tooltip=[alt.Tooltip('Month:N', title='Month'),
                 alt.Tooltip('Rainfall (mm):Q', title='mm', format='.0f')],
    )
    bar = base.mark_bar(color=BLUE, size=44, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    wet = data[data['Rainfall (mm)'] > 0]
    label = base.mark_text(dy=-6, fontSize=10.5, color=INK_MUTED).encode(
        text=alt.Text('Rainfall (mm):Q', format='.0f'))
    label = alt.Chart(wet).encode(
        x=alt.X('Month:N', sort=[label for _, label in MONTH_COLS]),
        y=alt.Y('Rainfall (mm):Q', scale=alt.Scale(domain=(0, max(peak * 1.2, 10)))),
        text=alt.Text('Rainfall (mm):Q', format='.0f'),
    ).mark_text(dy=-6, fontSize=10.5, color=INK_MUTED)
    return (bar + label).properties(height=240).configure_view(strokeOpacity=0)


def header_html():
    return """
    <div class="eyebrow">Odisha &middot; district crop yield</div>
    <div class="app-title">Crop Yield Explorer</div>
    <p class="app-sub">Six districts, three crops, 1997-98 se 2022-23 tak. District, crop,
    season aur saal chuno - app us season ka estimated yield aur mausam dikhata hai.</p>
    <div class="howto"><b>Kaise padhein:</b> bada number ek statistical estimate hai, pichhle
    saalon ke yield aur us season ke mausam se nikala gaya. Uske neeche wala &plusmn; model ki
    typical galti hai (test saalon ke RMSE se), is ek number ka pakka range nahi. Ye kheti ki
    salah nahi hai.</div>
    """


def hero_html(district, crop, season, year, pred, rmse):
    return f"""
    <div class="hero">
      <div class="hero-label">Estimated yield</div>
      <div class="hero-value">{pred:.2f}<span class="hero-unit">t/ha</span></div>
      <div class="hero-band">&plusmn; {rmse:.2f} t/ha typical test error (RMSE, 2019-2022)</div>
      <div class="chips">
        <span class="chip">{district}</span>
        <span class="chip">{crop}</span>
        <span class="chip">{season}</span>
        <span class="chip">{int(year)}</span>
      </div>
      <div class="hero-foot">2019-2022 ke test saalon pe model ki average galti
      {rmse:.2f} t/ha rahi. Actual yield saal-dar-saal badalta hai, isliye ek number ko
      exact na samjhein.</div>
    </div>
    """


def main():
    st.set_page_config(page_title='Odisha Crop Yield Explorer', page_icon='🌾', layout='wide')
    st.markdown(CSS, unsafe_allow_html=True)

    df = load_data()
    model, meta = load_model()
    best = meta['best_model']
    bkey = f'weather_plus_history__{best}'
    rmse = meta['metrics'][bkey]['rmse']
    r2 = meta['metrics'][bkey]['r2']
    mape = meta['metrics'][bkey]['mape']
    base_rmse = meta['metrics']['weather_plus_history__baseline_mean']['rmse']

    # ek valid combination default me rakho, warna app khaali warning dikhata hai
    d = df.sort_values('start_year').iloc[-1]
    d_district, d_crop, d_season = d.district, d.crop, d.season

    districts = sorted(df.district.unique())
    crops = sorted(df.crop.unique())

    with st.sidebar:
        st.markdown('<div class="eyebrow">Filters</div>', unsafe_allow_html=True)
        district = st.selectbox('District', districts, index=districts.index(d_district))
        crop = st.selectbox('Crop', crops, index=crops.index(d_crop))
        seasons = sorted(df[df.district == district].season.unique())
        season = st.selectbox('Season', seasons,
                              index=seasons.index(d_season) if d_season in seasons else 0)
        years = sorted(df[(df.district == district) & (df.season == season)].start_year.unique())
        year = st.selectbox('Year', years, index=len(years) - 1)
        st.divider()
        st.markdown(
            '<div class="footnote">Data: DES crop statistics (data.gov.in, ODC-By) + '
            'Open-Meteo weather. Model: linear regression, train 1997-2018, test 2019-2022.</div>',
            unsafe_allow_html=True)

    st.markdown(header_html(), unsafe_allow_html=True)

    row = prepare_row(df, district, crop, season, year)
    if row is None:
        st.warning('Is combination ka data nahi hai. Sidebar se doosra crop ya season chuno.')
        return

    pred = predict(model, meta, row)
    st.markdown(hero_html(district, crop, season, year, pred, rmse), unsafe_allow_html=True)
    if crop in CROP_CAVEAT:
        st.markdown(f'<div class="section-note">{CROP_CAVEAT[crop]}</div>', unsafe_allow_html=True)

    tab_trend, tab_districts, tab_weather, tab_check = st.tabs(
        ['Trend', 'Districts', 'Weather', 'Model check'])

    # ---------------- Trend ----------------
    with tab_trend:
        hist = df[(df.district == district) & (df.crop == crop) & (df.season == season)] \
            .sort_values('start_year').tail(12)
        st.subheader('Pichhle saalon ka actual yield')
        if len(hist) < 2:
            st.info('Is district-crop-season ke liye bahut kam saal ka data hai, isliye trend '
                    'line nahi banti. Doosra season ya district chuno.')
        else:
            avg = df[(df.crop == crop) & (df.season == season)] \
                .groupby('start_year')['yield_t_ha'].mean().round(2)
            trend = pd.DataFrame({
                district: hist.set_index('start_year')['yield_t_ha'],
                'Saare districts ka average': avg.reindex(hist.start_year),
            })
            # years ko text rakha hai taaki axis pe "2,011" na aaye
            trend.index = [str(int(y)) for y in trend.index]
            trend.index.name = 'Year'
            st.altair_chart(trend_chart(trend, district), width='stretch')
            st.markdown(
                '<div class="section-note">Ye actual yield hai (model ka output nahi), '
                f'{len(hist)} saal ka. Hareen line {district}, halki line saare districts ka '
                'average - dono usi crop aur season ke.</div>',
                unsafe_allow_html=True)

    # ---------------- Districts ----------------
    with tab_districts:
        st.subheader(f'Us saal ka actual yield, saare districts')
        same = df[(df.crop == crop) & (df.season == season) & (df.start_year == year)] \
            .sort_values('yield_t_ha', ascending=False)
        if len(same) == 0:
            st.info('Is saal is crop-season ka district data nahi hai.')
        else:
            same = same.copy()
            same['yield_t_ha'] = same['yield_t_ha'].round(2)
            st.altair_chart(district_chart(same), width='stretch')
            missing = [x for x in districts if x not in set(same.district)]
            note = (f'{int(year)} me is crop-season ka data {len(same)} districts ke liye hai. '
                    'Har district har saal report nahi karta, isliye bars ki sankhya badalti hai.')
            if missing:
                note += ' Is saal data nahi: ' + ', '.join(missing) + '.'
            st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)

    # ---------------- Weather ----------------
    with tab_weather:
        st.subheader('Us season ka mausam')
        w1, w2, w3 = st.columns(3)
        w1.metric('Season rainfall', f"{row['rain_season_mm'].iloc[0]:.0f} mm", border=True)
        w2.metric('Rainy days', f"{int(row['rainy_days'].iloc[0])}", border=True)
        w3.metric('Max temp', f"{row['tmax_max'].iloc[0]:.1f} °C", border=True)

        monthly = pd.DataFrame(
            {'Month': [label for _, label in MONTH_COLS],
             'Rainfall (mm)': [float(row[c].iloc[0]) for c, _ in MONTH_COLS]}
        ).set_index('Month')
        if monthly['Rainfall (mm)'].sum() > 0:
            st.altair_chart(monthly_chart(monthly), width='stretch')
            st.markdown(
                '<div class="section-note">Mahine ka rainfall sirf Jun-Oct ke liye record hai. '
                'Kharif me paanch mahine bhare hote hain, Autumn me Sep-Oct, Summer me sirf Jun; '
                'Rabi aur Winter me ye bars khaali rehte hain (us season ka mahina-wise rainfall '
                'data me nahi hai).</div>',
                unsafe_allow_html=True)
        else:
            st.info('Is season ke liye mahina-wise rainfall data me nahi hai (sirf season total).')

    # ---------------- Model check ----------------
    with tab_check:
        st.subheader('Model kitna sahi hai? (2019-2022 ke test saal)')
        test = df[(df.start_year >= 2019) & (df.district == district) & (df.crop == crop)]
        if len(test):
            test = test.copy()
            test['predicted'] = model.predict(test[meta['features']])
            table = test[['start_year', 'season', 'yield_t_ha', 'predicted']] \
                .rename(columns={'start_year': 'Year', 'season': 'Season',
                                 'yield_t_ha': 'Actual t/ha', 'predicted': 'Predicted t/ha'}) \
                .round(2).sort_values(['Year', 'Season'])
            m1, m2, m3 = st.columns(3)
            m1.metric('Test RMSE', f'{rmse} t/ha', border=True,
                      help='Test saalon me prediction aur actual ka average gap.')
            m2.metric('Test MAPE', f'{mape}%', border=True,
                      help='Average percentage error test saalon me.')
            m3.metric('Test R2', f'{r2}', border=True,
                      help='1.0 matlab perfect, 0 matlab sirf average jitna.')
            st.dataframe(table, hide_index=True, width='stretch',
                         height=min(420, 36 * (len(table) + 1) + 4))
            st.markdown(
                f'<div class="section-note">Poore test set pe: RMSE {rmse} t/ha, MAPE {mape}%, '
                f'R2 {r2}. Naive mean baseline ka RMSE {base_rmse} tha - model usse behtar hai, '
                'par galti abhi bhi asli yield ke barabar scale ki hai.</div>',
                unsafe_allow_html=True)
        else:
            st.info('Is district-crop ke liye test saalon (2019-2022) ka data nahi hai.')

    st.markdown('---', unsafe_allow_html=False)
    st.markdown(
        '<div class="footnote">Rainfall ka "what if" slider jaan bujh ke nahi rakha: is model me '
        'rainfall ka asar chhota aur confounded hai (barish wale saal me doosri cheezein bhi '
        'badalti hain), to slider galat message dega. Notebook me partial dependence plot se asar '
        'dikhaya gaya hai.</div>', unsafe_allow_html=True)

    with st.expander('Model kaise kaam karta hai (viva ke liye)'):
        st.write(f"Model: {meta.get('best_model_label', best)} - chuna gaya kyunki test RMSE sabse kam tha. "
                 'Features: pichhle 3 saal ka yield, 3-saal ka rolling mean, district-crop ka historical mean, area, '
                 'season rainfall (total, monsoon, monthly), rainy days, dry spell, max/min temperature, heat days, '
                 'year trend, district/crop/season category.')
        st.write(f"Time split: train 1997-2018, test 2019-2022. Test R2 {r2}, "
                 f"MAPE {mape}%. Naive baseline RMSE {base_rmse} tha.")
        st.write('Random Forest aur gradient boosting bhi try kiye, par is data pe linear se behtar nahi nikle '
                 '(data chhota hai, aur lag-yield features almost linear hain).')
        st.write('Maize ke predictions kam reliable hain (kam rows). Rice aur Groundnut theek chalte hain.')


if __name__ == '__main__':
    main()
