# Odisha Crop Yield Explorer

A Streamlit app that estimates district-level crop yield (tonnes per hectare) for six districts of Odisha, for Rice, Maize and Groundnut, from 1997-98 to 2022-23.

Pick a district, crop, season and year, and the app shows the predicted yield with the model's typical error, the last twelve years of actual yield for that district-crop-season, the weather that season, and a predicted-vs-actual table for the test years.

**Live app:** _link goes here once deployed on Streamlit Community Cloud_

## What it does

- 4 dropdowns: District, Crop, Season, Year.
- Predicted yield in t/ha, shown with the test RMSE as a ± range.
- Line chart of the previous years' actual yield for that selection.
- Season weather: total rainfall (mm), rainy days, max temperature.
- "How good is the model" table: predicted vs actual for the 2019-2022 test years.
- An expander that explains the features, the train/test split and the baselines, for a viva or an interview.

The app is a statistical estimate, not farming advice. That line is on the page.

## Results (honest version)

The model is a `LinearRegression` on two feature groups: weather (season rainfall, monsoon rainfall, monthly rainfall, rainy days, dry spell, heavy-rain days, temperatures, heat days, log area, year index) and yield history (lagged yields, 3-year rolling mean, historical mean, district-crop mean, area change). Categorical district, crop and season are one-hot encoded. The split is by time, not random: train 1997-2018, test 2019-2022 (148 test rows).

| Feature set | Model | Test RMSE (t/ha) | MAPE | R² |
|---|---|---|---|---|
| Weather only | mean baseline | 0.904 | 33.0% | 0.123 |
| Weather only | linear | 0.760 | 29.0% | 0.381 |
| Weather only | Random Forest | 0.814 | 30.2% | 0.290 |
| Weather only | Gradient boosting | 0.843 | 30.6% | 0.237 |
| Weather + yield history | mean baseline | 0.884 | 32.6% | 0.162 |
| **Weather + yield history** | **linear (shipped)** | **0.680** | **26.7%** | **0.504** |
| Weather + yield history | Random Forest | 0.712 | 26.2% | 0.456 |
| Weather + yield history | Gradient boosting | 0.776 | 27.8% | 0.355 |

The shipped model is the linear one: lowest test RMSE, about 23% below the naive mean baseline (0.884 → 0.680). Random Forest and gradient boosting were tried and did not beat it on this data, which is small and whose lag-yield features are close to linear.

Per crop, on the same test years:

| Crop | RMSE (t/ha) | MAPE | R² | Test rows |
|---|---|---|---|---|
| Groundnut | 0.478 | 21.7% | 0.220 | 46 |
| Rice | 0.717 | 24.4% | 0.418 | 63 |
| Maize | 0.810 | 36.2% | 0.024 | 39 |

Maize predictions are weak (few rows, low variance explained). Rice and Groundnut are usable.

The model was also tested on districts it never saw in training (train without the district, predict it), to see whether it generalises to a new district: RMSE 0.535-0.884 and R² 0.08-0.75 across six held-out districts. It does not generalise evenly, which is why the app only offers the six districts that are in the training data.

**What is deliberately missing:** a "what if rainfall changes" slider. In this data the rainfall effect is small and confounded (wet years differ in seed, irrigation and area too), and the linear coefficients can flip sign. A slider would send the wrong message, so the notebook shows a partial dependence plot instead: across 0-800 mm the average effect is only about 0.5 t/ha.

## Repo layout

```
app/app.py                     Streamlit app
app/requirements.txt           same pins as the root requirements.txt
requirements.txt               Streamlit Cloud reads this from the repo root
data/processed/panel.csv       930 modelling rows (district x crop x season x year)
models/model.pkl               trained sklearn pipeline
models/metrics.json            full metrics used by the app and this README
models/results.csv             all model x feature-set results
models/results_by_crop.csv     per-crop results
models/feature_importance.csv  linear coefficients, sorted
notebook/odisha_crop_yield.ipynb   EDA, feature building, model comparison, partial dependence
train_model.py                 trains and evaluates the models
build_dataset.py               builds panel.csv from the raw DES + Open-Meteo data
results/figures.png            figures used in the report
results/metrics.json           copy of the metrics table
```

`app/app.py` reads `data/processed/panel.csv` and `models/model.pkl` relative to the repo root, so keep the folder structure.

## Run locally

```bash
git clone https://github.com/Akshita07-byte/odisha-crop-yield.git
cd odisha-crop-yield
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

The app opens at http://localhost:8501.

To retrain the model (needs the raw downloads described in `build_dataset.py`):

```bash
python build_dataset.py     # writes data/processed/panel.csv
python train_model.py       # writes models/model.pkl and models/metrics.json
```

## Data

- **Crop area, production and yield (district level):** Directorate of Economics and Statistics, Ministry of Agriculture and Farmers Welfare, published as *District Crop Area, Production and Yield* on data.gov.in (GODL) and mirrored as a CSV release at https://github.com/yashveeeeeeer/india-geodata/releases/tag/india-district-crops-1997-2023 (ODC-By, attribution required). Yield is published in Tonnes/Hectare, which is the unit used here.
- **Weather:** Open-Meteo historical daily rainfall and temperature for each district's coordinates (no key needed), aggregated to season totals.

Six districts: Khordha, Cuttack, Ganjam, Balasore, Bargarh, Sambalpur. Three crops: Rice, Maize, Groundnut. Seasons as published in the source: Kharif, Rabi, Summer, Autumn, Winter.

## Limitations

- District-level only. Anything below district level is not supported by the data.
- 26 years, 6 districts, 3 crops: 930 rows. Small for ML, which is why a linear model with lag features wins.
- The season labels in the source data do not map one-to-one onto the usual Kharif/Rabi split; the mapping used here is documented in the notebook.
- No price, MSP, acreage forecast, satellite NDVI or soil data. Those are future work.
- Predictions are for the districts and crops in the training data only.

## Screenshots

_Add screenshots to `docs/screenshots/` and reference them here._

- `docs/screenshots/app-home.png` - default view with the prediction metric
- `docs/screenshots/app-chart.png` - yield history chart
- `docs/screenshots/app-model-table.png` - predicted vs actual test table

## Author

Akshita Nayak, B.Tech Information Technology, IIIT Bhubaneswar (2026-27).
