# House Price Prediction

A regression project that predicts median house prices for California neighborhoods using the **California Housing Prices** dataset. The notebook walks through the full ML workflow — EDA, preprocessing, baseline modeling, model selection via cross-validation, hyperparameter tuning, final evaluation, and inference.

## 📋 Overview

Given census-block-level features (location, housing age, room counts, population, income, and proximity to the ocean), the goal is to predict `median_house_value`.

**Workflow:**
```
EDA → preprocessing → baseline model → model selection (CV) → tuning (GridSearchCV) → final evaluation → inference
```

## 📂 Project Structure

```
House_Price_Prediction/
├── House_Price_Prediction.ipynb   # Main notebook
├── data/
│   └── housing.csv                # Dataset (download separately, see below)
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset

**California Housing Prices** — [Kaggle link](https://www.kaggle.com/datasets/camnugent/california-housing-prices)

| Column | Description |
|---|---|
| `longitude` | How far west a house is (higher = farther west) |
| `latitude` | How far north a house is (higher = farther north) |
| `housing_median_age` | Median age of houses in the block |
| `total_rooms` | Total rooms in the block |
| `total_bedrooms` | Total bedrooms in the block |
| `population` | Total population in the block |
| `households` | Total households in the block |
| `median_income` | Median income for households in the block |
| `ocean_proximity` | Categorical distance to the ocean |
| `median_house_value` | **Target** — median house value for the block |

### Download the data
1. Download `housing.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/camnugent/california-housing-prices).
2. Place it inside the `data/` folder: `data/housing.csv`.

## ⚙️ Workflow Details

1. **EDA**
   - Missing value & duplicate analysis
   - Distribution plots, boxplots for outliers
   - Correlation heatmap and correlation with target
2. **Preprocessing**
   - `ColumnTransformer` pipeline: median imputation + scaling for numeric features, most-frequent imputation + one-hot encoding for categorical features
   - Train/test split (80/20)
3. **Baseline Model**
   - Linear Regression, evaluated with RMSE, MAE, R²
4. **Model Selection (Cross-Validation)**
   - 5-fold CV comparing Linear Regression, Ridge, Lasso, Random Forest, and HistGradientBoosting
5. **Hyperparameter Tuning**
   - `GridSearchCV` over `HistGradientBoostingRegressor` (best-performing model)
6. **Final Evaluation**
   - Retrain best model on full training set, evaluate on test set, residual plots
7. **Predictive System**
   - `predict_house_price(...)` function for single-record inference

## 📈 Results

| Model | CV RMSE |
|---|---|
| Linear Regression | baseline |
| Ridge | — |
| Lasso | — |
| Random Forest | — |
| **HistGradientBoosting (tuned)** | **best** |

> Exact numbers depend on your run — open the notebook to see metrics and plots after running all cells.

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run the notebook
```bash
git clone https://github.com/<your-username>/House_Price_Prediction.git
cd House_Price_Prediction
# place housing.csv inside the data/ folder
jupyter notebook House_Price_Prediction.ipynb
```

### Make a prediction
```python
example_pred = predict_house_price(
    model=hgb_best,
    longitude=-122.230,
    latitude=37.880,
    housing_median_age=41,
    total_rooms=880,
    total_bedrooms=129,
    population=322,
    households=126,
    median_income=8.3252,
    ocean_proximity="NEAR BAY"
)
print(round(example_pred, 2))
```

## 📈 Ideas for Improvement
- Create ratio features: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`
- Try a log transform on the target variable
- Tune `max_iter` and `max_bins` for HistGradientBoosting
- Try XGBoost or LightGBM
- Error analysis by location / price range
- Spatial or grouped cross-validation

## 🛠️ Built With
- [Python](https://www.python.org/)
- [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/)
- [scikit-learn](https://scikit-learn.org/) — pipelines, `ColumnTransformer`, `GridSearchCV`, `HistGradientBoostingRegressor`

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
