# Real Estate Valuation Engine
A complete regression pipeline for property price estimation, including feature engineering, hyperparameter tuning, diagnostic plotting, and a professional FastAPI prediction endpoint.
## Structure
- `src/train_model.py` - train and evaluate the regression pipeline, serialize the model, and save diagnostic plots
- `src/app.py` - FastAPI backend for property value prediction
- `data/sample_housing.csv` - sample dataset if no custom dataset is available
- `models/real_estate_model.pkl` - output model artifact after training
- `reports/predicted_vs_actual.png` - regression diagnostics plot
## Setup
1. Create and activate a Python environment.
2. Install dependencies:
```bash
pip install -r requirements.txt
```
## Train the model
```bash
python src/train_model.py
```
This script will:
- load `data/house_prices.csv` if present, otherwise generate a synthetic dataset
- perform feature engineering and imputation
- tune a Ridge regression and RandomForest regressor using `GridSearchCV`
- save the best model to `models/real_estate_model.pkl`
- save diagnostics to `reports/predicted_vs_actual.png`
## Run the API
```bash
uvicorn src.app:app --reload
```
Then open `http://127.0.0.1:8000/docs` to explore the API.
## Prediction payload example
```json
{
  "lot_area": 8500,
  "overall_quality": 7,
  "year_built": 1995,
  "year_renovated": 2010,
  "neighborhood": "Willow Creek",
  "bedrooms": 4,
  "bathrooms": 3,
  "sqft_living": 2100,
  "sqft_lot": 9500,
  "condition": 4,
  "house_style": "TwoStory",
  "garage_cars": 2,
  "sqft_above": 1600,
  "sqft_basement": 500,
  "full_bath": 2,
  "half_bath": 1
}
```