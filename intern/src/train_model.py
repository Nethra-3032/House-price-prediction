import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import optuna
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "house_prices.csv"
MODEL_PATH = BASE_DIR / "models" / "real_estate_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CURRENT_YEAR = 2026


def generate_synthetic_housing_data(n_samples: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    neighborhoods = [
        "Oak Ridge",
        "Willow Creek",
        "Maple Heights",
        "Cedar Grove",
        "Pine Hollow",
    ]
    house_styles = ["OneStory", "TwoStory", "SplitEntry", "Ranch", "CapeCod"]

    year_built = rng.integers(1950, 2022, size=n_samples)
    year_renovated = np.where(
        rng.random(n_samples) < 0.3,
        rng.integers(year_built, CURRENT_YEAR, size=n_samples),
        0,
    )
    sqft_living = rng.integers(700, 4200, size=n_samples)
    lot_area = sqft_living * rng.uniform(2.5, 4.0, size=n_samples)
    bedrooms = rng.integers(1, 6, size=n_samples)
    full_bath = rng.integers(1, 4, size=n_samples)
    half_bath = rng.integers(0, 2, size=n_samples)
    condition = rng.integers(2, 6, size=n_samples)
    overall_quality = rng.integers(3, 10, size=n_samples)
    garage_cars = rng.integers(0, 4, size=n_samples)
    sqft_basement = np.where(
        rng.random(n_samples) < 0.4,
        rng.integers(0, 1200, size=n_samples),
        0,
    )
    sqft_above = sqft_living - sqft_basement
    neighborhood = rng.choice(neighborhoods, size=n_samples)
    house_style = rng.choice(house_styles, size=n_samples)

    base_price = (
        sqft_living * 180
        + overall_quality * 12000
        + (CURRENT_YEAR - year_built) * -250
        + condition * 9000
        + garage_cars * 8000
    )
    renovation_premium = np.where(
        year_renovated > 0,
        (CURRENT_YEAR - year_renovated) * 500,
        0,
    )
    neighborhood_effect = np.array(
        [neighborhoods.index(nbr) for nbr in neighborhood]
    ) * 15000
    noise = rng.normal(0, 30000, size=n_samples)
    sale_price = np.clip(
        base_price + renovation_premium + neighborhood_effect + noise,
        50000,
        None,
    )

    df = pd.DataFrame(
        {
            "sale_price": sale_price,
            "lot_area": lot_area.astype(int),
            "overall_quality": overall_quality,
            "year_built": year_built,
            "year_renovated": year_renovated,
            "neighborhood": neighborhood,
            "bedrooms": bedrooms,
            "bathrooms": full_bath + 0.5 * half_bath,
            "full_bath": full_bath,
            "half_bath": half_bath,
            "sqft_living": sqft_living,
            "sqft_lot": lot_area.astype(int),
            "condition": condition,
            "house_style": house_style,
            "garage_cars": garage_cars,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
        }
    )

    df.loc[
        rng.choice(df.index, size=int(n_samples * 0.06), replace=False),
        "year_renovated",
    ] = 0
    df.loc[
        rng.choice(df.index, size=int(n_samples * 0.04), replace=False),
        "bedrooms",
    ] = np.nan
    df.loc[
        rng.choice(df.index, size=int(n_samples * 0.04), replace=False),
        "condition",
    ] = np.nan
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove outliers from the dataset using IQR method.
    Specifically for continuous columns: lot_area, sqft_living, sale_price.
    """
    df = df.copy()
    for col in ["lot_area", "sqft_living", "sale_price"]:
        if col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            filtered = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
            if len(filtered) > 0.85 * len(df):
                df = filtered
    return df


def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        print(f"Loading dataset from {DATA_PATH}")
        return pd.read_csv(DATA_PATH)

    print("No data file found. Generating synthetic housing dataset.")
    return generate_synthetic_housing_data(600)


def build_pipeline():
    numeric_features = [
        "lot_area",
        "overall_quality",
        "year_built",
        "year_renovated",
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "condition",
        "garage_cars",
        "sqft_above",
        "sqft_basement",
        "full_bath",
        "half_bath",
        "house_age",
        "years_since_renovation",
        "total_rooms",
        "living_area_per_room",
        "neighborhood_price_per_sqft",
        "quality_age_interaction",
        "area_quality",
    ]
    categorical_features = ["neighborhood", "house_style"]

    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="missing"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(random_state=42, n_jobs=-1)),
        ]
    )

    return pipeline


def tune_model(X, y):
    pipeline = build_pipeline()

    def objective(trial):
        model_type = trial.suggest_categorical(
            "model_type",
            ["ridge", "random_forest"],
        )

        if model_type == "ridge":
            alpha = trial.suggest_float("ridge_alpha", 0.01, 100.0, log=True)
            model = Ridge(alpha=alpha, random_state=42)
        else:
            n_estimators = trial.suggest_int("rf_n_estimators", 50, 300)
            max_depth = trial.suggest_int("rf_max_depth", 5, 25)
            min_samples_split = trial.suggest_int(
                "rf_min_samples_split",
                2,
                10,
            )
            min_samples_leaf = trial.suggest_int("rf_min_samples_leaf", 1, 10)
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=-1
            )

        pipeline.set_params(model=model)

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            pipeline,
            X,
            y,
            scoring="neg_root_mean_squared_error",
            cv=kf,
            n_jobs=-1,
        )
        rmse = -np.mean(scores)
        return rmse

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=30)

    best_params = study.best_trial.params
    if best_params["model_type"] == "ridge":
        best_model = Ridge(alpha=best_params["ridge_alpha"], random_state=42)
    else:
        best_model = RandomForestRegressor(
            n_estimators=best_params["rf_n_estimators"],
            max_depth=best_params["rf_max_depth"],
            min_samples_split=best_params["rf_min_samples_split"],
            min_samples_leaf=best_params["rf_min_samples_leaf"],
            random_state=42,
            n_jobs=-1
        )

    best_pipeline = build_pipeline()
    best_pipeline.set_params(model=best_model)
    best_pipeline.fit(X, y)

    class BestModelWrapper:
        def __init__(self, pipeline, params):
            self.best_estimator_ = pipeline
            self.best_params_ = params

        @property
        def best_estimator(self):
            return self.best_estimator_

        @property
        def best_params(self):
            return self.best_params_

    return BestModelWrapper(best_pipeline, best_params)


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mape = mean_absolute_percentage_error(y_test, predictions)

    diagnostics = pd.DataFrame(
        {
            "actual": y_test,
            "predicted": predictions,
            "residual": y_test - predictions,
        }
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(diagnostics["actual"], diagnostics["predicted"], alpha=0.6)
    ax.plot(
        diagnostics["actual"],
        diagnostics["actual"],
        color="red",
        linestyle="--",
        label="Perfect prediction",
    )
    ax.set_xlabel("Actual Sale Price")
    ax.set_ylabel("Predicted Sale Price")
    ax.set_title("Predicted vs Actual Sale Price")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    diagnostics_path = REPORT_DIR / "predicted_vs_actual.png"
    fig.savefig(diagnostics_path, dpi=200)
    plt.close(fig)

    return {
        "rmse": float(rmse),
        "mape": float(mape),
        "diagnostics_path": str(diagnostics_path),
        "best_params": (
            model.best_params if hasattr(model, "best_params")
            else (model.best_params_ if hasattr(model, "best_params_") else {})
        ),
    }


def main():
    SRC_DIR = Path(__file__).resolve().parent
    sys.path.insert(0, str(SRC_DIR))
    from features import build_neighborhood_price_lookup, engineer_features

    df = load_data()

    # Split raw dataset first to prevent target leakage
    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=42
    )

    print(f"Original train set size: {len(df_train)}")
    df_train = remove_outliers(df_train)
    print(f"Train set size after outlier removal: {len(df_train)}")

    # Build neighborhood price lookup from training set only
    neighborhood_price_lookup = build_neighborhood_price_lookup(df_train)

    # Engineer features on both sets using the training lookup
    df_train_eng = engineer_features(df_train, neighborhood_price_lookup)
    df_test_eng = engineer_features(df_test, neighborhood_price_lookup)

    target = "sale_price"
    feature_columns = [c for c in df_train_eng.columns if c != target]

    X_train = df_train_eng[feature_columns]
    y_train = df_train_eng[target]
    X_test = df_test_eng[feature_columns]
    y_test = df_test_eng[target]

    print("Tuning models and searching for the best estimator...")
    search = tune_model(X_train, y_train)
    print(f"Best estimator: {search.best_estimator_}")
    print(f"Best parameters: {search.best_params_}")

    metrics = evaluate_model(search.best_estimator_, X_test, y_test)
    print(f"Test RMSE: {metrics['rmse']:.2f}")
    print(f"Test MAPE: {metrics['mape']:.4f}")
    print(f"Saved diagnostics to {metrics['diagnostics_path']}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(search.best_estimator_, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")

    metadata = {
        "neighborhood_price_per_sqft": neighborhood_price_lookup,
        "default_price_per_sqft": (
            float(np.mean(list(neighborhood_price_lookup.values())))
            if neighborhood_price_lookup
            else 150.0
        ),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    print(f"Saved metadata to {METADATA_PATH}")

    with open(
        REPORT_DIR / "model_metrics.json",
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(metrics, metrics_file, indent=2)


if __name__ == "__main__":
    main()
