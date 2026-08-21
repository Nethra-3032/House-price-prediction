from typing import Dict, Optional

import numpy as np
import pandas as pd

CURRENT_YEAR = 2026


def build_neighborhood_price_lookup(df: pd.DataFrame) -> Dict[str, float]:
    if "sale_price" not in df.columns or "sqft_living" not in df.columns:
        return {}

    # Calculate price per sqft for each house first, then take the mean
    # per neighborhood.
    price_per_sqft = df["sale_price"] / np.maximum(df["sqft_living"], 1)
    lookup = price_per_sqft.groupby(df["neighborhood"]).mean()
    return lookup.to_dict()


def engineer_features(
    df: pd.DataFrame,
    neighborhood_price_lookup: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    df = df.copy()

    # Age features
    df["house_age"] = CURRENT_YEAR - df["year_built"]
    df["years_since_renovation"] = np.where(
        df["year_renovated"] > 0,
        CURRENT_YEAR - df["year_renovated"],
        0,
    )

    # Room statistics
    df["total_rooms"] = (
        df["bedrooms"].fillna(0)
        + df["full_bath"].fillna(0) * 1.5
        + df["half_bath"].fillna(0) * 0.75
    )
    df["living_area_per_room"] = df["sqft_living"] / np.maximum(
        df["total_rooms"], 1
    )

    # Neighborhood price per square foot (averages) mapping
    if neighborhood_price_lookup is None:
        if "sale_price" in df.columns:
            neighborhood_price_lookup = build_neighborhood_price_lookup(df)
        else:
            neighborhood_price_lookup = {}

    default_value = (
        np.mean(list(neighborhood_price_lookup.values()))
        if neighborhood_price_lookup
        else 150.0
    )

    df["neighborhood_price_per_sqft"] = (
        df["neighborhood"]
        .map(neighborhood_price_lookup)
        .fillna(default_value)
    )

    # Interaction features
    df["quality_age_interaction"] = df["overall_quality"] * df["house_age"]
    df["area_quality"] = df["sqft_living"] * df["overall_quality"]

    return df
