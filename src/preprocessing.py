"""
Data Preprocessing Module (Report Section 1.5.3 & 3.3.2).

Handles:
  - Missing values (median imputation for numeric, mode for categorical)
  - Infinite values & duplicate flow removal
  - Categorical encoding (OneHotEncoder for protocol_type)
  - Numerical scaling (RobustScaler to reduce outlier distortion while preserving anomaly tails)
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from config import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


class DataPreprocessor:
    """Cleans raw network flow records and transforms features for ML/DL models."""

    def __init__(
        self,
        categorical_features: list[str] | None = None,
        numeric_features: list[str] | None = None,
    ) -> None:
        self.categorical_features = categorical_features or list(CATEGORICAL_FEATURES)
        self.numeric_features = numeric_features or list(NUMERIC_FEATURES)
        self.feature_names_out_: list[str] = []
        self.pipeline = self._build_pipeline()
        self.clean_stats_: dict[str, int] = {}

    def _build_pipeline(self) -> ColumnTransformer:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipe, self.numeric_features),
                ("cat", cat_pipe, self.categorical_features),
            ],
            remainder="drop",
        )

    @staticmethod
    def clean_dataframe(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict[str, int]]:
        """Replace infinities, report missing values, and optionally drop duplicate rows."""
        out = df.copy()
        stats = {
            "raw_rows": int(len(out)),
            "missing_cells_before": int(out.isna().sum().sum()),
            "duplicates_removed": 0,
            "inf_replaced": 0,
        }
        num_cols = out.select_dtypes(include=[np.number]).columns
        inf_mask = np.isinf(out[num_cols].to_numpy())
        stats["inf_replaced"] = int(inf_mask.sum())
        if stats["inf_replaced"] > 0:
            out[num_cols] = out[num_cols].replace([np.inf, -np.inf], np.nan)

        if drop_duplicates:
            before = len(out)
            subset = [c for c in ALL_FEATURES if c in out.columns]
            if "label" in out.columns:
                subset.append("label")
            out = out.drop_duplicates(subset=subset).reset_index(drop=True)
            stats["duplicates_removed"] = int(before - len(out))

        stats["clean_rows"] = int(len(out))
        return out, stats

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self.pipeline.fit_transform(df[self.numeric_features + self.categorical_features])
        cat_names = list(
            self.pipeline.named_transformers_["cat"]
            .named_steps["encoder"]
            .get_feature_names_out(self.categorical_features)
        )
        self.feature_names_out_ = list(self.numeric_features) + cat_names
        # Clip extreme scaled values slightly so neural autoencoder gradients remain stable
        return np.clip(X, -15.0, 15.0).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self.pipeline.transform(df[self.numeric_features + self.categorical_features])
        return np.clip(X, -15.0, 15.0).astype(np.float32)
