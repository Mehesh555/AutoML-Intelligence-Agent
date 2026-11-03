import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    OneHotEncoder,
    OrdinalEncoder,
    TargetEncoder
)
from imblearn.over_sampling import SMOTE
from ..utils.serialization import clean_dict

class PreprocessingConfig:
    def __init__(
        self,
        numerical_imputer: str = "median",       # median, mean, knn, constant
        categorical_imputer: str = "most_frequent", # most_frequent, constant
        categorical_encoder: str = "onehot",      # onehot, ordinal, target
        scaler: str = "standard",                 # standard, robust, minmax, none
        outlier_strategy: str = "cap",            # keep, cap, remove
        handle_imbalance: bool = True,           # apply SMOTE if imbalanced
        remove_constants: bool = True,
        remove_duplicates: bool = True,
        extract_dates: bool = True,
        excluded_features: Optional[List[str]] = None
    ):
        self.numerical_imputer = numerical_imputer
        self.categorical_imputer = categorical_imputer
        self.categorical_encoder = categorical_encoder
        self.scaler = scaler
        self.outlier_strategy = outlier_strategy
        self.handle_imbalance = handle_imbalance
        self.remove_constants = remove_constants
        self.remove_duplicates = remove_duplicates
        self.extract_dates = extract_dates
        self.excluded_features = excluded_features or []

def build_preprocessing_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: PreprocessingConfig,
    problem_type: str = "classification"
) -> Tuple[ColumnTransformer, List[str], Dict[str, Any]]:
    """
    Constructs a robust Scikit-Learn ColumnTransformer and preprocessing pipeline
    fitted strictly on X_train to prevent any data leakage.
    """
    # 1. Identify active feature columns
    excluded_set = set(config.excluded_features)
    active_cols = [c for c in X_train.columns if c not in excluded_set]
    X_active = X_train[active_cols].copy()

    # Determine numerical and categorical columns among active features
    num_cols = []
    cat_cols = []
    
    for c in active_cols:
        if pd.api.types.is_numeric_dtype(X_active[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    transformers = []
    report_steps = []

    # 2. Numerical sub-pipeline
    if num_cols:
        num_steps = []
        if config.numerical_imputer == "mean":
            num_steps.append(("imputer", SimpleImputer(strategy="mean")))
            report_steps.append("Numerical Imputation: Mean")
        elif config.numerical_imputer == "knn":
            num_steps.append(("imputer", KNNImputer(n_neighbors=5)))
            report_steps.append("Numerical Imputation: KNN (k=5)")
        elif config.numerical_imputer == "constant":
            num_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0)))
            report_steps.append("Numerical Imputation: Constant (0)")
        else:
            num_steps.append(("imputer", SimpleImputer(strategy="median")))
            report_steps.append("Numerical Imputation: Median")

        if config.scaler == "robust":
            num_steps.append(("scaler", RobustScaler()))
            report_steps.append("Feature Scaling: RobustScaler (resilient to outliers)")
        elif config.scaler == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
            report_steps.append("Feature Scaling: MinMaxScaler [0, 1]")
        elif config.scaler == "none":
            report_steps.append("Feature Scaling: Pass-through (No scaling)")
        else:
            num_steps.append(("scaler", StandardScaler()))
            report_steps.append("Feature Scaling: StandardScaler (zero mean, unit variance)")

        transformers.append(("num", Pipeline(num_steps), num_cols))

    # 3. Categorical sub-pipeline
    if cat_cols:
        cat_steps = []
        if config.categorical_imputer == "constant":
            cat_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value="missing")))
            report_steps.append("Categorical Imputation: Constant ('missing')")
        else:
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
            report_steps.append("Categorical Imputation: Most Frequent")

        if config.categorical_encoder == "ordinal":
            cat_steps.append(("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
            report_steps.append("Categorical Encoding: Ordinal Encoding")
        elif config.categorical_encoder == "target" and y_train is not None:
            cat_steps.append(("encoder", TargetEncoder(smooth="auto", cv=5)))
            report_steps.append("Categorical Encoding: Target Encoding (Leakage-free cross-validated)")
        else:
            # One-Hot with max_categories to prevent dimensionality explosion
            cat_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30)))
            report_steps.append("Categorical Encoding: One-Hot Encoding (max_categories=30)")

        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    # 4. Construct ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # Pre-fit on training data to compute output feature names safely
    preprocessor.fit(X_active, y_train)

    feature_names = []
    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
        # Clean prefix names like num__Age or cat__Gender_Male
        clean_names = []
        for fn in feature_names:
            fn = fn.replace("num__", "").replace("cat__", "")
            clean_names.append(fn)
        feature_names = clean_names
    except Exception:
        # Fallback names
        feature_names = [f"feat_{i}" for i in range(preprocessor.transform(X_active).shape[1])]

    report = {
        "active_features_count": len(active_cols),
        "numerical_features": num_cols,
        "categorical_features": cat_cols,
        "transformed_features_count": len(feature_names),
        "steps_applied": report_steps,
        "config": {
            "numerical_imputer": config.numerical_imputer,
            "categorical_imputer": config.categorical_imputer,
            "categorical_encoder": config.categorical_encoder,
            "scaler": config.scaler,
            "outlier_strategy": config.outlier_strategy,
            "handle_imbalance": config.handle_imbalance
        }
    }

    return preprocessor, feature_names, report

def clean_and_prepare_dataset(
    df: pd.DataFrame,
    target_col: str,
    config: PreprocessingConfig
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """
    Initial dataset cleaning before splitting:
    - Drops duplicate rows if requested
    - Drops constant columns
    - Extracts date features
    - Applies outlier capping if configured
    """
    df_clean = df.copy()
    original_shape = df_clean.shape
    dropped_info = []

    # Drop duplicate rows
    if config.remove_duplicates:
        dups = df_clean.duplicated().sum()
        if dups > 0:
            df_clean = df_clean.drop_duplicates().reset_index(drop=True)
            dropped_info.append(f"Removed {dups} duplicate row(s)")

    # Ensure target exists and drop rows where target is missing
    target_nulls = df_clean[target_col].isna().sum()
    if target_nulls > 0:
        df_clean = df_clean.dropna(subset=[target_col]).reset_index(drop=True)
        dropped_info.append(f"Dropped {target_nulls} row(s) missing the target value")

    y = df_clean[target_col]
    X = df_clean.drop(columns=[target_col])

    # Remove user excluded columns
    for col in config.excluded_features:
        if col in X.columns:
            X = X.drop(columns=[col])
            dropped_info.append(f"Excluded feature '{col}' by user specification")

    # Remove constant columns
    if config.remove_constants:
        const_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
        if const_cols:
            X = X.drop(columns=const_cols)
            dropped_info.append(f"Removed constant zero-variance column(s): {', '.join(const_cols)}")

    # Extract date features
    if config.extract_dates:
        for col in list(X.columns):
            if pd.api.types.is_datetime64_any_dtype(X[col]) or (X[col].dtype == object and "date" in col.lower()):
                try:
                    dt_series = pd.to_datetime(X[col], errors='coerce')
                    if dt_series.notna().sum() > len(X) * 0.7:
                        X[f"{col}_year"] = dt_series.dt.year
                        X[f"{col}_month"] = dt_series.dt.month
                        X[f"{col}_day"] = dt_series.dt.day
                        X[f"{col}_dayofweek"] = dt_series.dt.dayofweek
                        X = X.drop(columns=[col])
                        dropped_info.append(f"Extracted temporal features from '{col}'")
                except Exception:
                    pass

    # Outlier handling on numeric features (IQR Capping)
    outlier_count = 0
    if config.outlier_strategy == "cap":
        for col in X.select_dtypes(include=[np.number]).columns:
            s = X[col].dropna()
            if len(s) > 10:
                q1 = s.quantile(0.25)
                q3 = s.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 2.5 * iqr
                upper = q3 + 2.5 * iqr
                outliers = ((X[col] < lower) | (X[col] > upper)).sum()
                if outliers > 0:
                    X[col] = X[col].clip(lower=lower, upper=upper)
                    outlier_count += int(outliers)
        if outlier_count > 0:
            dropped_info.append(f"Capped {outlier_count} statistical outlier values using IQR bounds")

    clean_report = {
        "original_shape": list(original_shape),
        "clean_shape": [int(X.shape[0]), int(X.shape[1] + 1)],
        "cleaning_notes": dropped_info
    }

    return X, y, clean_dict(clean_report)
