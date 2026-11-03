import re
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from .problem_detector import detect_problem_type
from ..utils.serialization import clean_dict

def analyze_dataset(df: pd.DataFrame, dataset_name: str = "Uploaded Dataset") -> Dict[str, Any]:
    """
    Performs deep automated statistical and structural analysis of any tabular dataset.
    """
    total_rows, total_cols = df.shape
    memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    duplicate_rows = int(df.duplicated().sum())

    numerical_cols = []
    categorical_cols = []
    datetime_cols = []
    boolean_cols = []
    id_candidates = []
    constant_cols = []
    high_cardinality_cols = []
    column_profiles = []

    target_keywords = [
        "target", "label", "class", "churn", "exited", "status", "price", "saleprice", 
        "cost", "revenue", "income", "salary", "outcome", "survived", "default", 
        "fraud", "disease", "diagnosis", "quality", "rating", "score"
    ]
    id_keywords = ["id", "uuid", "guid", "key", "index", "code", "patient", "customer"]

    for col in df.columns:
        series = df[col]
        dtype_str = str(series.dtype)
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2)
        unique_count = int(series.nunique())
        
        # Determine column family
        is_bool = pd.api.types.is_bool_dtype(series) or (unique_count == 2 and set(series.dropna().unique()).issubset({0, 1, '0', '1', 'True', 'False', 'true', 'false'}))
        is_const = unique_count <= 1
        is_datetime = False
        
        if not is_bool and not is_const:
            if pd.api.types.is_datetime64_any_dtype(series):
                is_datetime = True
            elif series.dtype == object and total_rows > 0:
                # Test if parsable as date on sample
                sample_non_null = series.dropna().astype(str).head(20)
                if len(sample_non_null) > 0 and all(re.search(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{4}', s) for s in sample_non_null):
                    is_datetime = True

        is_numeric = pd.api.types.is_numeric_dtype(series) and not is_bool and not is_datetime
        is_categorical = not is_numeric and not is_datetime and not is_bool

        # Check ID candidate
        col_lower = col.lower().strip()
        is_id = False
        if any(ik in col_lower for ik in id_keywords) or (unique_count == total_rows and total_rows > 10):
            is_id = True
            id_candidates.append(col)

        if is_const:
            constant_cols.append(col)
        elif is_bool:
            boolean_cols.append(col)
        elif is_datetime:
            datetime_cols.append(col)
        elif is_numeric:
            numerical_cols.append(col)
        elif is_categorical:
            categorical_cols.append(col)
            if unique_count > 50:
                high_cardinality_cols.append(col)

        # Basic distribution metrics for column
        col_info = {
            "name": col,
            "dtype": dtype_str,
            "category": "boolean" if is_bool else ("datetime" if is_datetime else ("numeric" if is_numeric else "categorical")),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "is_id": is_id,
            "is_constant": is_const,
            "is_high_cardinality": unique_count > 50 and is_categorical,
            "sample_values": [str(x) for x in series.dropna().head(5).tolist()]
        }

        if is_numeric:
            clean_s = series.dropna()
            if len(clean_s) > 0:
                q1 = float(clean_s.quantile(0.25))
                q3 = float(clean_s.quantile(0.75))
                iqr = q3 - q1
                outlier_count = int(((clean_s < (q1 - 1.5 * iqr)) | (clean_s > (q3 + 1.5 * iqr))).sum())
                
                col_info["stats"] = {
                    "mean": round(float(clean_s.mean()), 3),
                    "std": round(float(clean_s.std()), 3) if len(clean_s) > 1 else 0.0,
                    "min": round(float(clean_s.min()), 3),
                    "q25": round(q1, 3),
                    "median": round(float(clean_s.median()), 3),
                    "q75": round(q3, 3),
                    "max": round(float(clean_s.max()), 3),
                    "skewness": round(float(clean_s.skew()), 3) if len(clean_s) > 2 else 0.0,
                    "outlier_count": outlier_count
                }
        elif is_categorical or is_bool:
            top_vals = series.value_counts(dropna=False).head(5)
            col_info["top_categories"] = [
                {"label": str(idx), "count": int(cnt), "pct": round(float(cnt / total_rows) * 100, 2)}
                for idx, cnt in top_vals.items()
            ]

        column_profiles.append(col_info)

    # Compute correlation matrix for numeric columns
    numeric_df = df[numerical_cols]
    correlation_data = {}
    if len(numerical_cols) >= 2 and total_rows > 1:
        corr_matrix = numeric_df.corr(method="pearson").round(3)
        corr_matrix = corr_matrix.fillna(0.0)
        correlation_data = {
            "columns": numerical_cols[:15],
            "values": [[float(corr_matrix.loc[r, c]) for c in numerical_cols[:15]] for r in numerical_cols[:15]]
        }

    # Intelligent Target Column Recommendation
    candidate_targets = []
    for col in df.columns:
        if col in id_candidates or col in constant_cols:
            continue
        col_lower = col.lower().strip()
        score = 0
        reasons = []

        # Matches typical target name
        for kw in target_keywords:
            if kw in col_lower:
                score += 50
                reasons.append(f"Column name matches target indicator '{kw}'")
                break
        
        # Position heuristic: targets often placed at last column
        if col == df.columns[-1]:
            score += 25
            reasons.append("Placed in the final column of the dataset")
        
        # Unique values heuristic
        uniq = df[col].nunique()
        if 2 <= uniq <= 15:
            score += 20
            reasons.append(f"Contains {uniq} discrete classes suitable for classification")
        elif pd.api.types.is_numeric_dtype(df[col]) and uniq > 30 and missing_pct < 10:
            score += 15
            reasons.append("Continuous numeric distribution suitable for regression")

        if score > 0:
            candidate_targets.append({
                "column": col,
                "score": score,
                "reasons": reasons
            })

    candidate_targets.sort(key=lambda x: x["score"], reverse=True)
    recommended_target = candidate_targets[0]["column"] if candidate_targets else df.columns[-1]

    # Detect ML problem for the recommended target
    target_series = df[recommended_target]
    problem_info = detect_problem_type(target_series)

    # Calculate Data Quality Score (0 - 100)
    total_cells = total_rows * total_cols
    total_missing = int(df.isna().sum().sum())
    missing_ratio = total_missing / max(total_cells, 1)
    dup_ratio = duplicate_rows / max(total_rows, 1)
    
    dq_score = 100.0 - (missing_ratio * 150.0) - (dup_ratio * 100.0) - (len(constant_cols) * 5.0)
    dq_score = max(min(round(dq_score, 1), 100.0), 30.0)

    # Generate AI Dataset Insights Summary
    ai_summary = generate_dataset_summary(
        dataset_name=dataset_name,
        total_rows=total_rows,
        total_cols=total_cols,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        missing_count=total_missing,
        duplicate_rows=duplicate_rows,
        constant_cols=constant_cols,
        high_cardinality_cols=high_cardinality_cols,
        recommended_target=recommended_target,
        problem_info=problem_info,
        dq_score=dq_score
    )

    return clean_dict({
        "dataset_name": dataset_name,
        "rows": total_rows,
        "columns_count": total_cols,
        "memory_mb": memory_mb,
        "duplicate_rows": duplicate_rows,
        "data_quality_score": dq_score,
        "column_profiles": column_profiles,
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "boolean_columns": boolean_cols,
        "id_columns": id_candidates,
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_cardinality_cols,
        "correlation_matrix": correlation_data,
        "target_recommendations": candidate_targets[:5],
        "default_target": recommended_target,
        "default_problem_type": problem_info["problem_type"],
        "problem_details": problem_info,
        "ai_summary": ai_summary
    })

def generate_dataset_summary(
    dataset_name: str,
    total_rows: int,
    total_cols: int,
    numerical_cols: List[str],
    categorical_cols: List[str],
    missing_count: int,
    duplicate_rows: int,
    constant_cols: List[str],
    high_cardinality_cols: List[str],
    recommended_target: str,
    problem_info: Dict[str, Any],
    dq_score: float
) -> Dict[str, Any]:
    """Generates deterministic, pattern-aware AI analytical summaries."""
    prob_type = problem_info["problem_type"]
    subtype = problem_info.get("subtype", "")
    is_imbalanced = problem_info.get("is_imbalanced", False)

    content_desc = (
        f"The '{dataset_name}' dataset encompasses {total_rows:,} instances and {total_cols} attributes "
        f"({len(numerical_cols)} numeric, {len(categorical_cols)} categorical). It is well-structured for machine learning "
        f"with an overall Data Quality index of {dq_score}/100."
    )

    patterns = [
        f"Feature distribution spans {len(numerical_cols)} quantitative dimensions and {len(categorical_cols)} qualitative factors.",
        f"Primary identified objective is '{recommended_target}' ({prob_type.capitalize()} - {subtype})."
    ]
    if is_imbalanced:
        patterns.append("Target distribution demonstrates moderate-to-severe class imbalance, requiring weighted loss or sampling.")
    else:
        patterns.append("Target labels show healthy distribution across classes/ranges.")

    issues = []
    if missing_count > 0:
        issues.append(f"Found {missing_count} total missing cell values requiring automated statistical imputation.")
    if duplicate_rows > 0:
        issues.append(f"Detected {duplicate_rows} redundant record rows suitable for deduplication.")
    if constant_cols:
        issues.append(f"Zero-variance constant feature(s) detected: {', '.join(constant_cols)} (safe to drop).")
    if high_cardinality_cols:
        issues.append(f"High-cardinality categorical attributes: {', '.join(high_cardinality_cols)}.")
    if not issues:
        issues.append("Data hygiene is optimal: no missing cells, zero duplicates, and no uninformative constant columns.")

    rec_preprocessing = [
        "Robust/Standard scaling for numerical features to normalize variance across scales.",
        "One-Hot encoding with frequency grouping for categorical features to prevent sparsity.",
        "Median imputation for numerical nulls and most-frequent imputation for categorical nulls.",
        "Interquartile range (IQR) detection to safely cap extreme statistical anomalies."
    ]
    if is_imbalanced and prob_type == "classification":
        rec_preprocessing.append("Synthetic Minority Over-sampling (SMOTE) strictly within training folds to avoid data leakage.")

    rec_algorithms = []
    if prob_type == "classification":
        rec_algorithms = [
            "Random Forest Classifier (robust against outliers, captures non-linear interactions)",
            "LightGBM & XGBoost (fast gradient boosting with excellent multiclass/binary performance)",
            "Logistic Regression with L2 regularization (strong linear baseline with interpretability)",
            "HistGradientBoosting Classifier (high efficiency with native categorical support)"
        ]
    else:
        rec_algorithms = [
            "Random Forest Regressor (strong non-linear benchmark resilient to noisy features)",
            "Gradient Boosting & XGBoost Regressor (state-of-the-art predictive accuracy on tabular data)",
            "Ridge & Lasso Regression (interpretable linear models with penalty regularization)",
            "CatBoost Regressor (superior handling of categorical attributes and smooth predictions)"
        ]

    return {
        "dataset_description": content_desc,
        "important_patterns": patterns,
        "data_quality_issues": issues,
        "suggested_target": recommended_target,
        "suggested_problem_type": f"{prob_type.capitalize()} ({subtype})",
        "recommended_preprocessing": rec_preprocessing,
        "recommended_algorithms": rec_algorithms
    }
