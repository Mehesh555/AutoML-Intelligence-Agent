# AutoML Intelligence Agent — AI-Powered Machine Learning & Analytics Platform

An enterprise-grade, end-to-end Automated Machine Learning (AutoML) web application that empowers users to upload any tabular dataset (CSV, Excel, or JSON), automatically analyze schema and data quality, formulate the optimal machine learning problem, perform intelligent preprocessing with data-leakage protection, train and tune candidate algorithms with Optuna, compare models on held-out data, interpret feature importance via SHAP, generate real-time predictions, and export executive ML reports.

---

## 🌟 Key Features

### 1. Dataset Upload & Intelligent Profiling
- **Multi-Format Support**: Upload CSV, Excel (`.xlsx`, `.xls`), and JSON datasets, or load built-in real-world benchmarks (Customer Churn, House Prices, Heart Disease, Wine Quality).
- **Automated Structural Audit**: Classifies attributes into numerical, categorical, datetime, boolean, ID candidate, constant zero-variance, and high-cardinality groups.
- **Hygiene & Data Quality Index (0-100)**: Evaluates missing cell rates, duplicate rows, skewness, and IQR outlier anomalies.
- **AI-Powered Synthesis**: Natural-language pattern summary, data quality issues, recommended preprocessing, and algorithms.

### 2. Intelligent Target Selection & Problem Formulation
- **Heuristic Target Recommendation**: Scores candidate target columns by name semantics, column position, and distribution characteristics.
- **Problem Formulation Engine**: Automatically detects binary classification, multiclass classification, or continuous regression with manual override capabilities.
- **Class Imbalance Audit**: Detects severe class distributions and selects appropriate evaluation metrics (F1-score, balanced accuracy) and SMOTE sampling strategies.

### 3. Preprocessing Studio (Scikit-Learn ColumnTransformer)
- **Strict Leakage Prevention**: Preprocessors and scalers are fitted exclusively on training folds; synthetic oversampling (SMOTE) is applied strictly to training partitions.
- **Configurable Imputation**: Median, Mean, KNN ($k=5$), or Constant ($0$ / 'missing').
- **Categorical Encodings**: One-Hot Encoding (with `max_categories=30` protection against dimensionality explosion), Ordinal Encoding, and Cross-Validated Target Encoding.
- **Feature Scaling**: StandardScaler, RobustScaler (outlier-resilient), MinMaxScaler, or Pass-Through.
- **Outlier Capping**: Dynamic IQR clipping ($Q_1 - 2.5 \cdot \text{IQR}$ to $Q_3 + 2.5 \cdot \text{IQR}$).
- **Feature Exclusion**: Interactive checklist to exclude IDs, identifiers, or potential leakage columns.

### 4. AutoML Model Training & Hyperparameter Tuning
- **Candidate Pool**:
  - *Classification*: Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost, KNN, SVM, Decision Tree, Gaussian Naive Bayes.
  - *Regression*: Linear Regression (OLS), Ridge, Lasso, ElasticNet, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost, KNN, SVR, Decision Tree.
- **Optimization Modes**:
  - *Fast Mode*: Sensible pre-tuned hyperparameters with cross-validation.
  - *Balanced Mode*: Optuna Bayesian optimization (10 trials).
  - *Thorough Mode*: Optuna Bayesian optimization (25 trials).
- **Asynchronous Non-Blocking Execution**: Background worker thread with real-time progress tracking, live log streaming, and cancellation support.

### 5. Benchmark Comparison & Best Model Recommendation
- **Interactive Leaderboard Table**: Real computed metrics (Accuracy, F1-Score, Precision, Recall, Balanced Accuracy, ROC-AUC for classification; $R^2$, Adjusted $R^2$, RMSE, MAE, MAPE for regression; CV score, and training latency).
- **Best Model Recommendation**: Analyzes primary metric margin of victory, compares against the runner-up, detects overfitting risks (train CV vs test hold-out discrepancy), and generates natural language explanations.
- **Export Capabilities**: 1-click export of comparison leaderboard to CSV.

### 6. In-Depth Model Evaluation Diagnostics
- *Classification*: Interactive Confusion Matrix (with sample counts and normalized ratios), ROC Curve (FPR vs TPR with AUC score), Precision-Recall Curve, and per-class classification report (Precision, Recall, F1, Support).
- *Regression*: Actual vs Predicted scatter plot (with ideal $45^\circ$ reference line), Residuals vs Predicted plot, and Residual error distribution histogram.

### 7. Model Explainability & Interpretability (XAI)
- **Native Feature Importance**: Tree MDI importances and normalized linear coefficients.
- **Model-Agnostic Permutation Importance**: Measures performance drop when features are shuffled on held-out test data.
- **SHAP Summary**: Shapley additive explanations computing sample-level marginal impact.

### 8. Prediction Studio
- **Single-Record Inference**: Dynamically builds input form matching the active feature schema with an **Autofill Sample** feature for instant evaluation.
- **Batch CSV Inference**: Upload an unlabeled evaluation dataset to append predicted values, class probabilities, and prediction confidence scores, with downloadable results.

### 9. Persistent Model Registry
- **Deployable Packages**: Saves full `.joblib` model bundles containing the fitted estimator, preprocessing ColumnTransformer pipeline, and schema metadata.
- **Model Governance**: Lists versioned models with size, performance metrics, and 1-click binary download or deletion.

### 10. Executive Reports Generator
- **Professional PDF Reports**: Formatted executive summary documents generated via ReportLab with tables, quality scores, and recommendations.
- **Standalone HTML Reports**: Modern, responsive dark-mode HTML reports with embedded metrics and progress charts.

---

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Lucide React, Recharts, Framer Motion |
| **Backend** | Python 3.11, FastAPI, Starlette, Uvicorn, Pydantic |
| **Machine Learning** | Scikit-Learn, XGBoost, LightGBM, CatBoost, SciPy, Imbalanced-learn, Joblib |
| **Optimization & XAI** | Optuna (Bayesian search), SHAP (Shapley values) |
| **Document Generation**| ReportLab (PDF), Jinja/HTML |

---

## 🚀 Quick Start Guide

### Option 1: Single Unified Server (Recommended)
FastAPI serves the API and the built production React frontend together on port `8000`:
```bash
# Double click start.bat or run in terminal:
start.bat
```
Then navigate to: **`http://127.0.0.1:8000`**

### Option 2: Full Development Mode (Hot Reloading)
Runs FastAPI on port `8000` and Vite dev server on port `5173`:
```bash
# Double click dev.bat or run in terminal:
dev.bat
```
- **Frontend App**: `http://127.0.0.1:5173`
- **FastAPI Swagger Docs**: `http://127.0.0.1:8000/docs`

---

## ☁️ Deploying on Render

### Option A: Blueprint Deploy (Recommended — uses `render.yaml` + `Dockerfile`)
1. Go to [Render Dashboard](https://dashboard.render.com/) and click **New +** → **Blueprint**.
2. Connect your GitHub repository: `Mehesh555/AutoML-Intelligence-Agent`.
3. Render automatically detects `render.yaml`, builds the React frontend + Python ML backend via the multi-stage `Dockerfile`, and configures `/api/health` as the health check.
4. Click **Apply** to deploy.

### Option B: Manual Web Service (Docker or Python)
- **Docker Runtime**: Select **Docker** as the environment — Render uses `Dockerfile` automatically.
- **Python Runtime**:
  - **Build Command**: `chmod +x render-build.sh && ./render-build.sh`
  - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
  - **Health Check Path**: `/api/health`

> **Note**: Render's Free tier provides 512 MB RAM; heavy Optuna Thorough Mode runs or large datasets may require a Starter (or higher) instance for optimal memory headroom.

---

## 📂 Project Structure

```
automl-intelligence-agent/
├── backend/
│   ├── config.py                  # Storage paths and runtime limits
│   ├── main.py                    # FastAPI application and static mount
│   ├── models_storage/            # Serialized .joblib model registry packages
│   ├── reports/                   # Generated PDF, HTML, and CSV reports
│   ├── uploads/                   # Staged dataset files
│   ├── routes/
│   │   ├── dataset_routes.py      # Uploads, preview, analysis, and targets
│   │   ├── training_routes.py     # Algorithm catalog, background training jobs
│   │   ├── prediction_routes.py   # Single-record and batch predictions
│   │   ├── model_registry_routes.py # Save, download, and delete model bundles
│   │   └── report_routes.py       # PDF/HTML report generators
│   ├── services/
│   │   ├── dataset_analyzer.py    # Schema profiling and AI summary engine
│   │   ├── problem_detector.py    # Heuristic problem formulation
│   │   ├── preprocessing_engine.py# Scikit-learn ColumnTransformer pipeline
│   │   ├── model_selector.py      # Candidate algorithms catalog & filtering
│   │   ├── hyperparameter_optimizer.py # Fast, Balanced, and Thorough Optuna tuning
│   │   ├── model_trainer.py       # Async job executor and background worker
│   │   ├── evaluation_engine.py   # Statistical scoring (confusion matrix, ROC, residuals)
│   │   ├── explainability_engine.py# SHAP values and permutation importance
│   │   ├── best_model_recommender.py # Winner ranking & overfitting diagnosis
│   │   ├── prediction_engine.py   # Real-time inference pipelines
│   │   └── report_generator.py    # ReportLab PDF and standalone HTML reports
│   └── utils/
│       └── serialization.py       # NumPy/NaN-safe JSON serialization
├── frontend/
│   ├── src/
│   │   ├── components/            # Navbar, Sidebar, StatCards
│   │   ├── tabs/                  # 10 dashboard tab views
│   │   ├── services/api.ts        # Typed API client
│   │   ├── types/index.ts         # TypeScript definitions
│   │   ├── App.tsx                # Master state controller
│   │   └── main.tsx               # Root entrypoint
│   ├── dist/                      # Pre-compiled production bundle
│   └── package.json
├── sample_datasets/               # Customer Churn, House Prices, Heart Disease, Wine Quality
├── tests/                         # Direct service and end-to-end regression tests
├── start.bat                      # One-click unified launcher
└── dev.bat                        # Dev mode launcher
```
