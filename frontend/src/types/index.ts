export type ProblemType = 'classification' | 'regression';

export interface SampleDataset {
  id: string;
  name: string;
  filename: string;
  problem_type: string;
  description: string;
  records: number;
  target: string;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  category: 'numeric' | 'categorical' | 'datetime' | 'boolean';
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  is_id: boolean;
  is_constant: boolean;
  is_high_cardinality: boolean;
  sample_values: string[];
  stats?: {
    mean: number;
    std: number;
    min: number;
    q25: number;
    median: number;
    q75: number;
    max: number;
    skewness: number;
    outlier_count: number;
  };
  top_categories?: Array<{
    label: string;
    count: number;
    pct: number;
  }>;
}

export interface DatasetAnalysis {
  dataset_name: string;
  rows: number;
  columns_count: number;
  memory_mb: number;
  duplicate_rows: number;
  data_quality_score: number;
  column_profiles: ColumnProfile[];
  numerical_columns: string[];
  categorical_columns: string[];
  datetime_columns: string[];
  boolean_columns: string[];
  id_columns: string[];
  constant_columns: string[];
  high_cardinality_columns: string[];
  correlation_matrix?: {
    columns: string[];
    values: number[][];
  };
  target_recommendations: Array<{
    column: string;
    score: number;
    reasons: string[];
  }>;
  default_target: string;
  default_problem_type: ProblemType;
  problem_details: {
    problem_type: ProblemType;
    subtype?: string;
    num_classes?: number;
    classes?: string[];
    distribution?: Record<string, any>;
    is_imbalanced: boolean;
    recommended_primary_metric: string;
    detection_reason: string;
  };
  ai_summary: {
    dataset_description: string;
    important_patterns: string[];
    data_quality_issues: string[];
    suggested_target: string;
    suggested_problem_type: string;
    recommended_preprocessing: string[];
    recommended_algorithms: string[];
  };
}

export interface ModelCatalogItem {
  id: string;
  name: string;
  family: string;
  description: string;
  pros: string;
  recommended: boolean;
  selection_reason: string;
  default_selected: boolean;
}

export interface PreprocessingConfigState {
  numerical_imputer: string;
  categorical_imputer: string;
  categorical_encoder: string;
  scaler: string;
  outlier_strategy: string;
  handle_imbalance: boolean;
  excluded_features: string[];
}

export interface TrainedModel {
  id: string;
  name: string;
  hyperparameters: Record<string, any>;
  metrics: {
    accuracy?: number;
    f1_score?: number;
    f1_macro?: number;
    precision?: number;
    recall?: number;
    balanced_accuracy?: number;
    roc_auc?: number;
    log_loss?: number;
    r2_score?: number;
    adjusted_r2?: number;
    mae?: number;
    mse?: number;
    rmse?: number;
    mape?: number;
    training_time: number;
    cv_score: number;
    confusion_matrix?: {
      labels: string[];
      matrix: number[][];
      normalized: number[][];
    };
    roc_curve?: Array<{ fpr: number; tpr: number }>;
    pr_curve?: Array<{ precision: number; recall: number }>;
    confidence_distribution?: Array<{ range: string; count: number }>;
    class_breakdown?: Array<{
      class_label: string;
      precision: number;
      recall: number;
      f1: number;
      support: number;
    }>;
    scatter_points?: Array<{ actual: number; predicted: number; residual: number }>;
    residual_distribution?: Array<{ bin: string; count: number }>;
    error_quantiles?: {
      median_error: number;
      p90_error: number;
      p95_error: number;
      max_error: number;
    };
  };
  explainability?: {
    ranked_features: Array<{
      feature: string;
      importance: number;
      perm_importance: number;
      perm_std: number;
    }>;
    shap_values: Array<{ feature: string; mean_shap: number }>;
    top_feature_name: string;
  };
  training_time: number;
  cv_score: number;
}

export interface TrainingJobStatus {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  logs: string[];
  recommendation?: {
    recommended_model_id: string;
    recommended_model_name: string;
    primary_metric: string;
    best_score: number;
    cv_score: number;
    training_time: number;
    overfitting_risk: boolean;
    overfitting_note: string;
    runner_up?: string;
    runner_up_comparison?: string;
    explanation: string;
    ranked_models: Array<{
      rank: number;
      id: string;
      name: string;
      primary_score: number;
      cv_score: number;
      training_time: number;
    }>;
  };
  clean_report?: {
    original_shape: number[];
    clean_shape: number[];
    cleaning_notes: string[];
  };
  preprocessing_report?: {
    active_features_count: number;
    numerical_features: string[];
    categorical_features: string[];
    transformed_features_count: number;
    steps_applied: string[];
    config: Record<string, any>;
  };
  feature_names?: string[];
  input_features?: string[];
  target_column?: string;
  problem_type?: ProblemType;
  trained_models: TrainedModel[];
  error?: string;
}

export interface SavedModel {
  registry_id: string;
  model_name: string;
  algorithm_id: string;
  problem_type: string;
  dataset_name: string;
  target_column: string;
  saved_at: string;
  file_size_kb: number;
  metrics: Record<string, any>;
  hyperparameters: Record<string, any>;
}
