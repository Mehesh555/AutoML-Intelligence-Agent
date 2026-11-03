import {
  SampleDataset,
  DatasetAnalysis,
  ModelCatalogItem,
  TrainingJobStatus,
  SavedModel,
  PreprocessingConfigState,
  ProblemType
} from '../types';

const API_BASE = '/api';

export async function getSampleDatasets(): Promise<SampleDataset[]> {
  const res = await fetch(`${API_BASE}/datasets/samples`);
  if (!res.ok) throw new Error('Failed to fetch sample datasets');
  const data = await res.json();
  return data.samples;
}

export async function loadSampleDataset(sampleId: string): Promise<{ dataset_id: string; dataset_name: string; analysis: DatasetAnalysis }> {
  const res = await fetch(`${API_BASE}/datasets/load-sample/${sampleId}`, { method: 'POST' });
  if (!res.ok) throw new Error('Failed to load sample dataset');
  return res.json();
}

export async function uploadDataset(file: File): Promise<{ dataset_id: string; dataset_name: string; analysis: DatasetAnalysis }> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/datasets/upload`, {
    method: 'POST',
    body: formData
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
    throw new Error(err.detail || 'Failed to upload dataset');
  }
  return res.json();
}

export async function getDatasetPreview(datasetId: string, limit = 50, offset = 0) {
  const res = await fetch(`${API_BASE}/datasets/${datasetId}/preview?limit=${limit}&offset=${offset}`);
  if (!res.ok) throw new Error('Failed to fetch preview');
  return res.json();
}

export async function getDatasetAnalysis(datasetId: string): Promise<DatasetAnalysis> {
  const res = await fetch(`${API_BASE}/datasets/${datasetId}/analysis`);
  if (!res.ok) throw new Error('Failed to fetch analysis');
  return res.json();
}

export async function updateTargetSelection(
  datasetId: string,
  targetColumn: string,
  problemTypeOverride?: string
) {
  const formData = new FormData();
  formData.append('target_column', targetColumn);
  if (problemTypeOverride) {
    formData.append('problem_type_override', problemTypeOverride);
  }
  const res = await fetch(`${API_BASE}/datasets/${datasetId}/target`, {
    method: 'POST',
    body: formData
  });
  if (!res.ok) throw new Error('Failed to update target');
  return res.json();
}

export async function getModelCatalog(
  problemType: ProblemType,
  nSamples: number,
  nFeatures: number,
  isImbalanced: boolean
): Promise<ModelCatalogItem[]> {
  const res = await fetch(
    `${API_BASE}/models/catalog?problem_type=${problemType}&n_samples=${nSamples}&n_features=${nFeatures}&is_imbalanced=${isImbalanced}`
  );
  if (!res.ok) throw new Error('Failed to fetch algorithm catalog');
  const data = await res.json();
  return data.models;
}

export async function startAutoMLTraining(payload: {
  dataset_id: string;
  target_column: string;
  problem_type: string;
  selected_models: string[];
  optimization_mode: string;
  cv_folds: number;
  config: PreprocessingConfigState;
}): Promise<{ job_id: string; status: string }> {
  const body = {
    dataset_id: payload.dataset_id,
    target_column: payload.target_column,
    problem_type: payload.problem_type,
    selected_models: payload.selected_models,
    optimization_mode: payload.optimization_mode,
    cv_folds: payload.cv_folds,
    numerical_imputer: payload.config.numerical_imputer,
    categorical_imputer: payload.config.categorical_imputer,
    categorical_encoder: payload.config.categorical_encoder,
    scaler: payload.config.scaler,
    outlier_strategy: payload.config.outlier_strategy,
    handle_imbalance: payload.config.handle_imbalance,
    excluded_features: payload.config.excluded_features
  };

  const res = await fetch(`${API_BASE}/models/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Failed to start training' }));
    throw new Error(err.detail || 'Training trigger failed');
  }
  return res.json();
}

export async function getTrainingJobStatus(jobId: string): Promise<TrainingJobStatus> {
  const res = await fetch(`${API_BASE}/models/training/${jobId}/status`);
  if (!res.ok) throw new Error('Failed to query job status');
  return res.json();
}

export async function cancelTrainingJob(jobId: string) {
  const res = await fetch(`${API_BASE}/models/training/${jobId}/cancel`, { method: 'POST' });
  return res.json();
}

export async function runSinglePrediction(jobId: string, modelId: string, featureValues: Record<string, any>) {
  const res = await fetch(`${API_BASE}/models/predict/single`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      job_id: jobId,
      model_id: modelId,
      feature_values: featureValues
    })
  });
  if (!res.ok) throw new Error('Inference error');
  return res.json();
}

export async function runBatchPrediction(jobId: string, modelId: string, file: File) {
  const formData = new FormData();
  formData.append('job_id', jobId);
  formData.append('model_id', modelId);
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/models/predict/batch`, {
    method: 'POST',
    body: formData
  });
  if (!res.ok) throw new Error('Batch inference failed');
  return res.json();
}

export async function getSavedRegistryModels(): Promise<SavedModel[]> {
  const res = await fetch(`${API_BASE}/registry/models`);
  if (!res.ok) throw new Error('Failed to fetch registry models');
  const data = await res.json();
  return data.models;
}

export async function saveModelToRegistry(payload: {
  job_id: string;
  model_id: string;
  custom_name?: string;
  dataset_name: string;
}) {
  const res = await fetch(`${API_BASE}/registry/save`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error('Failed to save model to registry');
  return res.json();
}

export async function deleteModelFromRegistry(registryId: string) {
  const res = await fetch(`${API_BASE}/registry/${registryId}`, { method: 'DELETE' });
  return res.json();
}

export async function generateReport(payload: {
  job_id: string;
  format: 'pdf' | 'html';
  dataset_name: string;
  dq_score: number;
}) {
  const res = await fetch(`${API_BASE}/reports/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error('Failed to generate report');
  return res.json();
}
