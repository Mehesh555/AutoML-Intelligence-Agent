import React, { useState, useEffect } from 'react';
import {
  Navbar
} from './components/Navbar';
import { Sidebar } from './components/Sidebar';
import { OverviewTab } from './tabs/OverviewTab';
import { ExplorerTab } from './tabs/ExplorerTab';
import { PreprocessingTab } from './tabs/PreprocessingTab';
import { TrainingTab } from './tabs/TrainingTab';
import { ComparisonTab } from './tabs/ComparisonTab';
import { EvaluationTab } from './tabs/EvaluationTab';
import { ExplainabilityTab } from './tabs/ExplainabilityTab';
import { PredictionTab } from './tabs/PredictionTab';
import { RegistryTab } from './tabs/RegistryTab';
import { ReportsTab } from './tabs/ReportsTab';
import {
  DatasetAnalysis,
  SampleDataset,
  ModelCatalogItem,
  TrainingJobStatus,
  PreprocessingConfigState,
  ProblemType
} from './types';
import {
  getSampleDatasets,
  loadSampleDataset,
  uploadDataset,
  getModelCatalog,
  startAutoMLTraining,
  getTrainingJobStatus,
  cancelTrainingJob
} from './services/api';
import { Upload, X, FileSpreadsheet, AlertCircle } from 'lucide-react';

export const App: React.FC = () => {
  const [darkMode, setDarkMode] = useState(true);
  const [activeTab, setActiveTab] = useState('overview');

  // Datasets state
  const [sampleDatasets, setSampleDatasets] = useState<SampleDataset[]>([]);
  const [datasetId, setDatasetId] = useState<string>('');
  const [datasetName, setDatasetName] = useState<string>('');
  const [analysis, setAnalysis] = useState<DatasetAnalysis | null>(null);

  // Model catalog & training config
  const [catalog, setCatalog] = useState<ModelCatalogItem[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [optimizationMode, setOptimizationMode] = useState<string>('fast');
  const [cvFolds, setCvFolds] = useState<number>(5);
  const [preprocessingConfig, setPreprocessingConfig] = useState<PreprocessingConfigState>({
    numerical_imputer: 'median',
    categorical_imputer: 'most_frequent',
    categorical_encoder: 'onehot',
    scaler: 'standard',
    outlier_strategy: 'cap',
    handle_imbalance: true,
    excluded_features: []
  });

  // Training job state
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<TrainingJobStatus | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);

  // Upload modal
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadError, setUploadError] = useState('');

  // Initial load: Fetch samples and auto-load the first sample
  useEffect(() => {
    async function init() {
      try {
        const samples = await getSampleDatasets();
        setSampleDatasets(samples);
        if (samples.length > 0) {
          handleSelectSample(samples[0].id);
        }
      } catch (err) {
        console.error('Failed to initialize sample benchmarks:', err);
      }
    }
    init();
  }, []);

  // Update theme class on HTML element
  useEffect(() => {
    if (darkMode) {
      document.documentElement.classList.add('dark');
      document.documentElement.classList.remove('light');
    } else {
      document.documentElement.classList.remove('dark');
      document.documentElement.classList.add('light');
    }
  }, [darkMode]);

  // When analysis changes, fetch algorithm catalog tailored to problem type & sample size
  useEffect(() => {
    if (!analysis) return;
    async function loadCatalog() {
      try {
        const models = await getModelCatalog(
          analysis.default_problem_type,
          analysis.rows,
          analysis.columns_count,
          analysis.problem_details.is_imbalanced
        );
        setCatalog(models);
        // Select recommended models by default
        const initialSelected = models.filter((m) => m.recommended).map((m) => m.id);
        setSelectedModels(initialSelected);
      } catch (err) {
        console.error(err);
      }
    }
    loadCatalog();
  }, [analysis]);

  // Polling for training status
  useEffect(() => {
    if (!activeJobId) return;

    const interval = setInterval(async () => {
      try {
        const status = await getTrainingJobStatus(activeJobId);
        setJobStatus(status);

        if (status.status === 'completed' || status.status === 'failed' || status.status === 'cancelled') {
          clearInterval(interval);
          if (status.status === 'completed' && status.recommendation?.recommended_model_id) {
            setSelectedModelId(status.recommendation.recommended_model_id);
          }
        }
      } catch (err) {
        console.error(err);
      }
    }, 1000);

    return () => clearInterval(interval);
  }, [activeJobId]);

  // Handlers
  const handleSelectSample = async (sampleId: string) => {
    try {
      const res = await loadSampleDataset(sampleId);
      setDatasetId(res.dataset_id);
      setDatasetName(res.dataset_name);
      setAnalysis(res.analysis);
      setJobStatus(null);
      setActiveJobId(null);
      setSelectedModelId(null);
    } catch (err) {
      console.error(err);
    }
  };

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    setUploadLoading(true);
    setUploadError('');
    try {
      const res = await uploadDataset(uploadFile);
      setDatasetId(res.dataset_id);
      setDatasetName(res.dataset_name);
      setAnalysis(res.analysis);
      setJobStatus(null);
      setActiveJobId(null);
      setSelectedModelId(null);
      setUploadModalOpen(false);
      setUploadFile(null);
      setActiveTab('overview');
    } catch (err: any) {
      setUploadError(err.message || 'Upload failed');
    } finally {
      setUploadLoading(false);
    }
  };

  const handleToggleModel = (id: string) => {
    if (selectedModels.includes(id)) {
      setSelectedModels(selectedModels.filter((m) => m !== id));
    } else {
      setSelectedModels([...selectedModels, id]);
    }
  };

  const handleStartTraining = async () => {
    if (!analysis || selectedModels.length === 0) return;
    try {
      const res = await startAutoMLTraining({
        dataset_id: datasetId,
        target_column: analysis.default_target,
        problem_type: analysis.default_problem_type,
        selected_models: selectedModels,
        optimization_mode: optimizationMode,
        cv_folds: cvFolds,
        config: preprocessingConfig
      });
      setActiveJobId(res.job_id);
      setActiveTab('training');
    } catch (err: any) {
      alert(err.message || 'Failed to start training');
    }
  };

  const handleCancelTraining = async () => {
    if (!activeJobId) return;
    try {
      await cancelTrainingJob(activeJobId);
    } catch (err) {
      console.error(err);
    }
  };

  const isTraining = jobStatus?.status === 'running' || jobStatus?.status === 'queued';
  const isTrained = jobStatus?.status === 'completed';

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col light:bg-slate-50 light:text-slate-900 transition-colors">
      {/* Top Navbar */}
      <Navbar
        analysis={analysis}
        datasetName={datasetName}
        sampleDatasets={sampleDatasets}
        onSelectSample={handleSelectSample}
        onUploadClick={() => setUploadModalOpen(true)}
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode(!darkMode)}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onStartTrainClick={handleStartTraining}
        isTraining={isTraining}
      />

      {/* Main Body */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left Sidebar */}
        <Sidebar
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          isTrained={isTrained}
          isTraining={isTraining}
        />

        {/* Dynamic Center Stage Content */}
        <main className="flex-1 overflow-y-auto p-6 lg:p-8 max-w-7xl mx-auto w-full">
          {analysis ? (
            <>
              {activeTab === 'overview' && (
                <OverviewTab
                  analysis={analysis}
                  jobStatus={jobStatus}
                  onNavigateToTab={setActiveTab}
                />
              )}
              {activeTab === 'explorer' && (
                <ExplorerTab analysis={analysis} datasetId={datasetId} />
              )}
              {activeTab === 'preprocessing' && (
                <PreprocessingTab
                  analysis={analysis}
                  config={preprocessingConfig}
                  onChangeConfig={setPreprocessingConfig}
                  onNavigateToTraining={() => setActiveTab('training')}
                />
              )}
              {activeTab === 'training' && (
                <TrainingTab
                  catalog={catalog}
                  selectedModels={selectedModels}
                  onToggleModel={handleToggleModel}
                  onSelectAllModels={() => setSelectedModels(catalog.map((m) => m.id))}
                  onDeselectAllModels={() => setSelectedModels([])}
                  optimizationMode={optimizationMode}
                  onChangeOptimizationMode={setOptimizationMode}
                  cvFolds={cvFolds}
                  onChangeCvFolds={setCvFolds}
                  onStartTraining={handleStartTraining}
                  onCancelTraining={handleCancelTraining}
                  jobStatus={jobStatus}
                  problemType={analysis.default_problem_type}
                  onNavigateToComparison={() => setActiveTab('comparison')}
                />
              )}
              {activeTab === 'comparison' && (
                <ComparisonTab
                  jobStatus={jobStatus}
                  problemType={analysis.default_problem_type}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                  onNavigateToEvaluation={() => setActiveTab('evaluation')}
                />
              )}
              {activeTab === 'evaluation' && (
                <EvaluationTab
                  jobStatus={jobStatus}
                  problemType={analysis.default_problem_type}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              )}
              {activeTab === 'explainability' && (
                <ExplainabilityTab
                  jobStatus={jobStatus}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              )}
              {activeTab === 'prediction' && (
                <PredictionTab
                  jobStatus={jobStatus}
                  analysis={analysis}
                  problemType={analysis.default_problem_type}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                />
              )}
              {activeTab === 'registry' && (
                <RegistryTab jobStatus={jobStatus} datasetName={datasetName} />
              )}
              {activeTab === 'reports' && (
                <ReportsTab
                  jobStatus={jobStatus}
                  analysis={analysis}
                  datasetName={datasetName}
                />
              )}
            </>
          ) : (
            <div className="py-24 text-center space-y-3">
              <div className="w-10 h-10 border-4 border-brand-500 border-t-transparent rounded-full animate-spin mx-auto"></div>
              <p className="text-sm text-slate-400">Loading benchmark dataset & analysis...</p>
            </div>
          )}
        </main>
      </div>

      {/* Upload Dataset Modal */}
      {uploadModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-navy-950/80 backdrop-blur-md">
          <div className="w-full max-w-md rounded-2xl bg-navy-900 border border-slate-700 shadow-2xl p-6 space-y-5 light:bg-white light:border-slate-300">
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <Upload className="w-5 h-5 text-brand-400" />
                <h3 className="font-extrabold text-white text-base light:text-slate-900">Upload Dataset</h3>
              </div>
              <button
                onClick={() => setUploadModalOpen(false)}
                className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleUploadSubmit} className="space-y-4">
              <div className="border-2 border-dashed border-slate-700 rounded-xl p-8 text-center space-y-2">
                <FileSpreadsheet className="w-10 h-10 text-brand-400 mx-auto" />
                <div className="space-y-1">
                  <label className="cursor-pointer text-xs font-bold text-brand-400 hover:text-brand-300">
                    <span>Click to browse file</span>
                    <input
                      type="file"
                      accept=".csv,.xlsx,.xls,.json"
                      className="hidden"
                      onChange={(e) => {
                        if (e.target.files?.[0]) setUploadFile(e.target.files[0]);
                      }}
                    />
                  </label>
                  <p className="text-[11px] text-slate-400">Supports CSV, Excel (.xlsx, .xls), JSON</p>
                </div>
                {uploadFile && (
                  <div className="inline-block px-3 py-1 rounded bg-navy-950 text-xs font-mono text-slate-300 border border-slate-800">
                    {uploadFile.name} ({(uploadFile.size / 1024).toFixed(1)} KB)
                  </div>
                )}
              </div>

              {uploadError && (
                <div className="p-3 rounded-xl bg-rose-950/60 border border-rose-500/40 text-rose-300 text-xs flex items-center space-x-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{uploadError}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={!uploadFile || uploadLoading}
                className="w-full py-2.5 rounded-xl bg-gradient-to-r from-brand-600 to-accent-violet hover:opacity-90 disabled:opacity-40 text-white font-bold text-xs shadow-glow-indigo transition-all"
              >
                {uploadLoading ? 'Uploading & Analyzing...' : 'Upload & Analyze Dataset'}
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};
