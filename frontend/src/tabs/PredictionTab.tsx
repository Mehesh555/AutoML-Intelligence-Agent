import React, { useState } from 'react';
import {
  Send,
  Upload,
  Sparkles,
  Download,
  CheckCircle2,
  AlertCircle,
  FileSpreadsheet,
  Zap
} from 'lucide-react';
import { TrainingJobStatus, DatasetAnalysis, ProblemType } from '../types';
import { runSinglePrediction, runBatchPrediction } from '../services/api';

interface PredictionTabProps {
  jobStatus: TrainingJobStatus | null;
  analysis: DatasetAnalysis;
  problemType: ProblemType;
  selectedModelId: string | null;
  onSelectModel: (id: string) => void;
}

export const PredictionTab: React.FC<PredictionTabProps> = ({
  jobStatus,
  analysis,
  problemType,
  selectedModelId,
  onSelectModel
}) => {
  const models = jobStatus?.trained_models || [];
  const currentModel = models.find((m) => m.id === selectedModelId) || models[0];

  const [activeSubTab, setActiveSubTab] = useState<'single' | 'batch'>('single');
  const [featureInputs, setFeatureInputs] = useState<Record<string, any>>({});
  const [predictionResult, setPredictionResult] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  // Batch states
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchResult, setBatchResult] = useState<any | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);

  if (!currentModel || !jobStatus) {
    return (
      <div className="glass-panel rounded-2xl p-16 text-center space-y-4">
        <Send className="w-12 h-12 text-slate-600 mx-auto" />
        <h3 className="text-lg font-bold text-white">Prediction Engine Not Ready</h3>
        <p className="text-xs text-slate-400 max-w-md mx-auto">
          Train at least one model in Tab 4 to enable real-time and batch predictions.
        </p>
      </div>
    );
  }

  const activeFeatures = (jobStatus.input_features || []).filter(
    (f) => f !== analysis.default_target
  );

  // Autofill sample values from dataset profile
  const handleAutofill = () => {
    const sampleValues: Record<string, any> = {};
    activeFeatures.forEach((feat) => {
      const colProf = analysis.column_profiles.find((c) => c.name === feat);
      if (colProf) {
        if (colProf.sample_values && colProf.sample_values.length > 0) {
          const raw = colProf.sample_values[0];
          sampleValues[feat] = colProf.category === 'numeric' ? Number(raw) || 0 : raw;
        } else if (colProf.stats) {
          sampleValues[feat] = colProf.stats.median;
        }
      }
    });
    setFeatureInputs(sampleValues);
  };

  const handleSinglePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await runSinglePrediction(jobStatus.job_id, currentModel.id, featureInputs);
      setPredictionResult(res);
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to generate prediction');
    } finally {
      setLoading(false);
    }
  };

  const handleBatchPredict = async () => {
    if (!batchFile) return;
    setBatchLoading(true);
    setErrorMsg('');
    try {
      const res = await runBatchPrediction(jobStatus.job_id, currentModel.id, batchFile);
      setBatchResult(res);
    } catch (err: any) {
      setErrorMsg(err.message || 'Batch prediction failed');
    } finally {
      setBatchLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Real-time Inference & Scoring
          </span>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            AutoML Prediction Studio
          </h2>
        </div>

        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2">
            <span className="text-xs text-slate-400">Model:</span>
            <select
              value={currentModel.id}
              onChange={(e) => onSelectModel(e.target.value)}
              className="px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white focus:outline-none focus:border-brand-500"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Subtab Toggle */}
      <div className="flex space-x-2">
        <button
          onClick={() => setActiveSubTab('single')}
          className={`px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeSubTab === 'single'
              ? 'bg-brand-600 text-white shadow-glow-indigo'
              : 'text-slate-400 hover:text-white hover:bg-navy-900'
          }`}
        >
          Single Record Inference
        </button>
        <button
          onClick={() => setActiveSubTab('batch')}
          className={`px-4 py-2 rounded-xl text-xs font-bold transition-all ${
            activeSubTab === 'batch'
              ? 'bg-brand-600 text-white shadow-glow-indigo'
              : 'text-slate-400 hover:text-white hover:bg-navy-900'
          }`}
        >
          Batch CSV Prediction
        </button>
      </div>

      {/* Single Record Inference */}
      {activeSubTab === 'single' && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Input Form */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-2 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="font-bold text-white text-sm light:text-slate-900">Input Feature Dimensions</h3>
                <p className="text-xs text-slate-400">Values are automatically routed through the fitted preprocessor pipeline.</p>
              </div>

              <button
                type="button"
                onClick={handleAutofill}
                className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-brand-600/20 hover:bg-brand-600 text-brand-300 hover:text-white text-xs font-semibold transition-all"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Autofill Sample</span>
              </button>
            </div>

            <form onSubmit={handleSinglePredict} className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                {activeFeatures.map((feat) => {
                  const colProf = analysis.column_profiles.find((c) => c.name === feat);
                  const isCat = colProf?.category === 'categorical' || colProf?.category === 'boolean';
                  return (
                    <div key={feat} className="space-y-1 text-xs">
                      <label className="text-slate-300 font-semibold block truncate" title={feat}>
                        {feat}
                      </label>
                      {isCat && colProf?.top_categories && colProf.top_categories.length > 0 ? (
                        <select
                          value={featureInputs[feat] ?? ''}
                          onChange={(e) => setFeatureInputs({ ...featureInputs, [feat]: e.target.value })}
                          className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500"
                        >
                          <option value="">Select...</option>
                          {colProf.top_categories.map((c) => (
                            <option key={c.label} value={c.label}>
                              {c.label}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type={colProf?.category === 'numeric' ? 'number' : 'text'}
                          step="any"
                          placeholder={colProf?.sample_values?.[0] || 'Enter value...'}
                          value={featureInputs[feat] ?? ''}
                          onChange={(e) =>
                            setFeatureInputs({
                              ...featureInputs,
                              [feat]: colProf?.category === 'numeric' ? Number(e.target.value) : e.target.value
                            })
                          }
                          className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 font-mono"
                        />
                      )}
                    </div>
                  );
                })}
              </div>

              {errorMsg && (
                <div className="p-3 rounded-xl bg-rose-950/60 border border-rose-500/40 text-rose-300 text-xs flex items-center space-x-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{errorMsg}</span>
                </div>
              )}

              <div className="pt-2">
                <button
                  type="submit"
                  disabled={loading}
                  className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-gradient-to-r from-brand-600 to-accent-violet hover:from-brand-500 hover:to-accent-purple text-white text-xs font-bold shadow-glow-indigo transition-all"
                >
                  {loading ? 'Evaluating...' : 'Run Single Prediction'}
                </button>
              </div>
            </form>
          </div>

          {/* Prediction Output Card */}
          <div className="glass-panel rounded-2xl p-6 space-y-4 lg:col-span-1">
            <h3 className="font-bold text-white text-sm light:text-slate-900">Prediction Output</h3>

            {predictionResult ? (
              <div className="space-y-4">
                <div className="p-5 rounded-xl bg-navy-900/90 border border-brand-500/30 text-center space-y-1">
                  <span className="text-[10px] uppercase font-bold text-slate-400">Predicted Result</span>
                  <p className="text-3xl font-black text-white bg-gradient-to-r from-brand-300 via-white to-accent-purple bg-clip-text text-transparent">
                    {String(predictionResult.prediction)}
                  </p>
                  {predictionResult.confidence_percentage && (
                    <span className="inline-block mt-1 px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/20 text-emerald-300">
                      {predictionResult.confidence_percentage}% Confidence
                    </span>
                  )}
                </div>

                {/* Class Probabilities (for classification) */}
                {predictionResult.probabilities && (
                  <div className="space-y-2.5">
                    <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                      Class Probabilities
                    </span>
                    <div className="space-y-2">
                      {Object.entries(predictionResult.probabilities).map(([cls, prob]: [string, any]) => {
                        const pct = Math.round(prob * 100);
                        return (
                          <div key={cls} className="space-y-1 text-xs">
                            <div className="flex justify-between text-slate-300">
                              <span className="font-semibold">{cls}</span>
                              <span className="font-mono text-brand-300">{pct}%</span>
                            </div>
                            <div className="w-full bg-navy-900 rounded-full h-1.5 overflow-hidden">
                              <div
                                className="bg-brand-500 h-full rounded-full transition-all duration-300"
                                style={{ width: `${pct}%` }}
                              ></div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="py-16 text-center text-xs text-slate-500 space-y-2">
                <Zap className="w-8 h-8 text-slate-700 mx-auto" />
                <p>Fill out the form and submit to view instant machine learning inference.</p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Batch CSV Prediction */}
      {activeSubTab === 'batch' && (
        <div className="glass-panel rounded-2xl p-6 space-y-6">
          <div>
            <h3 className="font-bold text-white text-sm light:text-slate-900">Batch Inference Pipeline</h3>
            <p className="text-xs text-slate-400">
              Upload an unlabeled or evaluation CSV file. The application will append predictions and class probabilities for every record.
            </p>
          </div>

          <div className="border-2 border-dashed border-slate-700 rounded-2xl p-8 text-center space-y-3">
            <FileSpreadsheet className="w-10 h-10 text-brand-400 mx-auto" />
            <div className="space-y-1">
              <label className="cursor-pointer text-xs font-bold text-brand-400 hover:text-brand-300">
                <span>Click to browse CSV file</span>
                <input
                  type="file"
                  accept=".csv"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files?.[0]) setBatchFile(e.target.files[0]);
                  }}
                />
              </label>
              <p className="text-[11px] text-slate-500">Supports standard CSV with matching column names</p>
            </div>
            {batchFile && (
              <div className="inline-block px-3 py-1 rounded-lg bg-navy-900 text-xs font-mono text-slate-200 border border-slate-700">
                Selected: {batchFile.name} ({(batchFile.size / 1024).toFixed(1)} KB)
              </div>
            )}
          </div>

          {batchFile && (
            <button
              onClick={handleBatchPredict}
              disabled={batchLoading}
              className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-brand-600 to-accent-violet hover:opacity-90 text-white text-xs font-bold shadow-glow-indigo transition-all"
            >
              {batchLoading ? 'Generating Batch Predictions...' : 'Execute Batch Inference'}
            </button>
          )}

          {/* Batch Result Table Preview */}
          {batchResult && (
            <div className="space-y-4 pt-4 border-t border-slate-800">
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-bold text-white text-sm">Batch Output Preview</h4>
                  <p className="text-xs text-slate-400">Processed {batchResult.total_records} records.</p>
                </div>

                <a
                  href={`/api/reports/download/${batchResult.download_filename}`}
                  download
                  className="flex items-center space-x-1.5 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition-all shadow-lg"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Predictions CSV</span>
                </a>
              </div>

              <div className="overflow-x-auto rounded-xl border border-slate-800 max-h-64">
                <table className="w-full text-left text-xs whitespace-nowrap font-mono">
                  <thead className="bg-navy-900 text-slate-300 uppercase text-[10px] sticky top-0">
                    <tr>
                      {Object.keys(batchResult.sample_preview[0] || {}).map((k) => (
                        <th key={k} className="p-2.5">
                          {k}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {batchResult.sample_preview.map((row: any, i: number) => (
                      <tr key={i} className="hover:bg-slate-800/40">
                        {Object.values(row).map((v: any, j: number) => (
                          <td key={j} className="p-2.5 text-slate-200">
                            {String(v)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
