import React, { useState } from 'react';
import {
  FileText,
  Download,
  CheckCircle2,
  FileCode,
  FileSpreadsheet,
  Printer,
  Sparkles,
  ShieldAlert
} from 'lucide-react';
import { TrainingJobStatus, DatasetAnalysis } from '../types';
import { generateReport } from '../services/api';

interface ReportsTabProps {
  jobStatus: TrainingJobStatus | null;
  analysis: DatasetAnalysis;
  datasetName: string;
}

export const ReportsTab: React.FC<ReportsTabProps> = ({
  jobStatus,
  analysis,
  datasetName
}) => {
  const [format, setFormat] = useState<'pdf' | 'html'>('pdf');
  const [generating, setGenerating] = useState(false);
  const [downloadUrl, setDownloadUrl] = useState<string | null>(null);

  const isTrained = jobStatus && jobStatus.status === 'completed';

  const handleGenerateReport = async () => {
    if (!jobStatus) return;
    setGenerating(true);
    try {
      const res = await generateReport({
        job_id: jobStatus.job_id,
        format: format,
        dataset_name: datasetName,
        dq_score: analysis.data_quality_score
      });
      setDownloadUrl(res.download_url);
    } catch (err: any) {
      alert(err.message || 'Report generation failed');
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Automated Synthesis & Documentation
          </span>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            Executive Machine Learning Reports
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Generate and export publication-ready reports summarizing dataset hygiene, model evaluation benchmarks, and explainability findings.
          </p>
        </div>
      </div>

      {!isTrained ? (
        <div className="glass-panel rounded-2xl p-16 text-center space-y-4">
          <FileText className="w-12 h-12 text-slate-600 mx-auto" />
          <h3 className="text-lg font-bold text-white">AutoML Report Not Yet Available</h3>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            Please run the AutoML training pipeline first to synthesize evaluation metrics, validation curves, and model explanations.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Configuration Panel */}
          <div className="glass-panel rounded-2xl p-6 space-y-5 lg:col-span-1">
            <h3 className="font-bold text-white text-sm light:text-slate-900">Report Export Settings</h3>

            <div className="space-y-3">
              <label className="text-xs text-slate-300 font-semibold block">Choose Format</label>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => setFormat('pdf')}
                  className={`p-3 rounded-xl border flex flex-col items-center justify-center space-y-1.5 transition-all ${
                    format === 'pdf'
                      ? 'bg-brand-600/30 border-brand-500 text-white shadow-glow-indigo'
                      : 'bg-navy-900/60 border-slate-800 text-slate-400 hover:text-white'
                  }`}
                >
                  <FileText className="w-5 h-5 text-rose-400" />
                  <span className="font-bold">PDF Document</span>
                  <span className="text-[10px] opacity-70">Executive PDF</span>
                </button>

                <button
                  type="button"
                  onClick={() => setFormat('html')}
                  className={`p-3 rounded-xl border flex flex-col items-center justify-center space-y-1.5 transition-all ${
                    format === 'html'
                      ? 'bg-brand-600/30 border-brand-500 text-white shadow-glow-indigo'
                      : 'bg-navy-900/60 border-slate-800 text-slate-400 hover:text-white'
                  }`}
                >
                  <FileCode className="w-5 h-5 text-indigo-400" />
                  <span className="font-bold">HTML Web</span>
                  <span className="text-[10px] opacity-70">Interactive</span>
                </button>
              </div>
            </div>

            <button
              onClick={handleGenerateReport}
              disabled={generating}
              className="w-full px-5 py-2.5 rounded-xl bg-gradient-to-r from-brand-600 via-accent-violet to-accent-purple hover:opacity-90 text-white text-xs font-bold shadow-glow-indigo transition-all"
            >
              {generating ? 'Compiling Report...' : `Compile & Download ${format.toUpperCase()}`}
            </button>

            {downloadUrl && (
              <div className="p-4 rounded-xl bg-emerald-950/60 border border-emerald-500/40 text-emerald-300 text-xs space-y-2">
                <div className="flex items-center space-x-2">
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  <span className="font-bold">Report Ready!</span>
                </div>
                <a
                  href={downloadUrl}
                  download
                  className="block text-center py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold transition-colors"
                >
                  Download {format.toUpperCase()} File
                </a>
              </div>
            )}
          </div>

          {/* Report Summary / Live Preview Skeleton */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-2 space-y-5">
            <h3 className="font-bold text-white text-sm light:text-slate-900">Report Contents Breakdown</h3>

            <div className="space-y-3 text-xs">
              <div className="p-3.5 rounded-xl bg-navy-900/80 border border-slate-800 space-y-1">
                <span className="font-bold text-brand-300">1. Executive Summary & Quality Scoring</span>
                <p className="text-slate-400">
                  Comprehensive audit of {analysis.rows.toLocaleString()} instances, data quality score of {analysis.data_quality_score}/100, and identified ML objective.
                </p>
              </div>

              <div className="p-3.5 rounded-xl bg-navy-900/80 border border-slate-800 space-y-1">
                <span className="font-bold text-accent-violet">2. Scikit-Learn Preprocessing Architecture</span>
                <p className="text-slate-400">
                  Complete documentation of missing value imputation, categorical encoding, feature scaling, and data-leakage safeguards.
                </p>
              </div>

              <div className="p-3.5 rounded-xl bg-navy-900/80 border border-slate-800 space-y-1">
                <span className="font-bold text-emerald-400">3. AutoML Algorithm Benchmark Matrix</span>
                <p className="text-slate-400">
                  Detailed comparison across {jobStatus.trained_models.length} candidate models, highlighting the recommended winner ({jobStatus.recommendation?.recommended_model_name}).
                </p>
              </div>

              <div className="p-3.5 rounded-xl bg-navy-900/80 border border-slate-800 space-y-1">
                <span className="font-bold text-amber-300">4. Feature Leverage & Governance</span>
                <p className="text-slate-400">
                  Top driving variables identified through SHAP Shapley calculations and model-agnostic permutation tests.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
