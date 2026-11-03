import React, { useState } from 'react';
import {
  Cpu,
  Play,
  RotateCcw,
  Zap,
  CheckCircle,
  Clock,
  Terminal,
  XCircle,
  Sliders,
  ArrowRight,
  ShieldAlert,
  Info
} from 'lucide-react';
import { ModelCatalogItem, TrainingJobStatus, ProblemType } from '../types';

interface TrainingTabProps {
  catalog: ModelCatalogItem[];
  selectedModels: string[];
  onToggleModel: (id: string) => void;
  onSelectAllModels: () => void;
  onDeselectAllModels: () => void;
  optimizationMode: string;
  onChangeOptimizationMode: (mode: string) => void;
  cvFolds: number;
  onChangeCvFolds: (folds: number) => void;
  onStartTraining: () => void;
  onCancelTraining: () => void;
  jobStatus: TrainingJobStatus | null;
  problemType: ProblemType;
  onNavigateToComparison: () => void;
}

export const TrainingTab: React.FC<TrainingTabProps> = ({
  catalog,
  selectedModels,
  onToggleModel,
  onSelectAllModels,
  onDeselectAllModels,
  optimizationMode,
  onChangeOptimizationMode,
  cvFolds,
  onChangeCvFolds,
  onStartTraining,
  onCancelTraining,
  jobStatus,
  problemType,
  onNavigateToComparison
}) => {
  const isRunning = jobStatus?.status === 'running' || jobStatus?.status === 'queued';
  const isCompleted = jobStatus?.status === 'completed';
  const progress = jobStatus?.progress || 0;

  return (
    <div className="space-y-6">
      {/* Configuration Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            AutoML Model Training Studio
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select candidate algorithms, choose hyperparameter optimization depth, and initiate non-blocking background training.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          {isRunning ? (
            <button
              onClick={onCancelTraining}
              className="flex items-center space-x-2 px-4 py-2.5 rounded-xl bg-rose-600/30 border border-rose-500/50 hover:bg-rose-600 text-rose-200 hover:text-white text-xs font-bold transition-all"
            >
              <XCircle className="w-4 h-4" />
              <span>Cancel Job</span>
            </button>
          ) : (
            <button
              onClick={onStartTraining}
              disabled={selectedModels.length === 0}
              className={`flex items-center space-x-2 px-6 py-2.5 rounded-xl text-xs font-extrabold text-white shadow-glow-indigo transition-all transform hover:-translate-y-0.5 ${
                selectedModels.length === 0
                  ? 'bg-slate-800 opacity-50 cursor-not-allowed'
                  : 'bg-gradient-to-r from-brand-600 via-accent-violet to-accent-purple hover:opacity-95'
              }`}
            >
              <Play className="w-4 h-4 fill-current" />
              <span>Train {selectedModels.length} Selected Model{selectedModels.length !== 1 ? 's' : ''}</span>
            </button>
          )}

          {isCompleted && (
            <button
              onClick={onNavigateToComparison}
              className="flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition-all shadow-lg"
            >
              <span>View Leaderboard</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* Progress & Live Logs Panel (Shows when running or completed) */}
      {jobStatus && (
        <div className="glass-panel rounded-2xl p-6 border-l-4 border-l-brand-500 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <span className="p-2 rounded-xl bg-brand-500/20 text-brand-400">
                <Cpu className="w-5 h-5 animate-spin" />
              </span>
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  Execution State
                </span>
                <div className="flex items-center space-x-2">
                  <h3 className="font-extrabold text-white capitalize text-base light:text-slate-900">
                    Status: {jobStatus.status}
                  </h3>
                  <span className="text-xs text-brand-400 font-mono font-bold">{progress}%</span>
                </div>
              </div>
            </div>

            <div className="text-xs text-slate-400 font-mono">
              Job ID: {jobStatus.job_id.slice(0, 8)}...
            </div>
          </div>

          {/* Progress Bar */}
          <div className="w-full bg-navy-900 rounded-full h-2.5 overflow-hidden border border-slate-800">
            <div
              className="h-full bg-gradient-to-r from-brand-500 via-accent-violet to-emerald-400 rounded-full transition-all duration-300"
              style={{ width: `${progress}%` }}
            ></div>
          </div>

          {/* Live Terminal Log Stream */}
          <div className="space-y-1.5">
            <div className="flex items-center space-x-2 text-xs font-semibold text-slate-400">
              <Terminal className="w-3.5 h-3.5 text-brand-400" />
              <span>Real-time Training Output</span>
            </div>
            <div className="bg-navy-950 rounded-xl p-3.5 font-mono text-xs text-slate-300 max-h-48 overflow-y-auto space-y-1 border border-slate-800/80">
              {jobStatus.logs.map((logLine, idx) => (
                <div key={idx} className="leading-relaxed">
                  {logLine}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Hyperparameter Settings Card */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center space-x-2 text-brand-400">
            <Zap className="w-4 h-4" />
            <h3 className="font-bold text-white text-sm light:text-slate-900">Hyperparameter Optimization Mode</h3>
          </div>

          <div className="grid grid-cols-3 gap-2 text-xs">
            {[
              { id: 'fast', label: 'Fast Mode', desc: 'Pre-tuned defaults + CV (Instant)' },
              { id: 'balanced', label: 'Balanced', desc: 'Optuna 10 Trials (High accuracy)' },
              { id: 'thorough', label: 'Thorough', desc: 'Optuna 25 Trials (Production)' }
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => onChangeOptimizationMode(m.id)}
                className={`p-3 rounded-xl border text-left flex flex-col justify-between transition-all ${
                  optimizationMode === m.id
                    ? 'bg-brand-600/30 border-brand-500 text-white shadow-glow-indigo'
                    : 'bg-navy-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                <span className="font-bold">{m.label}</span>
                <span className="text-[10px] mt-1 opacity-80">{m.desc}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center space-x-2 text-accent-violet">
            <Sliders className="w-4 h-4" />
            <h3 className="font-bold text-white text-sm light:text-slate-900">Cross-Validation Folds</h3>
          </div>

          <div className="flex items-center space-x-3 text-xs">
            {[3, 5, 10].map((folds) => (
              <button
                key={folds}
                onClick={() => onChangeCvFolds(folds)}
                className={`flex-1 py-2.5 rounded-xl border font-bold transition-all ${
                  cvFolds === folds
                    ? 'bg-accent-violet/30 border-accent-violet text-white'
                    : 'bg-navy-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {folds}-Fold CV
              </button>
            ))}
          </div>
          <p className="text-[11px] text-slate-400">
            {problemType === 'classification' ? 'Stratified K-Fold' : 'K-Fold'} validation to prevent overfitting and verify model stability.
          </p>
        </div>
      </div>

      {/* Model Selection Catalog */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h3 className="font-bold text-white text-sm light:text-slate-900">
              Candidate Machine Learning Algorithms
            </h3>
            <p className="text-xs text-slate-400">
              {catalog.length} algorithms supported for {problemType.toUpperCase()}. Select individual models or benchmark all.
            </p>
          </div>

          <div className="flex items-center space-x-2">
            <button
              onClick={onSelectAllModels}
              className="px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-xs text-slate-300 hover:text-white hover:border-brand-500"
            >
              Select All
            </button>
            <button
              onClick={onDeselectAllModels}
              className="px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-xs text-slate-400 hover:text-white"
            >
              Deselect All
            </button>
          </div>
        </div>

        {/* Model Cards Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {catalog.map((m) => {
            const isSelected = selectedModels.includes(m.id);
            return (
              <div
                key={m.id}
                onClick={() => onToggleModel(m.id)}
                className={`p-4 rounded-xl border text-xs cursor-pointer transition-all flex flex-col justify-between space-y-3 ${
                  isSelected
                    ? 'bg-navy-900 border-brand-500/80 shadow-glow-indigo'
                    : 'bg-navy-950/60 border-slate-800/80 hover:border-slate-700 text-slate-400'
                }`}
              >
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="px-2 py-0.5 rounded text-[9px] font-bold uppercase tracking-wider bg-slate-800 text-slate-300">
                      {m.family}
                    </span>
                    <input
                      type="checkbox"
                      checked={isSelected}
                      onChange={() => {}}
                      className="w-4 h-4 rounded text-brand-600 bg-navy-950 border-slate-700"
                    />
                  </div>
                  <h4 className="font-bold text-white text-sm light:text-slate-900">{m.name}</h4>
                  <p className="text-slate-400 text-[11px] leading-relaxed">{m.description}</p>
                </div>

                <div className="pt-2 border-t border-slate-800/60 flex items-center justify-between text-[10px]">
                  <span className="text-emerald-400 font-medium truncate">{m.pros}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
