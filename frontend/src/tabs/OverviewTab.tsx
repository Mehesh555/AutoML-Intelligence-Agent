import React from 'react';
import {
  Database,
  Layers,
  ShieldCheck,
  Target,
  Trophy,
  BrainCircuit,
  ArrowRight,
  AlertTriangle,
  Lightbulb,
  Cpu,
  BarChart2
} from 'lucide-react';
import { DatasetAnalysis, TrainingJobStatus } from '../types';

interface OverviewTabProps {
  analysis: DatasetAnalysis;
  jobStatus: TrainingJobStatus | null;
  onNavigateToTab: (tab: string) => void;
}

export const OverviewTab: React.FC<OverviewTabProps> = ({
  analysis,
  jobStatus,
  onNavigateToTab
}) => {
  const isTrained = jobStatus && jobStatus.status === 'completed';
  const bestRec = jobStatus?.recommendation;

  return (
    <div className="space-y-6">
      {/* Top Banner / Welcome */}
      <div className="relative overflow-hidden rounded-2xl border border-brand-500/20 bg-gradient-to-r from-navy-900 via-navy-850 to-brand-950/40 p-6 shadow-glass">
        <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2">
              <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-brand-500/20 text-brand-300 border border-brand-500/30">
                Dataset Overview & AI Assessment
              </span>
              <span className="text-xs text-slate-400">• {analysis.dataset_name}</span>
            </div>
            <h1 className="text-2xl font-extrabold text-white tracking-tight light:text-slate-900">
              AutoML Intelligence Analysis
            </h1>
            <p className="text-sm text-slate-300 max-w-2xl leading-relaxed light:text-slate-600">
              {analysis.ai_summary.dataset_description}
            </p>
          </div>

          <div className="flex items-center space-x-3 shrink-0">
            <button
              onClick={() => onNavigateToTab('training')}
              className="flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-brand-600 to-accent-violet hover:from-brand-500 hover:to-accent-purple text-white text-xs font-bold shadow-glow-indigo transition-all transform hover:-translate-y-0.5"
            >
              <span>{isTrained ? 'View Comparison' : 'Configure & Train'}</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* KPI Cards Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="glass-card rounded-xl p-4.5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider">Total Records</span>
            <Database className="w-4 h-4 text-brand-400" />
          </div>
          <p className="text-2xl font-black text-white light:text-slate-900">{analysis.rows.toLocaleString()}</p>
          <p className="text-[11px] text-slate-400">{analysis.memory_mb} MB memory footprint</p>
        </div>

        <div className="glass-card rounded-xl p-4.5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider">Dimensions</span>
            <Layers className="w-4 h-4 text-accent-violet" />
          </div>
          <p className="text-2xl font-black text-white light:text-slate-900">{analysis.columns_count}</p>
          <p className="text-[11px] text-slate-400">
            {analysis.numerical_columns.length} numeric • {analysis.categorical_columns.length} categorical
          </p>
        </div>

        <div className="glass-card rounded-xl p-4.5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider">Target & Problem</span>
            <Target className="w-4 h-4 text-accent-rose" />
          </div>
          <p className="text-lg font-black text-white truncate light:text-slate-900">{analysis.default_target}</p>
          <p className="text-[11px] font-semibold text-accent-violet uppercase tracking-wide">
            {analysis.default_problem_type} ({analysis.problem_details.subtype})
          </p>
        </div>

        <div className="glass-card rounded-xl p-4.5 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider">Data Quality</span>
            <ShieldCheck className="w-4 h-4 text-accent-emerald" />
          </div>
          <div className="flex items-baseline space-x-1">
            <p className="text-2xl font-black text-white light:text-slate-900">{analysis.data_quality_score}</p>
            <span className="text-xs text-slate-400">/100</span>
          </div>
          <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
            <div
              className={`h-full rounded-full ${
                analysis.data_quality_score > 80 ? 'bg-emerald-500' : analysis.data_quality_score > 60 ? 'bg-amber-500' : 'bg-rose-500'
              }`}
              style={{ width: `${analysis.data_quality_score}%` }}
            ></div>
          </div>
        </div>
      </div>

      {/* Best Model Banner (If Trained) */}
      {isTrained && bestRec && (
        <div className="glass-panel rounded-2xl p-6 border-l-4 border-l-brand-500 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2.5">
              <div className="p-2 rounded-xl bg-amber-500/20 text-amber-300 border border-amber-500/30">
                <Trophy className="w-5 h-5" />
              </div>
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-amber-400">
                  AutoML Winner Recommended
                </span>
                <h3 className="text-xl font-extrabold text-white light:text-slate-900">
                  {bestRec.recommended_model_name}
                </h3>
              </div>
            </div>

            <div className="text-right">
              <span className="text-[11px] text-slate-400 uppercase font-semibold">
                Validation {bestRec.primary_metric.toUpperCase()}
              </span>
              <p className="text-3xl font-black text-emerald-400">{bestRec.best_score}</p>
            </div>
          </div>

          <div className="p-3.5 rounded-xl bg-navy-900/80 border border-slate-800 text-xs text-slate-300 leading-relaxed light:bg-slate-100 light:text-slate-700">
            <p>{bestRec.explanation}</p>
          </div>

          <div className="flex items-center justify-between pt-2 border-t border-slate-800/80 text-xs">
            <div className="flex items-center space-x-4 text-slate-400">
              <span>CV Score: <strong className="text-white light:text-slate-900">{bestRec.cv_score}</strong></span>
              <span>Training Latency: <strong className="text-white light:text-slate-900">{bestRec.training_time}s</strong></span>
              {bestRec.runner_up && (
                <span>Runner-up: <strong className="text-slate-300">{bestRec.runner_up}</strong></span>
              )}
            </div>

            <button
              onClick={() => onNavigateToTab('comparison')}
              className="text-brand-400 hover:text-brand-300 font-semibold flex items-center space-x-1"
            >
              <span>Explore leaderboard</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Two Column Grid: AI Insights & Patterns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Important Patterns & Insights */}
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center space-x-2 text-brand-400">
            <BrainCircuit className="w-5 h-5" />
            <h3 className="font-bold text-white text-base light:text-slate-900">AI Pattern Detection</h3>
          </div>

          <div className="space-y-3">
            {analysis.ai_summary.important_patterns.map((pat, idx) => (
              <div key={idx} className="flex items-start space-x-3 text-xs text-slate-300 leading-relaxed">
                <span className="w-5 h-5 rounded-full bg-brand-500/20 text-brand-300 flex items-center justify-center shrink-0 font-bold text-[10px]">
                  {idx + 1}
                </span>
                <p>{pat}</p>
              </div>
            ))}
          </div>

          <div className="pt-3 border-t border-slate-800 space-y-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              Recommended ML Algorithms
            </span>
            <div className="flex flex-wrap gap-1.5">
              {analysis.ai_summary.recommended_algorithms.map((algo, i) => (
                <span
                  key={i}
                  className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-navy-900 border border-slate-700/80 text-slate-200 light:bg-slate-200 light:text-slate-800"
                >
                  {algo.split('(')[0].trim()}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Data Quality Audit */}
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center space-x-2 text-accent-violet">
            <AlertTriangle className="w-5 h-5" />
            <h3 className="font-bold text-white text-base light:text-slate-900">Data Quality & Hygiene Audit</h3>
          </div>

          <div className="space-y-2.5">
            {analysis.ai_summary.data_quality_issues.map((issue, idx) => (
              <div
                key={idx}
                className="flex items-start space-x-3 p-3 rounded-xl bg-navy-900/60 border border-slate-800/80 text-xs text-slate-300 light:bg-slate-100 light:text-slate-700"
              >
                <Lightbulb className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                <p>{issue}</p>
              </div>
            ))}
          </div>

          <div className="pt-3 border-t border-slate-800 space-y-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              Suggested Preprocessing Strategy
            </span>
            <ul className="space-y-1.5 text-xs text-slate-400">
              {analysis.ai_summary.recommended_preprocessing.slice(0, 3).map((prep, i) => (
                <li key={i} className="flex items-center space-x-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-accent-violet"></span>
                  <span>{prep}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
