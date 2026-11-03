import React, { useState } from 'react';
import {
  Trophy,
  ArrowUpDown,
  Download,
  Eye,
  CheckCircle2,
  Clock,
  Sparkles,
  BarChart3
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell
} from 'recharts';
import { TrainingJobStatus, TrainedModel, ProblemType } from '../types';

interface ComparisonTabProps {
  jobStatus: TrainingJobStatus | null;
  problemType: ProblemType;
  selectedModelId: string | null;
  onSelectModel: (id: string) => void;
  onNavigateToEvaluation: () => void;
}

export const ComparisonTab: React.FC<ComparisonTabProps> = ({
  jobStatus,
  problemType,
  selectedModelId,
  onSelectModel,
  onNavigateToEvaluation
}) => {
  const models = jobStatus?.trained_models || [];
  const recommendation = jobStatus?.recommendation;

  const defaultMetric = problemType === 'classification' ? 'f1_score' : 'r2_score';
  const [metricKey, setMetricKey] = useState<string>(defaultMetric);
  const [sortField, setSortField] = useState<string>(defaultMetric);
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  if (models.length === 0) {
    return (
      <div className="glass-panel rounded-2xl p-16 text-center space-y-4">
        <BarChart3 className="w-12 h-12 text-slate-600 mx-auto" />
        <h3 className="text-lg font-bold text-white">No Trained Models Available Yet</h3>
        <p className="text-xs text-slate-400 max-w-md mx-auto">
          Configure preprocessing and algorithms in Tab 4 (Model Training) and execute the AutoML pipeline to populate this leaderboard.
        </p>
      </div>
    );
  }

  // Handle sorting
  const sortedModels = [...models].sort((a, b) => {
    let aVal = a.metrics[sortField as keyof typeof a.metrics];
    let bVal = b.metrics[sortField as keyof typeof b.metrics];
    if (sortField === 'training_time') {
      aVal = a.training_time;
      bVal = b.training_time;
    } else if (sortField === 'cv_score') {
      aVal = a.cv_score;
      bVal = b.cv_score;
    }

    if (aVal === undefined || aVal === null) return 1;
    if (bVal === undefined || bVal === null) return -1;
    return sortAsc ? (aVal > bVal ? 1 : -1) : (aVal < bVal ? 1 : -1);
  });

  const toggleSort = (field: string) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(false);
    }
  };

  // Export CSV
  const handleExportCSV = () => {
    const headers = problemType === 'classification'
      ? ['Model', 'Accuracy', 'F1-Score', 'Precision', 'Recall', 'Balanced Accuracy', 'CV Score', 'Training Time']
      : ['Model', 'R2 Score', 'Adjusted R2', 'RMSE', 'MAE', 'CV Score', 'Training Time'];

    const rows = models.map((m) => {
      if (problemType === 'classification') {
        return [
          m.name,
          m.metrics.accuracy ?? '',
          m.metrics.f1_score ?? '',
          m.metrics.precision ?? '',
          m.metrics.recall ?? '',
          m.metrics.balanced_accuracy ?? '',
          m.cv_score,
          `${m.training_time}s`
        ];
      } else {
        return [
          m.name,
          m.metrics.r2_score ?? '',
          m.metrics.adjusted_r2 ?? '',
          m.metrics.rmse ?? '',
          m.metrics.mae ?? '',
          m.cv_score,
          `${m.training_time}s`
        ];
      }
    });

    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `AutoML_Leaderboard_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const chartData = models.map((m) => ({
    name: m.name,
    score: Number(m.metrics[metricKey as keyof typeof m.metrics]) || 0,
    isWinner: m.id === recommendation?.recommended_model_id
  })).sort((a, b) => (Number(b.score) || 0) - (Number(a.score) || 0));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            Model Performance Comparison Leaderboard
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Benchmark evaluated models against held-out validation data. Computed using exact statistical scoring.
          </p>
        </div>

        <button
          onClick={handleExportCSV}
          className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-navy-900 border border-slate-700 hover:border-brand-500 text-xs font-semibold text-slate-200 transition-all"
        >
          <Download className="w-4 h-4 text-brand-400" />
          <span>Export Leaderboard CSV</span>
        </button>
      </div>

      {/* Comparative Bar Chart Card */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h3 className="font-bold text-white text-sm light:text-slate-900">Benchmark Metric Comparison</h3>
            <p className="text-xs text-slate-400">Comparing validation score distribution across algorithms.</p>
          </div>

          <div className="flex items-center space-x-2">
            <span className="text-xs text-slate-400 font-semibold">Metric:</span>
            <select
              value={metricKey}
              onChange={(e) => setMetricKey(e.target.value)}
              className="px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-xs text-slate-200 focus:outline-none focus:border-brand-500"
            >
              {problemType === 'classification' ? (
                <>
                  <option value="f1_score">F1-Score (Weighted)</option>
                  <option value="accuracy">Accuracy</option>
                  <option value="balanced_accuracy">Balanced Accuracy</option>
                  <option value="precision">Precision</option>
                  <option value="recall">Recall</option>
                </>
              ) : (
                <>
                  <option value="r2_score">R² Score</option>
                  <option value="adjusted_r2">Adjusted R²</option>
                  <option value="rmse">RMSE</option>
                  <option value="mae">MAE</option>
                </>
              )}
            </select>
          </div>
        </div>

        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 25 }}>
              <XAxis
                dataKey="name"
                stroke="#64748B"
                fontSize={10}
                angle={-20}
                textAnchor="end"
                interval={0}
              />
              <YAxis stroke="#64748B" fontSize={10} />
              <Tooltip
                contentStyle={{ background: '#0B0F19', border: '1px solid #334155', borderRadius: '10px' }}
              />
              <Bar dataKey="score" radius={[6, 6, 0, 0]}>
                {chartData.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={entry.isWinner ? '#10B981' : '#6366F1'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="font-bold text-white text-sm light:text-slate-900">
            Interactive Model Performance Matrix
          </h3>
          <span className="text-xs text-slate-400">Click a row to inspect full diagnostics</span>
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-left text-xs whitespace-nowrap">
            <thead className="bg-navy-900/90 text-slate-300 border-b border-slate-800 font-semibold uppercase tracking-wider text-[10px]">
              <tr>
                <th className="p-3">Rank</th>
                <th className="p-3 cursor-pointer" onClick={() => toggleSort('name')}>
                  <div className="flex items-center space-x-1">
                    <span>Algorithm</span>
                    <ArrowUpDown className="w-3 h-3 text-slate-500" />
                  </div>
                </th>
                {problemType === 'classification' ? (
                  <>
                    <th className="p-3 cursor-pointer" onClick={() => toggleSort('f1_score')}>
                      <div className="flex items-center space-x-1">
                        <span>F1 Score</span>
                        <ArrowUpDown className="w-3 h-3 text-slate-500" />
                      </div>
                    </th>
                    <th className="p-3 cursor-pointer" onClick={() => toggleSort('accuracy')}>
                      <div className="flex items-center space-x-1">
                        <span>Accuracy</span>
                        <ArrowUpDown className="w-3 h-3 text-slate-500" />
                      </div>
                    </th>
                    <th className="p-3 cursor-pointer" onClick={() => toggleSort('balanced_accuracy')}>
                      <span>Bal Acc</span>
                    </th>
                  </>
                ) : (
                  <>
                    <th className="p-3 cursor-pointer" onClick={() => toggleSort('r2_score')}>
                      <div className="flex items-center space-x-1">
                        <span>R² Score</span>
                        <ArrowUpDown className="w-3 h-3 text-slate-500" />
                      </div>
                    </th>
                    <th className="p-3 cursor-pointer" onClick={() => toggleSort('rmse')}>
                      <div className="flex items-center space-x-1">
                        <span>RMSE</span>
                        <ArrowUpDown className="w-3 h-3 text-slate-500" />
                      </div>
                    </th>
                    <th className="p-3 cursor-pointer" onClick={() => toggleSort('mae')}>
                      <span>MAE</span>
                    </th>
                  </>
                )}
                <th className="p-3 cursor-pointer" onClick={() => toggleSort('cv_score')}>
                  <div className="flex items-center space-x-1">
                    <span>CV Score</span>
                    <ArrowUpDown className="w-3 h-3 text-slate-500" />
                  </div>
                </th>
                <th className="p-3 cursor-pointer" onClick={() => toggleSort('training_time')}>
                  <div className="flex items-center space-x-1">
                    <span>Latency</span>
                    <ArrowUpDown className="w-3 h-3 text-slate-500" />
                  </div>
                </th>
                <th className="p-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 font-mono text-[11px]">
              {sortedModels.map((m, idx) => {
                const isWinner = m.id === recommendation?.recommended_model_id;
                const isSelected = m.id === selectedModelId;
                return (
                  <tr
                    key={m.id}
                    onClick={() => onSelectModel(m.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-brand-600/20 border-l-4 border-l-brand-500'
                        : isWinner
                        ? 'bg-emerald-500/5 hover:bg-emerald-500/10'
                        : 'hover:bg-slate-800/40'
                    }`}
                  >
                    <td className="p-3 font-sans font-bold">
                      {isWinner ? (
                        <span className="flex items-center space-x-1 text-emerald-400">
                          <Trophy className="w-3.5 h-3.5" />
                          <span>#1</span>
                        </span>
                      ) : (
                        <span className="text-slate-500">#{idx + 1}</span>
                      )}
                    </td>
                    <td className="p-3 font-sans font-semibold text-white light:text-slate-900">
                      <div className="flex items-center space-x-2">
                        <span>{m.name}</span>
                        {isWinner && (
                          <span className="px-1.5 py-0.2 rounded text-[9px] bg-emerald-500/20 text-emerald-300 font-bold">
                            RECOMMENDED
                          </span>
                        )}
                      </div>
                    </td>
                    {problemType === 'classification' ? (
                      <>
                        <td className="p-3 font-bold text-brand-300">{m.metrics.f1_score ?? '-'}</td>
                        <td className="p-3 text-slate-300">{m.metrics.accuracy ?? '-'}</td>
                        <td className="p-3 text-slate-400">{m.metrics.balanced_accuracy ?? '-'}</td>
                      </>
                    ) : (
                      <>
                        <td className="p-3 font-bold text-brand-300">{m.metrics.r2_score ?? '-'}</td>
                        <td className="p-3 text-slate-300">{m.metrics.rmse ?? '-'}</td>
                        <td className="p-3 text-slate-400">{m.metrics.mae ?? '-'}</td>
                      </>
                    )}
                    <td className="p-3 text-slate-300">{m.cv_score}</td>
                    <td className="p-3 text-slate-400">{m.training_time}s</td>
                    <td className="p-3 text-right font-sans">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectModel(m.id);
                          onNavigateToEvaluation();
                        }}
                        className="px-2.5 py-1 rounded-lg bg-brand-600/20 hover:bg-brand-600 text-brand-300 hover:text-white text-[10px] font-semibold transition-all inline-flex items-center space-x-1"
                      >
                        <Eye className="w-3 h-3" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
