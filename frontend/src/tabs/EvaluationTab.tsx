import React from 'react';
import {
  CheckCircle2,
  LineChart as LineChartIcon,
  HelpCircle,
  TrendingUp,
  Sliders,
  BarChart2,
  Zap,
  Target
} from 'lucide-react';
import {
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  BarChart,
  Bar,
  Cell
} from 'recharts';
import { TrainingJobStatus, ProblemType } from '../types';

interface EvaluationTabProps {
  jobStatus: TrainingJobStatus | null;
  problemType: ProblemType;
  selectedModelId: string | null;
  onSelectModel: (id: string) => void;
}

export const EvaluationTab: React.FC<EvaluationTabProps> = ({
  jobStatus,
  problemType,
  selectedModelId,
  onSelectModel
}) => {
  const models = jobStatus?.trained_models || [];
  const currentModel = models.find((m) => m.id === selectedModelId) || models[0];

  if (!currentModel) {
    return (
      <div className="glass-panel rounded-2xl p-16 text-center space-y-4">
        <CheckCircle2 className="w-12 h-12 text-slate-600 mx-auto" />
        <h3 className="text-lg font-bold text-white">No Evaluation Diagnostics Available</h3>
        <p className="text-xs text-slate-400 max-w-md mx-auto">
          Execute an AutoML training job to generate confusion matrices, ROC curves, and residual plots.
        </p>
      </div>
    );
  }

  const metrics = currentModel.metrics;

  return (
    <div className="space-y-6">
      {/* Top Model Selector Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Model Evaluation & Diagnostics
          </span>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            {currentModel.name}
          </h2>
        </div>

        <div className="flex items-center space-x-2">
          <span className="text-xs text-slate-400">Inspect Model:</span>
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

      {/* Metrics Highlights Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {problemType === 'classification' ? (
          <>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">Weighted F1-Score</span>
              <p className="text-2xl font-black text-brand-400 mt-1">{metrics.f1_score ?? '-'}</p>
              <p className="text-[10px] text-slate-400 mt-0.5">Macro: {metrics.f1_macro ?? '-'}</p>
            </div>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">Accuracy</span>
              <p className="text-2xl font-black text-white mt-1">{metrics.accuracy ?? '-'}</p>
              <p className="text-[10px] text-slate-400 mt-0.5">Balanced: {metrics.balanced_accuracy ?? '-'}</p>
            </div>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">Precision & Recall</span>
              <p className="text-xl font-black text-accent-violet mt-1">
                {metrics.precision} / {metrics.recall}
              </p>
              <p className="text-[10px] text-slate-400 mt-0.5">Weighted average</p>
            </div>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">ROC-AUC / Log Loss</span>
              <p className="text-xl font-black text-emerald-400 mt-1">
                {metrics.roc_auc ?? 'N/A'}
              </p>
              <p className="text-[10px] text-slate-400 mt-0.5">Loss: {metrics.log_loss ?? 'N/A'}</p>
            </div>
          </>
        ) : (
          <>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">R² Score</span>
              <p className="text-2xl font-black text-brand-400 mt-1">{metrics.r2_score ?? '-'}</p>
              <p className="text-[10px] text-slate-400 mt-0.5">Adj R²: {metrics.adjusted_r2 ?? '-'}</p>
            </div>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">Root Mean Squared Error (RMSE)</span>
              <p className="text-2xl font-black text-white mt-1">{metrics.rmse ?? '-'}</p>
              <p className="text-[10px] text-slate-400 mt-0.5">MSE: {metrics.mse ?? '-'}</p>
            </div>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">Mean Absolute Error (MAE)</span>
              <p className="text-2xl font-black text-accent-violet mt-1">{metrics.mae ?? '-'}</p>
              <p className="text-[10px] text-slate-400 mt-0.5">MAPE: {metrics.mape ? `${metrics.mape}%` : 'N/A'}</p>
            </div>
            <div className="glass-card rounded-xl p-4">
              <span className="text-[10px] text-slate-400 uppercase font-bold">Validation CV Score</span>
              <p className="text-2xl font-black text-emerald-400 mt-1">{currentModel.cv_score}</p>
              <p className="text-[10px] text-slate-400 mt-0.5">Train latency: {currentModel.training_time}s</p>
            </div>
          </>
        )}
      </div>

      {/* Classification Charts */}
      {problemType === 'classification' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Confusion Matrix */}
          {metrics.confusion_matrix && (
            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <div>
                <h3 className="font-bold text-white text-sm light:text-slate-900">Confusion Matrix</h3>
                <p className="text-xs text-slate-400">Predicted classes (horizontal) vs True classes (vertical).</p>
              </div>

              <div className="overflow-x-auto py-2">
                <table className="mx-auto text-center text-xs">
                  <thead>
                    <tr>
                      <th className="p-2 text-slate-500 font-normal">True \ Pred</th>
                      {metrics.confusion_matrix.labels.map((lbl) => (
                        <th key={lbl} className="p-2 font-bold text-slate-300">
                          {lbl}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.confusion_matrix.matrix.map((row, rIdx) => (
                      <tr key={rIdx}>
                        <td className="p-2 font-bold text-slate-300 text-right">
                          {metrics.confusion_matrix?.labels[rIdx]}
                        </td>
                        {row.map((val, cIdx) => {
                          const isDiagonal = rIdx === cIdx;
                          const norm = metrics.confusion_matrix?.normalized[rIdx][cIdx] || 0;
                          return (
                            <td
                              key={cIdx}
                              style={{
                                backgroundColor: isDiagonal
                                  ? `rgba(99, 102, 241, ${Math.max(norm * 0.7, 0.2)})`
                                  : val > 0
                                  ? `rgba(244, 63, 94, ${Math.max(norm * 0.6, 0.15)})`
                                  : 'rgba(15, 23, 42, 0.4)'
                              }}
                              className="p-3.5 border border-slate-800 rounded-lg font-mono text-sm font-bold text-white"
                            >
                              <div>{val}</div>
                              <div className="text-[9px] font-normal text-slate-300">
                                {Math.round(norm * 100)}%
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* ROC Curve */}
          {metrics.roc_curve && metrics.roc_curve.length > 0 && (
            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="font-bold text-white text-sm light:text-slate-900">Receiver Operating Characteristic (ROC)</h3>
                  <p className="text-xs text-slate-400">False Positive Rate vs True Positive Rate.</p>
                </div>
                <span className="text-xs font-bold text-emerald-400">
                  AUC = {metrics.roc_auc}
                </span>
              </div>

              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={metrics.roc_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="fpr" stroke="#64748B" fontSize={10} domain={[0, 1]} />
                    <YAxis stroke="#64748B" fontSize={10} domain={[0, 1]} />
                    <Tooltip contentStyle={{ background: '#0F172A', border: '1px solid #334155' }} />
                    <Line type="monotone" dataKey="tpr" stroke="#6366F1" strokeWidth={2.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Class Breakdown Report Table */}
          {metrics.class_breakdown && metrics.class_breakdown.length > 0 && (
            <div className="glass-panel rounded-2xl p-6 space-y-4 lg:col-span-2">
              <h3 className="font-bold text-white text-sm light:text-slate-900">Per-Class Classification Diagnostics</h3>
              <div className="overflow-x-auto rounded-xl border border-slate-800">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="bg-navy-900 text-slate-300 font-sans uppercase text-[10px]">
                    <tr>
                      <th className="p-3">Class Label</th>
                      <th className="p-3">Precision</th>
                      <th className="p-3">Recall</th>
                      <th className="p-3">F1-Score</th>
                      <th className="p-3">Support (Samples)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {metrics.class_breakdown.map((cb) => (
                      <tr key={cb.class_label} className="hover:bg-slate-800/40">
                        <td className="p-3 font-bold text-white font-sans">{cb.class_label}</td>
                        <td className="p-3 text-brand-300">{cb.precision}</td>
                        <td className="p-3 text-accent-violet">{cb.recall}</td>
                        <td className="p-3 text-emerald-400 font-bold">{cb.f1}</td>
                        <td className="p-3 text-slate-400">{cb.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Regression Plots */}
      {problemType === 'regression' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Actual vs Predicted Scatter */}
          {metrics.scatter_points && (
            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <div>
                <h3 className="font-bold text-white text-sm light:text-slate-900">Actual vs Predicted Plot</h3>
                <p className="text-xs text-slate-400">Points clustered near the diagonal represent accurate predictions.</p>
              </div>

              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis type="number" dataKey="actual" name="Actual" stroke="#64748B" fontSize={10} />
                    <YAxis type="number" dataKey="predicted" name="Predicted" stroke="#64748B" fontSize={10} />
                    <Tooltip contentStyle={{ background: '#0F172A', border: '1px solid #334155' }} />
                    <Scatter name="Predictions" data={metrics.scatter_points} fill="#6366F1" />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Residual Plot */}
          {metrics.scatter_points && (
            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <div>
                <h3 className="font-bold text-white text-sm light:text-slate-900">Residual Plot</h3>
                <p className="text-xs text-slate-400">Residuals (errors) vs Predicted values to diagnose heteroscedasticity.</p>
              </div>

              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis type="number" dataKey="predicted" name="Predicted" stroke="#64748B" fontSize={10} />
                    <YAxis type="number" dataKey="residual" name="Residual" stroke="#64748B" fontSize={10} />
                    <Tooltip contentStyle={{ background: '#0F172A', border: '1px solid #334155' }} />
                    <Scatter name="Residuals" data={metrics.scatter_points} fill="#F43F5E" />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Hyperparameters Card */}
      <div className="glass-panel rounded-2xl p-6 space-y-3">
        <h3 className="font-bold text-white text-sm light:text-slate-900">Optimized Hyperparameters</h3>
        <div className="flex flex-wrap gap-2 text-xs font-mono">
          {Object.entries(currentModel.hyperparameters).map(([k, v]) => (
            <div key={k} className="px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-800 text-slate-300">
              <span className="text-brand-400 font-semibold">{k}:</span> {String(v)}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
