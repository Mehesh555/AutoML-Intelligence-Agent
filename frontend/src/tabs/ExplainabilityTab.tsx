import React from 'react';
import {
  Sparkles,
  BarChart2,
  TrendingUp,
  BrainCircuit,
  Info,
  CheckCircle2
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
import { TrainingJobStatus } from '../types';

interface ExplainabilityTabProps {
  jobStatus: TrainingJobStatus | null;
  selectedModelId: string | null;
  onSelectModel: (id: string) => void;
}

export const ExplainabilityTab: React.FC<ExplainabilityTabProps> = ({
  jobStatus,
  selectedModelId,
  onSelectModel
}) => {
  const models = jobStatus?.trained_models || [];
  const currentModel = models.find((m) => m.id === selectedModelId) || models[0];

  if (!currentModel || !currentModel.explainability) {
    return (
      <div className="glass-panel rounded-2xl p-16 text-center space-y-4">
        <Sparkles className="w-12 h-12 text-slate-600 mx-auto" />
        <h3 className="text-lg font-bold text-white">No Explainability Data Available</h3>
        <p className="text-xs text-slate-400 max-w-md mx-auto">
          Execute an AutoML training job to extract feature importances, permutation scores, and SHAP Shapley values.
        </p>
      </div>
    );
  }

  const { ranked_features, shap_values, top_feature_name } = currentModel.explainability;

  const chartData = ranked_features.slice(0, 10).map((f) => ({
    feature: f.feature,
    importance: Math.round(f.importance * 1000) / 10,
    permImportance: f.perm_importance
  }));

  return (
    <div className="space-y-6">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Model Explainability & XAI
          </span>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            Feature Importance & Impact Analysis
          </h2>
        </div>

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

      {/* Top Insight Card */}
      <div className="glass-panel rounded-2xl p-6 border-l-4 border-l-accent-violet space-y-2">
        <div className="flex items-center space-x-2 text-accent-violet">
          <BrainCircuit className="w-5 h-5" />
          <h3 className="font-bold text-white text-sm light:text-slate-900">Key Feature Driver Summary</h3>
        </div>
        <p className="text-xs text-slate-300 leading-relaxed light:text-slate-700">
          The feature <strong className="text-white font-bold">{top_feature_name}</strong> exerts the strongest predictive leverage for <strong className="text-brand-300">{currentModel.name}</strong>, accounting for the highest proportion of decision tree splits and permutation variance. Changes to this dimension produce the largest shift in output predictions.
        </p>
      </div>

      {/* Feature Importance Bar Chart */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div>
          <h3 className="font-bold text-white text-sm light:text-slate-900">Top 10 Feature Importances (%)</h3>
          <p className="text-xs text-slate-400">Relative percentage contribution across all normalized tree splits or coefficients.</p>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} layout="vertical" margin={{ top: 10, right: 20, left: 40, bottom: 10 }}>
              <XAxis type="number" stroke="#64748B" fontSize={10} unit="%" />
              <YAxis dataKey="feature" type="category" stroke="#94A3B8" fontSize={10} width={120} />
              <Tooltip
                contentStyle={{ background: '#0B0F19', border: '1px solid #334155', borderRadius: '10px' }}
                formatter={(val) => [`${val}%`, 'Relative Importance']}
              />
              <Bar dataKey="importance" fill="#6366F1" radius={[0, 6, 6, 0]}>
                {chartData.map((_, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={index === 0 ? '#8B5CF6' : index === 1 ? '#6366F1' : '#4F46E5'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Two Column Grid: Permutation Importance & SHAP Values */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Permutation Importance */}
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div>
            <h3 className="font-bold text-white text-sm light:text-slate-900">Permutation Importance (Model-Agnostic)</h3>
            <p className="text-xs text-slate-400">Evaluates score drop on validation set when feature values are shuffled.</p>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-navy-900 text-slate-300 font-sans uppercase text-[10px]">
                <tr>
                  <th className="p-2.5">Feature</th>
                  <th className="p-2.5">Impact Drop</th>
                  <th className="p-2.5">Std Dev</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {ranked_features.slice(0, 8).map((f) => (
                  <tr key={f.feature} className="hover:bg-slate-800/40">
                    <td className="p-2.5 font-sans font-semibold text-white">{f.feature}</td>
                    <td className="p-2.5 text-emerald-400 font-bold">{f.perm_importance}</td>
                    <td className="p-2.5 text-slate-400">±{f.perm_std}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* SHAP Summary Table */}
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div>
            <h3 className="font-bold text-white text-sm light:text-slate-900">SHAP (Shapley Additive exPlanations)</h3>
            <p className="text-xs text-slate-400">Game-theoretic mean absolute SHAP contribution per sample.</p>
          </div>

          {shap_values && shap_values.length > 0 ? (
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-navy-900 text-slate-300 font-sans uppercase text-[10px]">
                  <tr>
                    <th className="p-2.5">Rank</th>
                    <th className="p-2.5">Feature</th>
                    <th className="p-2.5">Mean |SHAP|</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {shap_values.slice(0, 8).map((s, idx) => (
                    <tr key={s.feature} className="hover:bg-slate-800/40">
                      <td className="p-2.5 text-slate-500 font-sans">#{idx + 1}</td>
                      <td className="p-2.5 font-sans font-semibold text-white">{s.feature}</td>
                      <td className="p-2.5 text-brand-300 font-bold">{s.mean_shap}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="p-8 text-center text-xs text-slate-400">
              Standard permutation importance applied for current algorithm family.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
