import React from 'react';
import {
  SlidersHorizontal,
  CheckCircle,
  HelpCircle,
  AlertCircle,
  Layers,
  ArrowRight,
  Shield,
  Trash2
} from 'lucide-react';
import { DatasetAnalysis, PreprocessingConfigState } from '../types';

interface PreprocessingTabProps {
  analysis: DatasetAnalysis;
  config: PreprocessingConfigState;
  onChangeConfig: (newConfig: PreprocessingConfigState) => void;
  onNavigateToTraining: () => void;
}

export const PreprocessingTab: React.FC<PreprocessingTabProps> = ({
  analysis,
  config,
  onChangeConfig,
  onNavigateToTraining
}) => {
  const toggleExcludedFeature = (feat: string) => {
    const current = new Set(config.excluded_features);
    if (current.has(feat)) {
      current.delete(feat);
    } else {
      current.add(feat);
    }
    onChangeConfig({
      ...config,
      excluded_features: Array.from(current)
    });
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            Intelligent Preprocessing Studio
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Configures Scikit-Learn ColumnTransformer and Pipeline architecture. Fitted strictly on training folds to prevent data leakage.
          </p>
        </div>

        <button
          onClick={onNavigateToTraining}
          className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-gradient-to-r from-brand-600 to-accent-violet hover:from-brand-500 hover:to-accent-purple text-white text-xs font-bold shadow-glow-indigo transition-all self-start sm:self-auto"
        >
          <span>Continue to Model Training</span>
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>

      {/* Grid of Preprocessing Controls */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {/* Card 1: Missing Value Imputation */}
        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center space-x-2 text-brand-400">
            <SlidersHorizontal className="w-4 h-4" />
            <h3 className="font-bold text-white text-sm light:text-slate-900">Missing Value Imputation</h3>
          </div>

          <div className="space-y-3 text-xs">
            <div>
              <label className="text-slate-300 font-semibold block mb-1.5">Numerical Columns</label>
              <select
                value={config.numerical_imputer}
                onChange={(e) => onChangeConfig({ ...config, numerical_imputer: e.target.value })}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 light:bg-slate-100 light:text-slate-800"
              >
                <option value="median">Median (Recommended - robust to skew)</option>
                <option value="mean">Mean (Standard Gaussian)</option>
                <option value="knn">KNN Imputer (k=5 multivariate)</option>
                <option value="constant">Constant (Zero)</option>
              </select>
            </div>

            <div>
              <label className="text-slate-300 font-semibold block mb-1.5">Categorical Columns</label>
              <select
                value={config.categorical_imputer}
                onChange={(e) => onChangeConfig({ ...config, categorical_imputer: e.target.value })}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 light:bg-slate-100 light:text-slate-800"
              >
                <option value="most_frequent">Most Frequent (Mode)</option>
                <option value="constant">Missing Category Token ('missing')</option>
              </select>
            </div>
          </div>
        </div>

        {/* Card 2: Categorical Encoding & Scaling */}
        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center space-x-2 text-accent-violet">
            <Layers className="w-4 h-4" />
            <h3 className="font-bold text-white text-sm light:text-slate-900">Encoding & Feature Scaling</h3>
          </div>

          <div className="space-y-3 text-xs">
            <div>
              <label className="text-slate-300 font-semibold block mb-1.5">Categorical Encoding</label>
              <select
                value={config.categorical_encoder}
                onChange={(e) => onChangeConfig({ ...config, categorical_encoder: e.target.value })}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 light:bg-slate-100 light:text-slate-800"
              >
                <option value="onehot">One-Hot Encoding (max_categories=30)</option>
                <option value="ordinal">Ordinal Encoding (Integer ranks)</option>
                <option value="target">Target Encoding (Cross-validated)</option>
              </select>
            </div>

            <div>
              <label className="text-slate-300 font-semibold block mb-1.5">Numerical Feature Scaling</label>
              <select
                value={config.scaler}
                onChange={(e) => onChangeConfig({ ...config, scaler: e.target.value })}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 light:bg-slate-100 light:text-slate-800"
              >
                <option value="standard">StandardScaler (Zero mean, unit variance)</option>
                <option value="robust">RobustScaler (Median / IQR, outlier resilient)</option>
                <option value="minmax">MinMaxScaler [0, 1]</option>
                <option value="none">None (Pass-through for tree-only models)</option>
              </select>
            </div>
          </div>
        </div>

        {/* Card 3: Outliers & Class Imbalance */}
        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center space-x-2 text-accent-emerald">
            <Shield className="w-4 h-4" />
            <h3 className="font-bold text-white text-sm light:text-slate-900">Anomaly & Imbalance Controls</h3>
          </div>

          <div className="space-y-3 text-xs">
            <div>
              <label className="text-slate-300 font-semibold block mb-1.5">Outlier Treatment</label>
              <select
                value={config.outlier_strategy}
                onChange={(e) => onChangeConfig({ ...config, outlier_strategy: e.target.value })}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 light:bg-slate-100 light:text-slate-800"
              >
                <option value="cap">Cap Outliers via IQR Bounds (Safe)</option>
                <option value="keep">Keep Outliers Untouched</option>
              </select>
            </div>

            {analysis.default_problem_type === 'classification' && (
              <div className="pt-2">
                <label className="flex items-center space-x-3 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={config.handle_imbalance}
                    onChange={(e) => onChangeConfig({ ...config, handle_imbalance: e.target.checked })}
                    className="w-4 h-4 rounded text-brand-600 bg-navy-900 border-slate-700 focus:ring-brand-500"
                  />
                  <div>
                    <span className="font-semibold text-white block light:text-slate-800">
                      Auto Synthetic Sampling (SMOTE)
                    </span>
                    <span className="text-[10px] text-slate-400">
                      Oversamples minority classes strictly in train split
                    </span>
                  </div>
                </label>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Feature Selection / Exclusion Section */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="font-bold text-white text-sm light:text-slate-900">
              Feature Selection & Exclusion Checklist
            </h3>
            <p className="text-xs text-slate-400">
              Uncheck columns to omit them from the model training matrix (e.g., IDs, high-cardinality keys, or potential leakage).
            </p>
          </div>
          <span className="text-xs text-slate-400">
            {analysis.column_profiles.length - config.excluded_features.length - 1} of{' '}
            {analysis.column_profiles.length - 1} features active
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
          {analysis.column_profiles
            .filter((c) => c.name !== analysis.default_target)
            .map((col) => {
              const isExcluded = config.excluded_features.includes(col.name);
              return (
                <div
                  key={col.name}
                  onClick={() => toggleExcludedFeature(col.name)}
                  className={`flex items-center justify-between p-2.5 rounded-xl border text-xs cursor-pointer transition-all ${
                    isExcluded
                      ? 'bg-navy-950 border-slate-800 opacity-50 line-through text-slate-500'
                      : 'bg-navy-900/80 border-slate-700/80 hover:border-brand-500/50 text-slate-200'
                  }`}
                >
                  <div className="truncate mr-2">
                    <span className="font-medium truncate block">{col.name}</span>
                    <span className="text-[10px] text-slate-400 font-mono">{col.category}</span>
                  </div>
                  <input
                    type="checkbox"
                    checked={!isExcluded}
                    onChange={() => {}} // Controlled by container div click
                    className="w-3.5 h-3.5 rounded text-brand-600 bg-navy-950 border-slate-700"
                  />
                </div>
              );
            })}
        </div>
      </div>
    </div>
  );
};
