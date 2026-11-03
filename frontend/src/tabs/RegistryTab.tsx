import React, { useState, useEffect } from 'react';
import {
  Archive,
  Download,
  Trash2,
  BookmarkPlus,
  CheckCircle2,
  Clock,
  HardDrive,
  Layers,
  ArrowRight
} from 'lucide-react';
import { SavedModel, TrainingJobStatus } from '../types';
import {
  getSavedRegistryModels,
  saveModelToRegistry,
  deleteModelFromRegistry
} from '../services/api';

interface RegistryTabProps {
  jobStatus: TrainingJobStatus | null;
  datasetName: string;
}

export const RegistryTab: React.FC<RegistryTabProps> = ({ jobStatus, datasetName }) => {
  const [savedModels, setSavedModels] = useState<SavedModel[]>([]);
  const [loading, setLoading] = useState(true);
  const [customName, setCustomName] = useState('');
  const [selectedModelToSave, setSelectedModelToSave] = useState('');
  const [saveSuccessMsg, setSaveSuccessMsg] = useState('');

  const trainedModels = jobStatus?.trained_models || [];

  useEffect(() => {
    loadModels();
    if (trainedModels.length > 0 && !selectedModelToSave) {
      setSelectedModelToSave(trainedModels[0].id);
    }
  }, [trainedModels]);

  const loadModels = async () => {
    try {
      setLoading(true);
      const list = await getSavedRegistryModels();
      setSavedModels(list);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveModel = async () => {
    if (!jobStatus || !selectedModelToSave) return;
    try {
      await saveModelToRegistry({
        job_id: jobStatus.job_id,
        model_id: selectedModelToSave,
        custom_name: customName || undefined,
        dataset_name: datasetName
      });
      setSaveSuccessMsg('Model bundle successfully packaged and registered!');
      setCustomName('');
      setTimeout(() => setSaveSuccessMsg(''), 4000);
      loadModels();
    } catch (err: any) {
      alert(err.message || 'Failed to save model');
    }
  };

  const handleDelete = async (regId: string) => {
    if (!confirm('Are you sure you want to remove this model bundle from the registry?')) return;
    try {
      await deleteModelFromRegistry(regId);
      loadModels();
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Persistent Model Artifacts
          </span>
          <h2 className="text-xl font-extrabold text-white tracking-tight light:text-slate-900">
            Model Registry & Versioning
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Manage serialized .joblib model packages containing the trained estimator, preprocessing ColumnTransformer, and metadata schema.
          </p>
        </div>
      </div>

      {/* Save Model Card (if trained models available) */}
      {trainedModels.length > 0 && (
        <div className="glass-panel rounded-2xl p-6 border-l-4 border-l-brand-500 space-y-4">
          <div className="flex items-center space-x-2 text-brand-400">
            <BookmarkPlus className="w-5 h-5" />
            <h3 className="font-bold text-white text-sm light:text-slate-900">Register Active Model to Storage</h3>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div>
              <label className="text-slate-300 font-semibold block mb-1">Select Trained Algorithm</label>
              <select
                value={selectedModelToSave}
                onChange={(e) => setSelectedModelToSave(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500"
              >
                {trainedModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} (CV: {m.cv_score})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="text-slate-300 font-semibold block mb-1">Custom Deployment Name (Optional)</label>
              <input
                type="text"
                placeholder="e.g. Churn_RandomForest_v1"
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-navy-900 border border-slate-700 text-white focus:outline-none focus:border-brand-500 font-mono"
              />
            </div>

            <div className="flex items-end">
              <button
                onClick={handleSaveModel}
                className="w-full px-4 py-2 rounded-xl bg-gradient-to-r from-brand-600 to-accent-violet hover:opacity-90 text-white font-bold transition-all shadow-glow-indigo"
              >
                Save Package (.joblib)
              </button>
            </div>
          </div>

          {saveSuccessMsg && (
            <div className="p-3 rounded-xl bg-emerald-950/60 border border-emerald-500/40 text-emerald-300 text-xs flex items-center space-x-2">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{saveSuccessMsg}</span>
            </div>
          )}
        </div>
      )}

      {/* Registry Table */}
      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="font-bold text-white text-sm light:text-slate-900">
            Registered Models ({savedModels.length})
          </h3>
          <span className="text-xs text-slate-400">Stored in /backend/models_storage/</span>
        </div>

        {savedModels.length === 0 ? (
          <div className="py-16 text-center text-xs text-slate-500 space-y-2">
            <Archive className="w-8 h-8 text-slate-700 mx-auto" />
            <p>No model packages saved in registry yet. Train a model and register it above.</p>
          </div>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs whitespace-nowrap">
              <thead className="bg-navy-900 text-slate-300 border-b border-slate-800 uppercase text-[10px]">
                <tr>
                  <th className="p-3">Deployment Name</th>
                  <th className="p-3">Algorithm</th>
                  <th className="p-3">Problem Type</th>
                  <th className="p-3">Source Dataset</th>
                  <th className="p-3">Target</th>
                  <th className="p-3">Saved Date</th>
                  <th className="p-3">Artifact Size</th>
                  <th className="p-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 font-mono text-[11px]">
                {savedModels.map((m) => (
                  <tr key={m.registry_id} className="hover:bg-slate-800/40">
                    <td className="p-3 font-sans font-bold text-white light:text-slate-900">
                      {m.model_name}
                    </td>
                    <td className="p-3 text-brand-300 font-sans">{m.algorithm_id.replace('_', ' ').toUpperCase()}</td>
                    <td className="p-3">
                      <span className="px-2 py-0.5 rounded text-[10px] bg-accent-violet/20 text-accent-violet uppercase">
                        {m.problem_type}
                      </span>
                    </td>
                    <td className="p-3 text-slate-300 font-sans">{m.dataset_name}</td>
                    <td className="p-3 text-slate-400">{m.target_column}</td>
                    <td className="p-3 text-slate-400 font-sans">{m.saved_at}</td>
                    <td className="p-3 text-slate-400">{m.file_size_kb} KB</td>
                    <td className="p-3 text-right font-sans">
                      <div className="flex items-center justify-end space-x-2">
                        <a
                          href={`/api/registry/download/${m.registry_id}`}
                          download
                          className="p-1.5 rounded-lg bg-navy-900 hover:bg-brand-600 text-slate-300 hover:text-white border border-slate-700 transition-colors"
                          title="Download .joblib package"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </a>
                        <button
                          onClick={() => handleDelete(m.registry_id)}
                          className="p-1.5 rounded-lg bg-navy-900 hover:bg-rose-600 text-slate-400 hover:text-white border border-slate-700 transition-colors"
                          title="Delete from registry"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
