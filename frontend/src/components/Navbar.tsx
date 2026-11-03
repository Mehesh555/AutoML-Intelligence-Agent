import React, { useState } from 'react';
import {
  Sparkles,
  Database,
  Upload,
  Sun,
  Moon,
  ChevronDown,
  Target,
  Play,
  Layers
} from 'lucide-react';
import { DatasetAnalysis, SampleDataset } from '../types';

interface NavbarProps {
  analysis: DatasetAnalysis | null;
  datasetName: string;
  sampleDatasets: SampleDataset[];
  onSelectSample: (id: string) => void;
  onUploadClick: () => void;
  darkMode: boolean;
  onToggleDarkMode: () => void;
  activeTab: string;
  onSelectTab: (tab: string) => void;
  onStartTrainClick: () => void;
  isTraining: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({
  analysis,
  datasetName,
  sampleDatasets,
  onSelectSample,
  onUploadClick,
  darkMode,
  onToggleDarkMode,
  onSelectTab,
  onStartTrainClick,
  isTraining
}) => {
  const [dropdownOpen, setDropdownOpen] = useState(false);

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-800/80 bg-navy-950/80 backdrop-blur-md px-6 py-3 transition-colors dark:border-slate-800/80 light:bg-white/90 light:border-slate-200">
      <div className="flex items-center justify-between">
        {/* Brand */}
        <div className="flex items-center space-x-3">
          <div className="relative flex items-center justify-center w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-600 via-accent-violet to-accent-purple shadow-glow-indigo text-white">
            <Sparkles className="w-5 h-5 animate-pulse" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-extrabold text-lg tracking-tight bg-gradient-to-r from-white via-slate-100 to-brand-300 bg-clip-text text-transparent light:from-slate-900 light:to-brand-600">
                AutoML Intelligence
              </span>
              <span className="px-1.5 py-0.5 text-[10px] uppercase font-bold tracking-wider rounded bg-brand-500/20 text-brand-300 border border-brand-500/30">
                AGENT
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-medium">Enterprise ML Synthesis & Analytics</p>
          </div>
        </div>

        {/* Center: Dataset & Target Context */}
        <div className="hidden lg:flex items-center space-x-3">
          {/* Dataset Dropdown */}
          <div className="relative">
            <button
              onClick={() => setDropdownOpen(!dropdownOpen)}
              className="flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700/60 hover:border-brand-500/50 text-xs font-medium text-slate-200 transition-all light:bg-slate-100 light:text-slate-800 light:border-slate-300"
            >
              <Database className="w-3.5 h-3.5 text-brand-400" />
              <span className="max-w-[160px] truncate">{datasetName || 'Select Dataset'}</span>
              <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
            </button>

            {dropdownOpen && (
              <div className="absolute left-0 mt-2 w-72 rounded-xl bg-navy-900 border border-slate-700 shadow-2xl p-2 z-50 text-xs light:bg-white light:border-slate-200">
                <div className="px-2 py-1.5 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                  Pre-Packaged Benchmarks
                </div>
                {sampleDatasets.map((sample) => (
                  <button
                    key={sample.id}
                    onClick={() => {
                      onSelectSample(sample.id);
                      setDropdownOpen(false);
                    }}
                    className="w-full text-left px-3 py-2 rounded-lg hover:bg-brand-600/20 hover:text-white text-slate-300 flex flex-col transition-colors light:text-slate-700 light:hover:bg-slate-100"
                  >
                    <span className="font-semibold text-slate-200 light:text-slate-900">{sample.name}</span>
                    <span className="text-[10px] text-slate-400">{sample.problem_type} • {sample.records} rows</span>
                  </button>
                ))}
                <div className="border-t border-slate-800 my-1 light:border-slate-200"></div>
                <button
                  onClick={() => {
                    onUploadClick();
                    setDropdownOpen(false);
                  }}
                  className="w-full flex items-center space-x-2 px-3 py-2 rounded-lg bg-brand-600/30 text-brand-200 hover:bg-brand-600 hover:text-white font-medium transition-all"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>Upload Custom CSV / XLSX</span>
                </button>
              </div>
            )}
          </div>

          {/* Target & Problem Badge */}
          {analysis && (
            <div className="flex items-center space-x-2 bg-navy-900/90 border border-slate-800 px-3 py-1.5 rounded-lg text-xs light:bg-slate-100 light:border-slate-300">
              <Target className="w-3.5 h-3.5 text-accent-rose" />
              <span className="text-slate-400">Target:</span>
              <span className="font-semibold text-white light:text-slate-900">{analysis.default_target}</span>
              <span className="mx-1 text-slate-600">•</span>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-accent-violet/20 text-accent-violet border border-accent-violet/30">
                {analysis.default_problem_type}
              </span>
            </div>
          )}
        </div>

        {/* Right Actions */}
        <div className="flex items-center space-x-3">
          {/* Quick Train Button */}
          {analysis && (
            <button
              onClick={onStartTrainClick}
              disabled={isTraining}
              className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold shadow-lg transition-all ${
                isTraining
                  ? 'bg-amber-600 text-white animate-pulse'
                  : 'bg-gradient-to-r from-brand-600 to-accent-violet hover:from-brand-500 hover:to-accent-purple text-white shadow-glow-indigo'
              }`}
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>{isTraining ? 'Training in Progress...' : 'Run AutoML'}</span>
            </button>
          )}

          {/* Theme Toggle */}
          <button
            onClick={onToggleDarkMode}
            className="p-2 rounded-xl bg-navy-900 border border-slate-800 text-slate-400 hover:text-white hover:border-slate-700 transition-colors light:bg-slate-100 light:border-slate-300 light:text-slate-600 light:hover:text-slate-900"
            title="Toggle theme"
          >
            {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-700" />}
          </button>
        </div>
      </div>
    </header>
  );
};
