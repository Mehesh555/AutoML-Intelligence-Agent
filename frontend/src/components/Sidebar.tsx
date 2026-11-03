import React from 'react';
import {
  LayoutDashboard,
  Table,
  SlidersHorizontal,
  Cpu,
  BarChart3,
  CheckCircle2,
  Sparkles,
  Send,
  Archive,
  FileText,
  Workflow
} from 'lucide-react';

interface SidebarProps {
  activeTab: string;
  onSelectTab: (tab: string) => void;
  isTrained: boolean;
  isTraining: boolean;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  isTrained,
  isTraining
}) => {
  const navItems = [
    { id: 'overview', label: '1. Overview', icon: LayoutDashboard },
    { id: 'explorer', label: '2. Data Explorer', icon: Table },
    { id: 'preprocessing', label: '3. Preprocessing Studio', icon: SlidersHorizontal },
    { id: 'training', label: '4. Model Training', icon: Cpu, badge: isTraining ? 'Running' : undefined },
    { id: 'comparison', label: '5. Model Comparison', icon: BarChart3, highlight: isTrained },
    { id: 'evaluation', label: '6. Model Evaluation', icon: CheckCircle2, highlight: isTrained },
    { id: 'explainability', label: '7. Feature Importance', icon: Sparkles, highlight: isTrained },
    { id: 'prediction', label: '8. Prediction Studio', icon: Send, highlight: isTrained },
    { id: 'registry', label: '9. Model Registry', icon: Archive },
    { id: 'reports', label: '10. Reports & Export', icon: FileText, highlight: isTrained },
  ];

  return (
    <aside className="w-64 border-r border-slate-800/80 bg-navy-950/60 flex flex-col justify-between p-4 shrink-0 transition-colors dark:border-slate-800/80 light:bg-slate-50 light:border-slate-200">
      <div className="space-y-6">
        <div>
          <span className="px-3 text-[11px] font-bold tracking-wider uppercase text-slate-500">
            Pipeline Stages
          </span>
          <nav className="mt-2 space-y-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => onSelectTab(item.id)}
                  className={`w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-xs font-semibold transition-all ${
                    isActive
                      ? 'bg-gradient-to-r from-brand-600 to-brand-700 text-white shadow-glow-indigo'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-navy-900/80 light:text-slate-600 light:hover:text-slate-900 light:hover:bg-slate-200'
                  }`}
                >
                  <div className="flex items-center space-x-3">
                    <Icon className={`w-4 h-4 ${isActive ? 'text-white' : item.highlight ? 'text-brand-400' : 'text-slate-500'}`} />
                    <span className="tracking-wide">{item.label}</span>
                  </div>
                  {item.badge && (
                    <span className="px-1.5 py-0.5 rounded text-[10px] bg-amber-500/20 text-amber-300 font-bold animate-pulse">
                      {item.badge}
                    </span>
                  )}
                  {item.highlight && !item.badge && !isActive && (
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>
      </div>

      {/* Engine Status Card */}
      <div className="rounded-xl border border-slate-800/80 bg-navy-900/60 p-3.5 space-y-2 light:bg-white light:border-slate-200">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-bold text-slate-300 light:text-slate-800 flex items-center space-x-1.5">
            <Workflow className="w-3.5 h-3.5 text-brand-400" />
            <span>ML Backend Engine</span>
          </span>
          <span className="flex h-2 w-2 relative">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
          </span>
        </div>
        <p className="text-[10px] text-slate-400 leading-relaxed light:text-slate-600">
          Scikit-Learn • XGBoost • LightGBM • CatBoost • Optuna • SHAP
        </p>
      </div>
    </aside>
  );
};
