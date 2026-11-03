import React, { useState, useEffect } from 'react';
import {
  Table,
  Search,
  ChevronLeft,
  ChevronRight,
  Filter,
  BarChart,
  HelpCircle,
  Hash,
  Type,
  Calendar,
  ToggleLeft
} from 'lucide-react';
import {
  BarChart as RechartsBarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell
} from 'recharts';
import { DatasetAnalysis, ColumnProfile } from '../types';
import { getDatasetPreview } from '../services/api';

interface ExplorerTabProps {
  analysis: DatasetAnalysis;
  datasetId: string;
}

export const ExplorerTab: React.FC<ExplorerTabProps> = ({ analysis, datasetId }) => {
  const [previewData, setPreviewData] = useState<any[]>([]);
  const [columns, setColumns] = useState<string[]>([]);
  const [totalRows, setTotalRows] = useState(0);
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(15);
  const [searchTerm, setSearchTerm] = useState('');
  const [activeSubTab, setActiveSubTab] = useState<'table' | 'columns' | 'correlations'>('table');
  const [selectedColumn, setSelectedColumn] = useState<ColumnProfile | null>(
    analysis.column_profiles[0] || null
  );

  useEffect(() => {
    loadPreview(page, pageSize);
  }, [datasetId, page, pageSize]);

  const loadPreview = async (p: number, size: number) => {
    try {
      const res = await getDatasetPreview(datasetId, size, p * size);
      setPreviewData(res.data);
      setColumns(res.columns);
      setTotalRows(res.total_rows);
    } catch (err) {
      console.error(err);
    }
  };

  const filteredPreview = previewData.filter((row) => {
    if (!searchTerm) return true;
    return Object.values(row).some((val) =>
      String(val).toLowerCase().includes(searchTerm.toLowerCase())
    );
  });

  const totalPages = Math.ceil(totalRows / pageSize);

  const getColIcon = (cat: string) => {
    switch (cat) {
      case 'numeric':
        return <Hash className="w-3.5 h-3.5 text-brand-400" />;
      case 'categorical':
        return <Type className="w-3.5 h-3.5 text-accent-violet" />;
      case 'datetime':
        return <Calendar className="w-3.5 h-3.5 text-accent-cyan" />;
      default:
        return <ToggleLeft className="w-3.5 h-3.5 text-accent-emerald" />;
    }
  };

  return (
    <div className="space-y-6">
      {/* Subtab Navigator */}
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div className="flex space-x-2">
          <button
            onClick={() => setActiveSubTab('table')}
            className={`px-4 py-2 rounded-xl text-xs font-bold transition-all ${
              activeSubTab === 'table'
                ? 'bg-brand-600 text-white shadow-glow-indigo'
                : 'text-slate-400 hover:text-white hover:bg-navy-900'
            }`}
          >
            Raw Dataset Preview
          </button>
          <button
            onClick={() => setActiveSubTab('columns')}
            className={`px-4 py-2 rounded-xl text-xs font-bold transition-all ${
              activeSubTab === 'columns'
                ? 'bg-brand-600 text-white shadow-glow-indigo'
                : 'text-slate-400 hover:text-white hover:bg-navy-900'
            }`}
          >
            Column Profiler & Distributions
          </button>
          {analysis.correlation_matrix && analysis.correlation_matrix.columns.length > 1 && (
            <button
              onClick={() => setActiveSubTab('correlations')}
              className={`px-4 py-2 rounded-xl text-xs font-bold transition-all ${
                activeSubTab === 'correlations'
                  ? 'bg-brand-600 text-white shadow-glow-indigo'
                  : 'text-slate-400 hover:text-white hover:bg-navy-900'
              }`}
            >
              Correlation Matrix
            </button>
          )}
        </div>

        <div className="text-xs text-slate-400">
          Showing {previewData.length} of {totalRows.toLocaleString()} rows
        </div>
      </div>

      {/* Subtab 1: Table Preview */}
      {activeSubTab === 'table' && (
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
            <div className="relative w-full sm:w-80">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                placeholder="Search across rows..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="w-full pl-9 pr-4 py-2 rounded-xl bg-navy-900 border border-slate-700/80 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-brand-500 light:bg-slate-100 light:text-slate-800"
              />
            </div>

            <div className="flex items-center space-x-2">
              <span className="text-xs text-slate-400">Rows per page:</span>
              <select
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value));
                  setPage(0);
                }}
                className="px-2.5 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-xs text-slate-200 focus:outline-none light:bg-slate-100 light:text-slate-800"
              >
                <option value={10}>10</option>
                <option value={15}>15</option>
                <option value={25}>25</option>
                <option value={50}>50</option>
              </select>
            </div>
          </div>

          {/* Table Container */}
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs whitespace-nowrap">
              <thead className="bg-navy-900/90 text-slate-300 border-b border-slate-800 font-semibold uppercase tracking-wider text-[10px] light:bg-slate-200 light:text-slate-700">
                <tr>
                  <th className="p-3 text-slate-500">#</th>
                  {columns.map((col) => (
                    <th key={col} className="p-3">
                      <div className="flex items-center space-x-1.5">
                        <span className={col === analysis.default_target ? 'text-brand-400 font-bold' : ''}>
                          {col}
                        </span>
                        {col === analysis.default_target && (
                          <span className="px-1.5 py-0.2 rounded text-[9px] bg-brand-500/20 text-brand-300">
                            TARGET
                          </span>
                        )}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
                {filteredPreview.map((row, idx) => (
                  <tr key={idx} className="hover:bg-brand-500/5 transition-colors">
                    <td className="p-3 text-slate-500 font-sans">{page * pageSize + idx + 1}</td>
                    {columns.map((col) => (
                      <td key={col} className="p-3 text-slate-200 light:text-slate-800">
                        {row[col] === null || row[col] === undefined ? (
                          <span className="text-rose-400 italic font-sans text-[10px]">null</span>
                        ) : (
                          String(row[col])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Pagination Controls */}
          <div className="flex items-center justify-between pt-2">
            <div className="text-xs text-slate-400">
              Page {page + 1} of {Math.max(totalPages, 1)}
            </div>
            <div className="flex items-center space-x-2">
              <button
                onClick={() => setPage(Math.max(0, page - 1))}
                disabled={page === 0}
                className="p-2 rounded-lg bg-navy-900 border border-slate-800 text-slate-300 disabled:opacity-40 hover:bg-slate-800"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={() => setPage(Math.min(totalPages - 1, page + 1))}
                disabled={page >= totalPages - 1}
                className="p-2 rounded-lg bg-navy-900 border border-slate-800 text-slate-300 disabled:opacity-40 hover:bg-slate-800"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Subtab 2: Column Profiler & Stats */}
      {activeSubTab === 'columns' && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Columns List */}
          <div className="glass-panel rounded-2xl p-4 space-y-2 lg:col-span-1 max-h-[600px] overflow-y-auto">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-wider px-2">
              Attributes ({analysis.column_profiles.length})
            </span>
            <div className="space-y-1 mt-2">
              {analysis.column_profiles.map((col) => {
                const isSelected = selectedColumn?.name === col.name;
                return (
                  <button
                    key={col.name}
                    onClick={() => setSelectedColumn(col)}
                    className={`w-full text-left p-2.5 rounded-xl text-xs flex items-center justify-between transition-all ${
                      isSelected
                        ? 'bg-brand-600 text-white shadow-glow-indigo'
                        : 'text-slate-300 hover:bg-navy-900/80'
                    }`}
                  >
                    <div className="flex items-center space-x-2 truncate">
                      {getColIcon(col.category)}
                      <span className="font-semibold truncate">{col.name}</span>
                    </div>
                    <div className="flex items-center space-x-1.5 shrink-0">
                      {col.missing_count > 0 && (
                        <span className="px-1.5 py-0.5 rounded text-[10px] bg-rose-500/20 text-rose-300 font-bold">
                          {col.missing_pct}% null
                        </span>
                      )}
                      <span className="text-[10px] opacity-75">{col.unique_count} unq</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Selected Column Detail View */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-2 space-y-6">
            {selectedColumn ? (
              <>
                <div className="flex items-center justify-between border-b border-slate-800 pb-4">
                  <div className="space-y-1">
                    <div className="flex items-center space-x-2">
                      <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider bg-brand-500/20 text-brand-300">
                        {selectedColumn.category}
                      </span>
                      <span className="text-xs text-slate-400">dtype: {selectedColumn.dtype}</span>
                      {selectedColumn.is_id && (
                        <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-amber-500/20 text-amber-300">
                          ID Candidate
                        </span>
                      )}
                    </div>
                    <h2 className="text-xl font-black text-white light:text-slate-900">{selectedColumn.name}</h2>
                  </div>

                  <div className="text-right">
                    <span className="text-[10px] uppercase font-bold text-slate-400">Distinct Values</span>
                    <p className="text-2xl font-black text-brand-400">{selectedColumn.unique_count.toLocaleString()}</p>
                  </div>
                </div>

                {/* Metrics Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="p-3 rounded-xl bg-navy-900/80 border border-slate-800">
                    <span className="text-slate-400">Missing Values</span>
                    <p className="text-base font-bold text-white mt-1">
                      {selectedColumn.missing_count} ({selectedColumn.missing_pct}%)
                    </p>
                  </div>
                  {selectedColumn.stats && (
                    <>
                      <div className="p-3 rounded-xl bg-navy-900/80 border border-slate-800">
                        <span className="text-slate-400">Mean Value</span>
                        <p className="text-base font-bold text-white mt-1">{selectedColumn.stats.mean}</p>
                      </div>
                      <div className="p-3 rounded-xl bg-navy-900/80 border border-slate-800">
                        <span className="text-slate-400">Std Deviation</span>
                        <p className="text-base font-bold text-white mt-1">{selectedColumn.stats.std}</p>
                      </div>
                      <div className="p-3 rounded-xl bg-navy-900/80 border border-slate-800">
                        <span className="text-slate-400">IQR Outliers</span>
                        <p className="text-base font-bold text-amber-400 mt-1">{selectedColumn.stats.outlier_count}</p>
                      </div>
                    </>
                  )}
                </div>

                {/* Frequency Chart for Categories */}
                {selectedColumn.top_categories && selectedColumn.top_categories.length > 0 && (
                  <div className="space-y-3">
                    <span className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                      Category Distribution
                    </span>
                    <div className="h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <RechartsBarChart data={selectedColumn.top_categories} layout="vertical">
                          <XAxis type="number" stroke="#64748B" fontSize={10} />
                          <YAxis dataKey="label" type="category" stroke="#94A3B8" fontSize={10} width={90} />
                          <Tooltip
                            contentStyle={{ background: '#0F172A', border: '1px solid #334155', borderRadius: '8px' }}
                          />
                          <Bar dataKey="count" fill="#6366F1" radius={[0, 4, 4, 0]}>
                            {selectedColumn.top_categories.map((entry, index) => (
                              <Cell key={`cell-${index}`} fill={index === 0 ? '#8B5CF6' : '#6366F1'} />
                            ))}
                          </Bar>
                        </RechartsBarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}

                {/* Sample Observations */}
                <div className="space-y-2">
                  <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                    Sample Observations
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {selectedColumn.sample_values.map((v, i) => (
                      <span
                        key={i}
                        className="px-3 py-1 rounded-lg bg-navy-900 border border-slate-800 text-xs font-mono text-slate-300"
                      >
                        {v}
                      </span>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="text-center py-16 text-slate-500 text-xs">Select a column to inspect its profile</div>
            )}
          </div>
        </div>
      )}

      {/* Subtab 3: Correlation Matrix */}
      {activeSubTab === 'correlations' && analysis.correlation_matrix && (
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div>
            <h3 className="font-bold text-white text-base">Pearson Correlation Matrix</h3>
            <p className="text-xs text-slate-400">Pairwise linear correlation coefficients between quantitative features.</p>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-center text-xs">
              <thead className="bg-navy-900 text-slate-300">
                <tr>
                  <th className="p-2.5 text-left">Feature</th>
                  {analysis.correlation_matrix.columns.map((c) => (
                    <th key={c} className="p-2.5 text-[10px] font-mono truncate max-w-[80px]" title={c}>
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 font-mono text-[11px]">
                {analysis.correlation_matrix.columns.map((rowCol, rIdx) => (
                  <tr key={rowCol}>
                    <td className="p-2.5 text-left font-semibold text-slate-300">{rowCol}</td>
                    {analysis.correlation_matrix?.values[rIdx].map((val, cIdx) => {
                      const abs = Math.abs(val);
                      const isPositive = val > 0;
                      let bg = 'transparent';
                      if (abs > 0.6) {
                        bg = isPositive ? 'rgba(99, 102, 241, 0.4)' : 'rgba(244, 63, 94, 0.4)';
                      } else if (abs > 0.3) {
                        bg = isPositive ? 'rgba(99, 102, 241, 0.2)' : 'rgba(244, 63, 94, 0.2)';
                      }

                      return (
                        <td
                          key={cIdx}
                          style={{ backgroundColor: bg }}
                          className="p-2 text-slate-200"
                        >
                          {val.toFixed(2)}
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
    </div>
  );
};
