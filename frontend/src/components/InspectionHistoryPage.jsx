import React, { useState } from 'react';
import {
  History, ShieldCheck, ShieldAlert, Filter, Trash2,
  Download, Calendar, Eye, FileText, CheckCircle2, AlertTriangle, Layers
} from 'lucide-react';
import { ALL_CATEGORIES } from '../constants/mvtec';

export default function InspectionHistoryPage({ history, onClearHistory, onSelectInspection }) {
  const [filterCategory, setFilterCategory] = useState('all');
  const [filterStatus, setFilterStatus] = useState('all');
  const [selectedItem, setSelectedItem] = useState(null);

  const filteredHistory = history.filter((item) => {
    if (filterCategory !== 'all' && item.category !== filterCategory) return false;
    if (filterStatus === 'defective' && !item.is_defective) return false;
    if (filterStatus === 'normal' && item.is_defective) return false;
    return true;
  });

  const exportHistoryJSON = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(history, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', dataStr);
    downloadAnchor.setAttribute('download', `inspection-history-${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const exportHistoryCSV = () => {
    if (history.length === 0) return;
    const headers = ['Timestamp', 'Category', 'Model', 'Status', 'Anomaly Score', 'Threshold', 'Defective'];
    const rows = history.map((h) => [
      h.timestamp || '',
      h.category || '',
      h.model_type || '',
      h.prediction || (h.is_defective ? 'defective' : 'normal'),
      h.anomaly_score != null ? h.anomaly_score.toFixed(4) : '',
      h.threshold != null ? h.threshold.toFixed(2) : '',
      h.is_defective ? 'TRUE' : 'FALSE',
    ]);
    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `inspection-history-${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header Controls */}
      <div className="glass-card p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-lg bg-accent-blue/10 border border-accent-blue/20">
              <History className="w-5 h-5 text-accent-blue" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-white">Surface Inspection Log</h3>
              <p className="text-xs text-slate-400">
                {history.length} total inspections recorded across session
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Filter by Category */}
            <select
              value={filterCategory}
              onChange={(e) => setFilterCategory(e.target.value)}
              className="bg-navy-900 border border-navy-700 text-slate-300 rounded-lg text-xs px-3 py-2"
            >
              <option value="all">All Categories</option>
              {ALL_CATEGORIES.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.icon} {c.name}
                </option>
              ))}
            </select>

            {/* Filter by Status */}
            <select
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
              className="bg-navy-900 border border-navy-700 text-slate-300 rounded-lg text-xs px-3 py-2"
            >
              <option value="all">All Statuses</option>
              <option value="defective">Defective Only</option>
              <option value="normal">Normal Only</option>
            </select>

            {history.length > 0 && (
              <>
                <button
                  onClick={exportHistoryCSV}
                  className="btn-secondary text-xs flex items-center gap-1.5 py-2 px-3"
                  title="Export CSV"
                >
                  <Download className="w-3.5 h-3.5" /> CSV
                </button>
                <button
                  onClick={exportHistoryJSON}
                  className="btn-secondary text-xs flex items-center gap-1.5 py-2 px-3"
                  title="Export JSON"
                >
                  <FileText className="w-3.5 h-3.5" /> JSON
                </button>
                <button
                  onClick={onClearHistory}
                  className="p-2 text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 rounded-lg border border-navy-700 transition-colors"
                  title="Clear history"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </>
            )}
          </div>
        </div>
      </div>

      {/* History Table or Empty State */}
      {filteredHistory.length === 0 ? (
        <div className="glass-card p-12 text-center">
          <div className="inline-flex p-4 rounded-2xl bg-navy-800 text-slate-500 mb-3">
            <History className="w-8 h-8" />
          </div>
          <h4 className="text-sm font-semibold text-slate-300">No inspections recorded yet</h4>
          <p className="text-xs text-slate-500 max-w-sm mx-auto mt-1">
            Perform an inspection on the "New Inspection" tab using the PatchCore model. Results will appear here automatically.
          </p>
        </div>
      ) : (
        <div className="glass-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-navy-950/80 text-slate-400 font-semibold border-b border-navy-700/60 uppercase tracking-wider text-[10px]">
                <tr>
                  <th className="py-3 px-4">Preview</th>
                  <th className="py-3 px-4">Timestamp</th>
                  <th className="py-3 px-4">Category</th>
                  <th className="py-3 px-4">Model</th>
                  <th className="py-3 px-4">Classification</th>
                  <th className="py-3 px-4">Anomaly Score</th>
                  <th className="py-3 px-4">Threshold</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-800/60 font-mono text-slate-300">
                {filteredHistory.map((item, idx) => (
                  <tr key={item.id || idx} className="hover:bg-navy-800/40 transition-colors">
                    <td className="py-2.5 px-4">
                      <div className="w-10 h-10 rounded-lg bg-navy-950 overflow-hidden border border-navy-700/80 flex items-center justify-center">
                        {item.overlay_base64 ? (
                          <img
                            src={`data:image/png;base64,${item.overlay_base64}`}
                            alt="Overlay thumb"
                            className="w-full h-full object-cover"
                          />
                        ) : item.original_preview ? (
                          <img
                            src={item.original_preview}
                            alt="Input thumb"
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <Layers className="w-4 h-4 text-slate-600" />
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-4 text-slate-400 font-sans text-xs">
                      {item.timestamp ? new Date(item.timestamp).toLocaleTimeString() : 'N/A'}
                    </td>
                    <td className="py-2.5 px-4 font-sans font-medium capitalize text-slate-200">
                      {item.category}
                    </td>
                    <td className="py-2.5 px-4 font-sans uppercase text-[11px] text-slate-400">
                      {item.model_type}
                    </td>
                    <td className="py-2.5 px-4 font-sans">
                      {item.is_defective ? (
                        <span className="badge-danger">DEFECTIVE</span>
                      ) : (
                        <span className="badge-success">NORMAL</span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 font-bold text-slate-100">
                      {item.anomaly_score?.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-4 text-slate-400">
                      {item.threshold?.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-sans">
                      <button
                        onClick={() => setSelectedItem(item)}
                        className="px-2.5 py-1 rounded bg-navy-800 hover:bg-navy-700 text-slate-300 text-xs inline-flex items-center gap-1 transition-all"
                      >
                        <Eye className="w-3 h-3 text-accent-blue" /> View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Detail Modal */}
      {selectedItem && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm animate-fade-in">
          <div className="glass-card max-w-3xl w-full p-6 max-h-[90vh] overflow-y-auto space-y-4 border border-navy-600">
            <div className="flex items-center justify-between pb-3 border-b border-navy-700">
              <div className="flex items-center gap-2">
                <span className="text-base font-bold text-white capitalize">{selectedItem.category} Inspection</span>
                {selectedItem.is_defective ? (
                  <span className="badge-danger">DEFECTIVE</span>
                ) : (
                  <span className="badge-success">NORMAL</span>
                )}
              </div>
              <button
                onClick={() => setSelectedItem(null)}
                className="text-slate-400 hover:text-white text-lg font-bold px-2"
              >
                ✕
              </button>
            </div>

            {/* Metrics */}
            <div className="grid grid-cols-3 gap-3">
              <div className="p-3 rounded-lg bg-navy-950 border border-navy-800">
                <span className="text-[10px] text-slate-500 uppercase">Anomaly Score</span>
                <p className="text-lg font-mono font-bold text-accent-cyan">
                  {selectedItem.anomaly_score?.toFixed(4)}
                </p>
              </div>
              <div className="p-3 rounded-lg bg-navy-950 border border-navy-800">
                <span className="text-[10px] text-slate-500 uppercase">Threshold</span>
                <p className="text-lg font-mono font-bold text-slate-300">
                  {selectedItem.threshold?.toFixed(2)}
                </p>
              </div>
              <div className="p-3 rounded-lg bg-navy-950 border border-navy-800">
                <span className="text-[10px] text-slate-500 uppercase">Model</span>
                <p className="text-lg font-sans font-bold text-slate-300 uppercase text-xs pt-1">
                  {selectedItem.model_type}
                </p>
              </div>
            </div>

            {/* Tri-View Images */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {selectedItem.heatmap_base64 && (
                <div>
                  <p className="text-xs font-semibold text-slate-300 mb-1">Anomaly Heatmap</p>
                  <img
                    src={`data:image/png;base64,${selectedItem.heatmap_base64}`}
                    alt="Heatmap"
                    className="rounded-lg border border-navy-700 w-full"
                  />
                </div>
              )}
              {selectedItem.overlay_base64 && (
                <div>
                  <p className="text-xs font-semibold text-slate-300 mb-1">Defect Overlay</p>
                  <img
                    src={`data:image/png;base64,${selectedItem.overlay_base64}`}
                    alt="Overlay"
                    className="rounded-lg border border-navy-700 w-full"
                  />
                </div>
              )}
            </div>

            <div className="pt-2 flex justify-end">
              <button
                onClick={() => setSelectedItem(null)}
                className="btn-secondary text-xs px-4 py-2"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
