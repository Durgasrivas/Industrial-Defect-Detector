import React from 'react';
import {
  ShieldCheck, Activity, Eye, AlertTriangle, CheckCircle2,
  TrendingUp, Zap, BarChart3,
} from 'lucide-react';
import {
  ALL_CATEGORIES, IMAGE_AUC_SCORES, PIXEL_AUC_SCORES,
} from '../constants/mvtec';
import AucChart from './AucChart';

export default function DashboardPage({ health, inspectionHistory, onNavigate }) {
  const totalInspections = inspectionHistory.length;
  const defects = inspectionHistory.filter((r) => r.is_defective).length;
  const normals = totalInspections - defects;
  const defectRate = totalInspections > 0 ? ((defects / totalInspections) * 100).toFixed(1) : '0.0';

  const avgImageAUC = (
    Object.values(IMAGE_AUC_SCORES).reduce((a, b) => a + b, 0) /
    Object.values(IMAGE_AUC_SCORES).length
  ).toFixed(4);

  const avgPixelAUC = (
    Object.values(PIXEL_AUC_SCORES).reduce((a, b) => a + b, 0) /
    Object.values(PIXEL_AUC_SCORES).length
  ).toFixed(4);

  const aucChartData = ALL_CATEGORIES.map((cat) => ({
    name: cat.name,
    id: cat.id,
    type: cat.type,
    imageAUC: IMAGE_AUC_SCORES[cat.id] || 0,
    pixelAUC: PIXEL_AUC_SCORES[cat.id] || 0,
  }));

  const statCards = [
    { label: 'Total Inspections', value: totalInspections, icon: Eye, color: 'text-accent-blue', bg: 'bg-accent-blue/10' },
    { label: 'Defects Found', value: defects, icon: AlertTriangle, color: 'text-rose-400', bg: 'bg-rose-500/10' },
    { label: 'Normal Surfaces', value: normals, icon: CheckCircle2, color: 'text-emerald-400', bg: 'bg-emerald-500/10' },
    { label: 'Defect Rate', value: `${defectRate}%`, icon: Activity, color: 'text-amber-400', bg: 'bg-amber-500/10' },
  ];

  const recentInspections = inspectionHistory.slice(-5).reverse();

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Stats */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {statCards.map((stat) => {
          const Icon = stat.icon;
          return (
            <div key={stat.label} className="glass-card p-5 group hover:border-navy-600 transition-all">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">{stat.label}</span>
                <div className={`p-2 rounded-lg ${stat.bg}`}>
                  <Icon className={`w-4 h-4 ${stat.color}`} />
                </div>
              </div>
              <div className="stat-value">{stat.value}</div>
            </div>
          );
        })}
      </div>

      {/* Model Performance + Quick Actions + Recent */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Model card */}
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-4">
            <Zap className="w-4 h-4 text-accent-cyan" />
            <h3 className="text-sm font-semibold text-slate-200">Active Pipeline</h3>
          </div>
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Architecture</span>
              <span className="badge-info">PatchCore</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Backbone</span>
              <span className="text-xs text-slate-300 font-mono">WideResNet50</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Avg Image AUC</span>
              <span className="text-sm font-bold text-accent-cyan">{avgImageAUC}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Avg Pixel AUC</span>
              <span className="text-sm font-bold text-accent-blue">{avgPixelAUC}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Device</span>
              <span className="text-xs text-slate-300 font-mono">{health?.device?.toUpperCase() || 'CPU'}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">Loaded Categories</span>
              <span className="text-xs text-emerald-400 font-mono font-semibold">
                {health ? `${health.loaded_categories ?? 15} / ${health.categories_supported ?? 15}` : 'Offline'}
              </span>
            </div>
          </div>
        </div>

        {/* Quick Actions */}
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-4">
            <ShieldCheck className="w-4 h-4 text-accent-blue" />
            <h3 className="text-sm font-semibold text-slate-200">Quick Actions</h3>
          </div>
          <div className="space-y-2">
            <button onClick={() => onNavigate('inspect')}
              className="btn-primary w-full flex items-center justify-center gap-2">
              <Eye className="w-4 h-4" /> New Inspection
            </button>
            <button onClick={() => onNavigate('analytics')}
              className="btn-secondary w-full flex items-center justify-center gap-2">
              <BarChart3 className="w-4 h-4" /> View Model Analytics
            </button>
            <button onClick={() => onNavigate('history')}
              className="btn-secondary w-full flex items-center justify-center gap-2">
              <TrendingUp className="w-4 h-4" /> Inspection History
            </button>
          </div>
        </div>

        {/* Recent Inspections */}
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-4">
            <Activity className="w-4 h-4 text-accent-blue" />
            <h3 className="text-sm font-semibold text-slate-200">Recent Inspections</h3>
          </div>
          {recentInspections.length === 0 ? (
            <p className="text-xs text-slate-500 text-center py-6">No inspections yet. Start your first inspection above.</p>
          ) : (
            <div className="space-y-2">
              {recentInspections.map((item, i) => (
                <div key={i} className="flex items-center justify-between py-2 px-3 rounded-lg bg-navy-950/50 border border-navy-800/50">
                  <div className="flex items-center gap-2">
                    <span className={`w-2 h-2 rounded-full ${item.is_defective ? 'bg-rose-400' : 'bg-emerald-400'}`} />
                    <span className="text-xs text-slate-300 capitalize">{item.category}</span>
                  </div>
                  <span className="text-xs font-mono text-slate-400">{item.anomaly_score?.toFixed(2)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* AUC Performance Chart */}
      <div className="glass-card p-5">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-accent-blue" />
            <h3 className="text-sm font-semibold text-slate-200">PatchCore ROC-AUC Performance Across All 15 Categories</h3>
          </div>
          <span className="badge-info text-[10px]">Actual Model Evaluation</span>
        </div>
        <p className="text-xs text-slate-400 mb-4">
          Dual bar metric: Green/Blue bars represent image-level defect classification AUC, Indigo bars represent patch/pixel defect localization AUC.
        </p>

        <AucChart data={aucChartData} height={280} />
      </div>
    </div>
  );
}
