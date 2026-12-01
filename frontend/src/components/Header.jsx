import React from 'react';
import { Cpu, Activity, Wifi, WifiOff } from 'lucide-react';

export default function Header({ health, activePage }) {
  const isOnline = !!health;
  const pageLabels = {
    dashboard: 'Dashboard Overview',
    inspect: 'New Surface Inspection',
    history: 'Inspection History',
    analytics: 'Model Analytics & Performance',
  };

  return (
    <header className="sticky top-0 z-30 h-16 flex items-center justify-between px-6
      bg-navy-950/80 backdrop-blur-xl border-b border-navy-700/30">
      <div>
        <h2 className="text-base font-semibold text-white">{pageLabels[activePage] || 'Dashboard'}</h2>
        <p className="text-xs text-slate-500">Industrial Surface-Defect Detection System</p>
      </div>

      <div className="flex items-center gap-3">
        <div className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-mono border
          ${isOnline
            ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-400'
            : 'bg-rose-500/10 border-rose-500/20 text-rose-400'}`}>
          <span className={`w-1.5 h-1.5 rounded-full ${isOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'}`} />
          {isOnline ? <Wifi className="w-3 h-3" /> : <WifiOff className="w-3 h-3" />}
          <span>{isOnline ? 'API Online' : 'Offline'}</span>
        </div>

        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-mono
          border border-navy-700 bg-navy-900/50 text-slate-400">
          <Cpu className="w-3 h-3 text-accent-blue" />
          <span>PyTorch {health?.device?.toUpperCase() || 'CPU'}</span>
        </div>

        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-mono
          border border-navy-700 bg-navy-900/50 text-slate-400">
          <Activity className="w-3 h-3 text-accent-cyan" />
          <span>15 Categories</span>
        </div>
      </div>
    </header>
  );
}
