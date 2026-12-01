import React from 'react';
import { ShieldCheck, Cpu, HardDrive, AlertCircle } from 'lucide-react';

export default function Navbar({ health, device, activeCategory, activeModel }) {
  const isConnected = !!health;

  return (
    <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur sticky top-0 z-50 px-6 py-4">
      <div className="max-w-7xl mx-auto flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400">
            <ShieldCheck className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-semibold text-white tracking-tight">
                Industrial Surface-Defect Detector
              </h1>
              <span className="text-xs px-2 py-0.5 rounded bg-indigo-500/10 text-indigo-300 border border-indigo-500/20 font-mono">
                MVTec AD (15 Categories)
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Unsupervised Anomaly Detection • Autoencoder & PatchCore Architectures
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono">
          {/* Backend Connection Badge */}
          <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md border ${
            isConnected
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
              : 'bg-rose-500/10 border-rose-500/30 text-rose-400'
          }`}>
            <span className={`w-2 h-2 rounded-full ${isConnected ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'}`} />
            <span>{isConnected ? 'Backend Online' : 'Connecting to Backend...'}</span>
          </div>

          {/* Compute Device */}
          <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-md border bg-slate-800/80 border-slate-700 text-slate-300">
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>PyTorch: {device?.toUpperCase() || 'CPU'}</span>
          </div>

          {/* Active Config */}
          <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-md border bg-slate-800/80 border-slate-700 text-slate-300">
            <HardDrive className="w-3.5 h-3.5 text-amber-400" />
            <span className="capitalize">{activeModel} • {activeCategory}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
