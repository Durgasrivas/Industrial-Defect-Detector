import React from 'react';
import {
  LayoutDashboard, Search, History, BarChart3,
  ShieldCheck, ChevronLeft, ChevronRight,
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'inspect', label: 'New Inspection', icon: Search },
  { id: 'history', label: 'Inspection History', icon: History },
  { id: 'analytics', label: 'Model Analytics', icon: BarChart3 },
];

export default function Sidebar({ activePage, onNavigate, collapsed, onToggle }) {
  return (
    <aside
      className={`fixed left-0 top-0 h-screen z-40 flex flex-col
        bg-navy-900/80 backdrop-blur-xl border-r border-navy-700/40
        transition-all duration-300 ease-in-out
        ${collapsed ? 'w-[68px]' : 'w-[240px]'}`}
    >
      {/* Logo */}
      <div className="flex items-center gap-3 px-4 h-16 border-b border-navy-700/40">
        <div className="p-2 rounded-lg bg-gradient-to-br from-accent-blue/20 to-accent-indigo/20 border border-accent-blue/20">
          <ShieldCheck className="w-5 h-5 text-accent-blue" />
        </div>
        {!collapsed && (
          <div className="animate-fade-in">
            <h1 className="text-sm font-bold text-white tracking-tight">DefectAI</h1>
            <p className="text-[10px] text-slate-500 font-mono">MVTec AD • v0.1</p>
          </div>
        )}
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              title={collapsed ? item.label : undefined}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium
                transition-all duration-150 group
                ${isActive
                  ? 'bg-accent-blue/15 text-accent-blue border border-accent-blue/20 shadow-sm shadow-accent-blue/10'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-navy-800/60 border border-transparent'
                }`}
            >
              <Icon className={`w-[18px] h-[18px] flex-shrink-0 ${isActive ? 'text-accent-blue' : 'text-slate-500 group-hover:text-slate-300'}`} />
              {!collapsed && <span className="animate-fade-in">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      {/* Collapse Toggle */}
      <div className="px-3 py-3 border-t border-navy-700/40">
        <button
          onClick={onToggle}
          className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg
            text-xs text-slate-500 hover:text-slate-300 hover:bg-navy-800/60 transition-all"
        >
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <><ChevronLeft className="w-4 h-4" /><span>Collapse</span></>}
        </button>
      </div>
    </aside>
  );
}
