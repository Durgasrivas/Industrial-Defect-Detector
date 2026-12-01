import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import DashboardPage from './components/DashboardPage';
import NewInspectionPage from './components/NewInspectionPage';
import InspectionHistoryPage from './components/InspectionHistoryPage';
import ModelAnalyticsPage from './components/ModelAnalyticsPage';
import { api } from './services/api';

const STORAGE_KEY = 'industrial_defect_inspections_v1';

export default function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    let mounted = true;
    const fetchHealth = async () => {
      try {
        const data = await api.getHealth();
        if (mounted) setHealth(data);
      } catch {
        if (mounted) setHealth(null);
      }
    };

    const syncHistory = async () => {
      try {
        const res = await api.getInspections({ limit: 100 });
        if (mounted && Array.isArray(res?.items) && res.items.length > 0) {
          setHistory(res.items);
          try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(res.items.slice(0, 50)));
          } catch {
            // Ignore localStorage quota limits when base64 payloads are large
          }
        }
      } catch {
        // Fallback to localStorage history when backend is offline
      }
    };

    fetchHealth();
    syncHistory();
    const interval = setInterval(fetchHealth, 15000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  const handleInspectionComplete = (newResult) => {
    setHistory((prev) => {
      const deduped = prev.filter((item) => item.id !== newResult.id);
      const updated = [newResult, ...deduped];
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(updated.slice(0, 50)));
      } catch {
        // Ignore storage quota overflow; SQLite backend stores full history
      }
      return updated;
    });
  };

  const handleClearHistory = async () => {
    if (window.confirm('Are you sure you want to clear all inspection history?')) {
      setHistory([]);
      try {
        localStorage.removeItem(STORAGE_KEY);
      } catch {
        // ignore
      }
      try {
        await api.clearInspections();
      } catch {
        // ignore if offline
      }
    }
  };

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col font-sans">
      {/* Fixed Sidebar */}
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        collapsed={sidebarCollapsed}
        onToggle={() => setSidebarCollapsed(!sidebarCollapsed)}
      />

      {/* Main Content Area */}
      <div
        className={`flex-1 flex flex-col transition-all duration-300 ease-in-out ${
          sidebarCollapsed ? 'ml-[68px]' : 'ml-[240px]'
        }`}
      >
        <Header health={health} activePage={activePage} />

        <main className="flex-1 p-6 max-w-7xl w-full mx-auto">
          {activePage === 'dashboard' && (
            <DashboardPage
              health={health}
              inspectionHistory={history}
              onNavigate={setActivePage}
            />
          )}

          {activePage === 'inspect' && (
            <NewInspectionPage
              onInspectionComplete={handleInspectionComplete}
            />
          )}

          {activePage === 'history' && (
            <InspectionHistoryPage
              history={history}
              onClearHistory={handleClearHistory}
              onSelectInspection={() => setActivePage('inspect')}
            />
          )}

          {activePage === 'analytics' && (
            <ModelAnalyticsPage />
          )}
        </main>
      </div>
    </div>
  );
}
