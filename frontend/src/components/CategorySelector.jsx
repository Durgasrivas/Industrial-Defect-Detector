import React, { useState } from 'react';
import { Layers, Box, CheckCircle2, CircleDashed } from 'lucide-react';
import { MVTEC_TEXTURES, MVTEC_OBJECTS } from '../constants/mvtec';

export default function CategorySelector({
  selectedCategory,
  onSelectCategory,
  artifactStatus,
  selectedModel,
}) {
  const [activeTab, setActiveTab] = useState('all'); // 'all', 'textures', 'objects'

  const getCategoryStatus = (catId) => {
    if (!artifactStatus || !artifactStatus[selectedModel]) return false;
    return artifactStatus[selectedModel][catId]?.has_artifact || false;
  };

  const renderCategoryButton = (cat) => {
    const isSelected = selectedCategory === cat.id;
    const hasArtifact = getCategoryStatus(cat.id);

    return (
      <button
        key={cat.id}
        onClick={() => onSelectCategory(cat.id)}
        className={`group relative text-left p-3.5 rounded-lg border transition-all duration-150 ${
          isSelected
            ? 'bg-indigo-600/15 border-indigo-500 text-white shadow-lg shadow-indigo-500/10 ring-1 ring-indigo-500'
            : 'bg-slate-900/60 border-slate-800 text-slate-300 hover:bg-slate-800/60 hover:border-slate-700'
        }`}
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="font-medium text-sm text-slate-200 group-hover:text-white capitalize">
              {cat.name}
            </div>
            <div className="text-xs text-slate-400 capitalize mt-0.5">
              {cat.type}
            </div>
          </div>
          <div className="mt-0.5">
            {hasArtifact ? (
              <span title="Trained weights available">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              </span>
            ) : (
              <span title="Weights awaiting integration">
                <CircleDashed className="w-4 h-4 text-slate-600 group-hover:text-slate-500" />
              </span>
            )}
          </div>
        </div>
      </button>
    );
  };

  const showTextures = activeTab === 'all' || activeTab === 'textures';
  const showObjects = activeTab === 'all' || activeTab === 'objects';

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 shadow-sm">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-2">
            <span>MVTec AD Categories</span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 font-mono">
              15 Categories
            </span>
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select industrial surface or manufactured component category
          </p>
        </div>

        {/* Tab Filters */}
        <div className="flex items-center gap-1 bg-slate-800/80 p-1 rounded-lg text-xs">
          <button
            onClick={() => setActiveTab('all')}
            className={`px-3 py-1 rounded-md transition-all ${
              activeTab === 'all'
                ? 'bg-indigo-600 text-white font-medium shadow'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            All (15)
          </button>
          <button
            onClick={() => setActiveTab('textures')}
            className={`px-3 py-1 rounded-md transition-all flex items-center gap-1.5 ${
              activeTab === 'textures'
                ? 'bg-indigo-600 text-white font-medium shadow'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3 h-3" />
            Textures (5)
          </button>
          <button
            onClick={() => setActiveTab('objects')}
            className={`px-3 py-1 rounded-md transition-all flex items-center gap-1.5 ${
              activeTab === 'objects'
                ? 'bg-indigo-600 text-white font-medium shadow'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Box className="w-3 h-3" />
            Objects (10)
          </button>
        </div>
      </div>

      <div className="space-y-4">
        {showTextures && (
          <div>
            <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2 flex items-center gap-1.5">
              <Layers className="w-3 h-3 text-indigo-400" />
              <span>Surface Textures ({MVTEC_TEXTURES.length})</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2.5">
              {MVTEC_TEXTURES.map(renderCategoryButton)}
            </div>
          </div>
        )}

        {showObjects && (
          <div>
            <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2 flex items-center gap-1.5">
              <Box className="w-3 h-3 text-cyan-400" />
              <span>Manufactured Objects ({MVTEC_OBJECTS.length})</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2.5">
              {MVTEC_OBJECTS.map(renderCategoryButton)}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
