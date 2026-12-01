import React from 'react';
import { Cpu, Network, CheckCircle, AlertTriangle } from 'lucide-react';
import { MODEL_OPTIONS } from '../constants/mvtec';

export default function ModelSelector({
  selectedModel,
  onSelectModel,
  selectedCategory,
  artifactStatus,
}) {
  const isArtifactAvailable = (modelId) => {
    if (!artifactStatus || !artifactStatus[modelId]) return false;
    return artifactStatus[modelId][selectedCategory]?.has_artifact || false;
  };

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Anomaly Detection Architecture
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Choose between patch-embedding memory banks or reconstruction autoencoders
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
        {MODEL_OPTIONS.map((model) => {
          const isSelected = selectedModel === model.id;
          const hasArtifact = isArtifactAvailable(model.id);

          return (
            <div
              key={model.id}
              onClick={() => onSelectModel(model.id)}
              className={`cursor-pointer p-4 rounded-lg border transition-all ${
                isSelected
                  ? 'bg-slate-850 border-indigo-500 shadow-md ring-1 ring-indigo-500'
                  : 'bg-slate-900/60 border-slate-800 hover:border-slate-700 hover:bg-slate-800/40'
              }`}
            >
              <div className="flex items-start justify-between gap-3 mb-2">
                <div className="flex items-center gap-2.5">
                  <div className={`p-2 rounded-md ${
                    isSelected ? 'bg-indigo-500/20 text-indigo-400' : 'bg-slate-800 text-slate-400'
                  }`}>
                    {model.id === 'patchcore' ? (
                      <Network className="w-5 h-5" />
                    ) : (
                      <Cpu className="w-5 h-5" />
                    )}
                  </div>
                  <div>
                    <div className="font-semibold text-slate-100 text-sm flex items-center gap-2">
                      <span>{model.name}</span>
                      <span className="text-[10px] px-1.5 py-0.2 rounded bg-slate-800 text-slate-400 font-normal">
                        {model.badge}
                      </span>
                    </div>
                    <div className="text-xs text-slate-400 mt-1 line-clamp-2">
                      {model.description}
                    </div>
                  </div>
                </div>
              </div>

              {/* Artifact Status for Selected Category */}
              <div className="mt-3 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-400">
                  Weight Artifact ({selectedCategory}.pth):
                </span>
                {hasArtifact ? (
                  <span className="flex items-center gap-1.5 text-emerald-400 font-medium">
                    <CheckCircle className="w-3.5 h-3.5" />
                    Artifact Loaded
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-amber-400/90">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    Awaiting Artifact
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
