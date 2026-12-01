import React from 'react';
import { Info, AlertCircle, CheckCircle2, FolderGit2 } from 'lucide-react';

export default function ArtifactStatusBanner({
  selectedModel,
  selectedCategory,
  artifactStatus,
}) {
  const currentCategoryStatus =
    artifactStatus &&
    artifactStatus[selectedModel] &&
    artifactStatus[selectedModel][selectedCategory];

  const hasArtifact = currentCategoryStatus?.has_artifact || false;
  const expectedLocation = `backend/weights/${selectedModel}/${selectedCategory}.pth`;

  if (hasArtifact) {
    return (
      <div className="bg-emerald-950/30 border border-emerald-500/30 rounded-xl p-4 flex items-start gap-3">
        <div className="p-1 rounded bg-emerald-500/10 text-emerald-400 mt-0.5">
          <CheckCircle2 className="w-5 h-5" />
        </div>
        <div>
          <h4 className="text-sm font-semibold text-emerald-300">
            Trained Model Artifact Ready
          </h4>
          <p className="text-xs text-emerald-400/80 mt-1">
            Valid weights detected for <strong className="text-white capitalize">{selectedCategory}</strong> using{' '}
            <strong className="text-white capitalize">{selectedModel}</strong>. Real inference is operational.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-slate-900/90 border border-amber-500/30 rounded-xl p-4 flex items-start gap-3.5">
      <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-400 mt-0.5">
        <FolderGit2 className="w-5 h-5" />
      </div>
      <div className="flex-1">
        <div className="flex items-center gap-2">
          <h4 className="text-sm font-semibold text-slate-200">
            Awaiting Trained Model Artifact
          </h4>
          <span className="text-[11px] px-2 py-0.5 rounded bg-amber-500/10 text-amber-300 border border-amber-500/20 font-mono">
            No Mocking
          </span>
        </div>
        <p className="text-xs text-slate-400 mt-1">
          Place your trained PyTorch model weights artifact at:
        </p>
        <div className="mt-2 bg-slate-950 px-3 py-1.5 rounded border border-slate-800 text-xs font-mono text-indigo-300 select-all">
          {expectedLocation}
        </div>
        <p className="text-[11px] text-slate-500 mt-2">
          Note: Mock ML predictions and fake anomaly scores are strictly disabled. The system will process actual model inference as soon as the weights artifact is supplied.
        </p>
      </div>
    </div>
  );
}
