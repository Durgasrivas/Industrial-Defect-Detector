import React from 'react';
import { Play, AlertOctagon, CheckCircle2, Flame, AlertCircle } from 'lucide-react';

export default function InspectionViewer({
  selectedFile,
  inspectionResult,
  inspectionError,
  loading,
  onRunInspection,
  selectedCategory,
  selectedModel,
  hasArtifact,
}) {
  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 shadow-sm space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Inspection & Anomaly Heatmap
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            PyTorch inference engine output with pixel-level localization
          </p>
        </div>

        <button
          onClick={onRunInspection}
          disabled={!selectedFile || loading}
          className={`flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg text-sm font-semibold transition-all ${
            !selectedFile || loading
              ? 'bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700'
              : 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-lg shadow-indigo-600/20 active:scale-95'
          }`}
        >
          <Play className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          <span>{loading ? 'Evaluating Model...' : 'Run Defect Inspection'}</span>
        </button>
      </div>

      {/* When inspection error occurs (e.g. Artifact not yet loaded) */}
      {inspectionError && (
        <div className="p-4 rounded-xl bg-rose-950/30 border border-rose-500/30 text-rose-300 text-xs flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-rose-400 flex-shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-semibold text-rose-200">
              Inference Halted: Missing Model Artifact
            </div>
            <div className="text-rose-300/90 leading-relaxed">
              {inspectionError}
            </div>
            <div className="text-[11px] text-rose-400/80 pt-1">
              As required, mock ML predictions are disabled. Integrate your trained <code className="bg-rose-950/80 px-1 py-0.5 rounded text-white">{selectedModel}</code> weights for <code className="bg-rose-950/80 px-1 py-0.5 rounded text-white">{selectedCategory}</code> to receive real inspection scores.
            </div>
          </div>
        </div>
      )}

      {/* Inspection Output Display */}
      {inspectionResult ? (
        <div className="space-y-4">
          {/* Classification Status Header */}
          <div className={`p-4 rounded-xl border flex items-center justify-between ${
            inspectionResult.is_defective
              ? 'bg-rose-950/40 border-rose-500/40 text-rose-200'
              : 'bg-emerald-950/40 border-emerald-500/40 text-emerald-200'
          }`}>
            <div className="flex items-center gap-3">
              {inspectionResult.is_defective ? (
                <AlertOctagon className="w-7 h-7 text-rose-400" />
              ) : (
                <CheckCircle2 className="w-7 h-7 text-emerald-400" />
              )}
              <div>
                <div className="font-bold text-base tracking-wide uppercase">
                  {inspectionResult.is_defective ? 'DEFECT DETECTED (ANOMALY)' : 'NOMINAL (NO DEFECT)'}
                </div>
                <div className="text-xs opacity-80 mt-0.5 flex flex-wrap items-center gap-2">
                  <span>Category: <strong className="capitalize">{inspectionResult.category}</strong> • Architecture: <strong className="capitalize">{inspectionResult.model_type}</strong></span>
                  {inspectionResult.scoring_mode && (
                    <span className="px-1.5 py-0.5 text-[10px] rounded bg-slate-800/90 border border-slate-700/80 font-mono text-cyan-300">
                      Policy: {inspectionResult.scoring_mode === 'border_masked_topk' ? 'Border-Masked Top-5' : 'Full-Surface Max'}
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="text-right font-mono">
              <div className="text-xs opacity-75">Anomaly Score</div>
              <div className="text-lg font-bold">
                {inspectionResult.anomaly_score.toFixed(4)}{' '}
                <span className="text-xs font-normal opacity-70">
                  / {inspectionResult.threshold.toFixed(2)}
                </span>
              </div>
            </div>
          </div>

          {/* Visual Display Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Input Image */}
            <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
              <div className="text-xs font-medium text-slate-400 mb-2">Original Surface Image</div>
              <div className="aspect-square bg-slate-900 rounded-lg overflow-hidden flex items-center justify-center">
                {selectedFile && (
                  <img
                    src={URL.createObjectURL(selectedFile)}
                    alt="Original"
                    className="w-full h-full object-contain"
                  />
                )}
              </div>
            </div>

            {/* Heatmap Overlay */}
            <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
              <div className="text-xs font-medium text-slate-400 mb-2 flex items-center gap-1.5">
                <Flame className="w-3.5 h-3.5 text-amber-400" />
                <span>Defect Localization Anomaly Heatmap</span>
              </div>
              <div className="aspect-square bg-slate-900 rounded-lg overflow-hidden flex items-center justify-center">
                {inspectionResult.heatmap_base64 ? (
                  <img
                    src={`data:image/png;base64,${inspectionResult.heatmap_base64}`}
                    alt="Anomaly Heatmap"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <span className="text-xs text-slate-500">Heatmap unavailable</span>
                )}
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="border border-slate-800 rounded-xl p-8 text-center bg-slate-950/30">
          <div className="text-xs text-slate-500 max-w-md mx-auto">
            {selectedFile
              ? 'Image loaded. Click "Run Defect Inspection" above to trigger model inference.'
              : 'Upload a surface test image above and ensure the target model weights are placed in backend/weights.'}
          </div>
        </div>
      )}
    </div>
  );
}
