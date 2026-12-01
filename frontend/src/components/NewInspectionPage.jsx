import React, { useState } from 'react';
import {
  ShieldAlert, ShieldCheck, Cpu, ArrowRight, Loader2,
  RefreshCw, CheckCircle2, AlertTriangle, Info, Download, Layers
} from 'lucide-react';
import ImageUploadZone from './ImageUploadZone';
import {
  ALL_CATEGORIES,
  MODEL_OPTIONS,
  CATEGORY_THRESHOLDS,
  CATEGORY_SCORING_MODES,
} from '../constants/mvtec';
import { api } from '../services/api';

export default function NewInspectionPage({ onInspectionComplete }) {
  const [selectedCategory, setSelectedCategory] = useState('bottle');
  const [selectedModel, setSelectedModel] = useState('patchcore');
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [uploadProgress, setUploadProgress] = useState(0);

  const activeCategoryMeta = ALL_CATEGORIES.find((c) => c.id === selectedCategory);
  const activeThreshold = CATEGORY_THRESHOLDS[selectedCategory] || 20.0;
  const activeScoringMode = CATEGORY_SCORING_MODES[selectedCategory] || 'original';

  const handleFileSelect = (selectedFile) => {
    setFile(selectedFile);
    setError(null);
    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
  };

  const handleClearFile = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const handleInspect = async () => {
    if (!file) {
      setError('Please select or drop an image first.');
      return;
    }
    setLoading(true);
    setError(null);
    setUploadProgress(0);

    try {
      const response = await api.inspectSurface(
        selectedModel,
        selectedCategory,
        file,
        (progressEvent) => {
          if (progressEvent.total) {
            setUploadProgress(Math.round((progressEvent.loaded * 100) / progressEvent.total));
          }
        }
      );

      const enrichedResult = {
        ...response,
        id: `insp-${Date.now()}`,
        timestamp: new Date().toISOString(),
        category: selectedCategory,
        model_type: selectedModel,
        original_preview: previewUrl,
        filename: file.name,
      };

      setResult(enrichedResult);
      if (onInspectionComplete) {
        onInspectionComplete(enrichedResult);
      }
    } catch (err) {
      console.error('Inspection failed:', err);
      const detail = err.response?.data?.detail || err.message || 'Inspection failed.';
      setError(detail);
    } finally {
      setLoading(false);
    }
  };

  const downloadImage = (base64Data, filename) => {
    const link = document.createElement('a');
    link.href = `data:image/png;base64,${base64Data}`;
    link.download = filename;
    link.click();
  };

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Top Banner / Selection Bar */}
      <div className="glass-card p-5">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {/* Category Dropdown */}
          <div>
            <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
              Product Category (15 MVTec AD)
            </label>
            <div className="relative">
              <select
                value={selectedCategory}
                onChange={(e) => {
                  setSelectedCategory(e.target.value);
                  setResult(null);
                }}
                className="input-field appearance-none cursor-pointer pr-10 font-medium"
              >
                <optgroup label="Textures (5 categories)">
                  {ALL_CATEGORIES.filter((c) => c.type === 'texture').map((cat) => (
                    <option key={cat.id} value={cat.id}>
                      {cat.icon} {cat.name} ({cat.type})
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Objects (10 categories)">
                  {ALL_CATEGORIES.filter((c) => c.type === 'object').map((cat) => (
                    <option key={cat.id} value={cat.id}>
                      {cat.icon} {cat.name} ({cat.type})
                    </option>
                  ))}
                </optgroup>
              </select>
              <div className="pointer-events-none absolute inset-y-0 right-0 flex items-center px-3 text-slate-400 text-xs">
                ▼
              </div>
            </div>
            {activeCategoryMeta && (
              <p className="text-[11px] text-slate-400 mt-1.5 flex items-center gap-1">
                <Info className="w-3 h-3 text-accent-blue" />
                {activeCategoryMeta.description}
              </p>
            )}
          </div>

          {/* Model Selector */}
          <div>
            <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
              Anomaly Detector Model
            </label>
            <div className="grid grid-cols-2 gap-2">
              {MODEL_OPTIONS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedModel(m.id)}
                  className={`p-2.5 rounded-lg border text-left transition-all ${
                    selectedModel === m.id
                      ? 'bg-accent-blue/15 border-accent-blue text-white shadow-sm shadow-accent-blue/20'
                      : 'bg-navy-900 border-navy-700 text-slate-400 hover:border-navy-600'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold">{m.shortName}</span>
                    <span
                      className={`text-[9px] px-1.5 py-0.2 rounded font-mono ${
                        m.available ? 'bg-emerald-500/20 text-emerald-400' : 'bg-slate-700 text-slate-400'
                      }`}
                    >
                      {m.available ? 'Ready' : 'Pending'}
                    </span>
                  </div>
                  <p className="text-[10px] text-slate-400 mt-1 line-clamp-1">{m.badge}</p>
                </button>
              ))}
            </div>
          </div>

          {/* Model & Category Specs */}
          <div className="p-3 rounded-lg bg-navy-950/70 border border-navy-800 flex flex-col justify-between gap-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Decision Threshold:</span>
              <span className="font-mono text-accent-cyan font-semibold">{activeThreshold.toFixed(2)}</span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Scoring Policy:</span>
              <span className="font-mono text-blue-300 text-[11px]">
                {activeScoringMode === 'border_masked_topk' ? 'Border-Masked Top-5' : 'Full-Surface Max'}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Feature Extractor:</span>
              <span className="font-mono text-slate-300">WideResNet50</span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">PatchCore Bank:</span>
              <span className="font-mono text-emerald-400">5000 × 1024</span>
            </div>
          </div>
        </div>
      </div>

      {/* Upload & Action */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-4">
          <ImageUploadZone
            selectedFile={file}
            preview={previewUrl}
            onFileSelect={handleFileSelect}
            onClear={handleClearFile}
            disabled={loading}
          />

          {error && (
            <div className="p-4 rounded-lg bg-rose-500/10 border border-rose-500/30 flex items-start gap-3 text-rose-300 text-xs">
              <AlertTriangle className="w-4 h-4 text-rose-400 flex-shrink-0 mt-0.5" />
              <div className="flex-1">
                <p className="font-semibold">Inspection Error</p>
                <p className="mt-0.5 text-rose-300/90">{error}</p>
              </div>
            </div>
          )}
        </div>

        {/* Action Panel */}
        <div className="glass-card p-5 flex flex-col justify-between space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-200 mb-2 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-accent-blue" />
              Inference Controller
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Upload a test surface image. The image is preprocessed (256×256), passed through WideResNet50 feature extractor, and tested against the {activeCategoryMeta?.name || selectedCategory} nominal memory bank using patch-level nearest-neighbour distance.
            </p>
          </div>

          <div className="space-y-3">
            {loading && (
              <div className="space-y-1.5">
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>Running PatchCore inference...</span>
                  <span>{uploadProgress > 0 && uploadProgress < 100 ? `${uploadProgress}%` : ''}</span>
                </div>
                <div className="w-full bg-navy-800 rounded-full h-1.5 overflow-hidden">
                  <div
                    className="bg-accent-blue h-full rounded-full transition-all duration-300 animate-pulse"
                    style={{ width: `${Math.max(uploadProgress, 60)}%` }}
                  />
                </div>
              </div>
            )}

            <button
              onClick={handleInspect}
              disabled={!file || loading}
              className="btn-primary w-full flex items-center justify-center gap-2 py-3"
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Analyzing Surface...
                </>
              ) : (
                <>
                  Run Inspection
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>

            {result && (
              <button
                onClick={handleClearFile}
                className="btn-secondary w-full flex items-center justify-center gap-2 text-xs py-2"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                New Image
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Results Display: Original Image, Anomaly Heatmap, Overlay side-by-side */}
      {result && (
        <div className="space-y-6 animate-slide-up">
          {/* Status Metric Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div
              className={`glass-card p-4 border-l-4 ${
                result.is_defective ? 'border-l-rose-500 bg-rose-500/5' : 'border-l-emerald-500 bg-emerald-500/5'
              }`}
            >
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Classification</span>
              <div className="mt-1 flex items-center gap-2">
                {result.is_defective ? (
                  <>
                    <ShieldAlert className="w-6 h-6 text-rose-400" />
                    <div>
                      <span className="text-xl font-bold text-rose-400">DEFECTIVE</span>
                      <p className="text-[10px] text-slate-400">Surface anomaly detected</p>
                    </div>
                  </>
                ) : (
                  <>
                    <ShieldCheck className="w-6 h-6 text-emerald-400" />
                    <div>
                      <span className="text-xl font-bold text-emerald-400">NORMAL</span>
                      <p className="text-[10px] text-slate-400">Within nominal tolerance</p>
                    </div>
                  </>
                )}
              </div>
            </div>

            <div className="glass-card p-4">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Anomaly Score</span>
              <div className="mt-1">
                <span className={`text-2xl font-mono font-bold ${result.is_defective ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {result.anomaly_score.toFixed(4)}
                </span>
                <p className="text-[10px] text-slate-400 font-mono mt-0.5">
                  {result.scoring_mode === 'border_masked_topk'
                    ? '⚡ Border-Masked Top-5'
                    : result.scoring_mode === 'original'
                    ? '🎯 Full-Surface Max'
                    : result.scoring_mode || 'PatchCore distance'}
                </p>
              </div>
            </div>

            <div className="glass-card p-4">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Decision Threshold</span>
              <div className="mt-1">
                <span className="text-2xl font-mono font-bold text-slate-300">
                  {result.threshold.toFixed(2)}
                </span>
                <p className="text-[10px] text-slate-500">
                  {result.scoring_mode === 'border_masked_topk'
                    ? 'P95 calibrated (border-masked)'
                    : 'Nominal centroid (unmasked max)'}
                  {result.inference_time_ms != null ? ` • ${result.inference_time_ms.toFixed(0)} ms` : ''}
                </p>
              </div>
            </div>

            <div className="glass-card p-4">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Anomaly Margin</span>
              <div className="mt-1">
                {(() => {
                  const margin = result.anomaly_score - result.threshold;
                  const isPositive = margin > 0;
                  return (
                    <>
                      <span
                        className={`text-2xl font-mono font-bold ${
                          isPositive ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {isPositive ? `+${margin.toFixed(2)}` : margin.toFixed(2)}
                      </span>
                      <p className="text-[10px] text-slate-500">
                        {isPositive ? 'Exceeds threshold' : 'Below threshold'}
                      </p>
                    </>
                  );
                })()}
              </div>
            </div>
          </div>

          {/* Tri-View: Original Image, Heatmap, Overlay Side by Side */}
          <div className="glass-card p-5">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <Layers className="w-5 h-5 text-accent-blue" />
                <h3 className="text-sm font-semibold text-white">Visual Defect Localization (Side-by-Side)</h3>
              </div>
              <div className="flex items-center gap-2">
                {result.heatmap_base64 && (
                  <button
                    onClick={() => downloadImage(result.heatmap_base64, `${result.category}-heatmap.png`)}
                    className="btn-secondary text-xs flex items-center gap-1.5 py-1.5 px-3"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Heatmap
                  </button>
                )}
                {result.overlay_base64 && (
                  <button
                    onClick={() => downloadImage(result.overlay_base64, `${result.category}-overlay.png`)}
                    className="btn-secondary text-xs flex items-center gap-1.5 py-1.5 px-3"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Overlay
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* 1. Original Image */}
              <div className="bg-navy-950 rounded-xl p-3 border border-navy-800">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-slate-300">1. Original Input Image</span>
                  <span className="text-[10px] text-slate-500 font-mono">256×256</span>
                </div>
                <div className="relative aspect-square rounded-lg overflow-hidden border border-navy-800 bg-black flex items-center justify-center">
                  <img
                    src={previewUrl}
                    alt="Original"
                    className="w-full h-full object-contain"
                  />
                </div>
                <p className="text-[11px] text-slate-400 mt-2 text-center">Unprocessed input surface inspection sample</p>
              </div>

              {/* 2. Anomaly Heatmap */}
              <div className="bg-navy-950 rounded-xl p-3 border border-navy-800">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-slate-300">2. Anomaly Heatmap</span>
                  <span className="badge-info text-[10px]">Jet Colormap</span>
                </div>
                <div className="relative aspect-square rounded-lg overflow-hidden border border-navy-800 bg-black flex items-center justify-center">
                  {result.heatmap_base64 ? (
                    <img
                      src={`data:image/png;base64,${result.heatmap_base64}`}
                      alt="Heatmap"
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <div className="text-xs text-slate-500">No heatmap available</div>
                  )}
                </div>
                <p className="text-[11px] text-slate-400 mt-2 text-center">
                  Gaussian-smoothed patch-level anomaly score map
                </p>
              </div>

              {/* 3. Inspection Overlay */}
              <div className="bg-navy-950 rounded-xl p-3 border border-navy-800">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-slate-300">3. Alpha-Blended Overlay</span>
                  <span className="badge-warning text-[10px]">α = 0.45</span>
                </div>
                <div className="relative aspect-square rounded-lg overflow-hidden border border-navy-800 bg-black flex items-center justify-center">
                  {result.overlay_base64 ? (
                    <img
                      src={`data:image/png;base64,${result.overlay_base64}`}
                      alt="Overlay"
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <div className="text-xs text-slate-500">No overlay available</div>
                  )}
                </div>
                <p className="text-[11px] text-slate-400 mt-2 text-center">
                  Defect localization superimposed on input surface
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
