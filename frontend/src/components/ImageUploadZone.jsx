import React, { useRef, useState, useCallback } from 'react';
import { UploadCloud, Image as ImageIcon, X, FileImage } from 'lucide-react';

export default function ImageUploadZone({ selectedFile, preview, onFileSelect, onClear, disabled }) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  const handleDragIn = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) setIsDragging(true);
  }, [disabled]);

  const handleDragOut = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (disabled) return;
    if (e.dataTransfer.files?.length > 0) {
      const file = e.dataTransfer.files[0];
      if (file.type.startsWith('image/')) onFileSelect(file);
    }
  }, [disabled, onFileSelect]);

  const handleChange = (e) => {
    if (e.target.files?.length > 0) onFileSelect(e.target.files[0]);
  };

  if (selectedFile && preview) {
    return (
      <div className="glass-card p-4 animate-fade-in">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <FileImage className="w-4 h-4 text-accent-blue" />
            <span className="text-sm font-medium text-slate-200">Input Surface Image</span>
          </div>
          <button onClick={onClear}
            className="flex items-center gap-1 text-xs text-slate-500 hover:text-rose-400 transition-colors">
            <X className="w-3.5 h-3.5" /> Remove
          </button>
        </div>
        <div className="relative rounded-lg overflow-hidden border border-navy-700/60 bg-navy-950">
          <img src={preview} alt="Surface input" className="w-full h-auto max-h-[320px] object-contain mx-auto" />
        </div>
        <div className="mt-2 flex items-center justify-between text-xs text-slate-500 font-mono">
          <span className="truncate max-w-[200px]">{selectedFile.name}</span>
          <span>{(selectedFile.size / 1024).toFixed(1)} KB</span>
        </div>
      </div>
    );
  }

  return (
    <div
      onDragOver={handleDrag}
      onDragEnter={handleDragIn}
      onDragLeave={handleDragOut}
      onDrop={handleDrop}
      onClick={() => fileInputRef.current?.click()}
      className={`glass-card p-8 cursor-pointer transition-all duration-200 group
        ${isDragging ? 'border-accent-blue bg-accent-blue/5 shadow-lg shadow-accent-blue/10' : 'hover:border-navy-600'}
        ${disabled ? 'opacity-50 cursor-not-allowed' : ''}`}
    >
      <input ref={fileInputRef} type="file" accept="image/*" className="hidden" onChange={handleChange} />
      <div className="flex flex-col items-center gap-3 text-center">
        <div className={`p-4 rounded-2xl transition-all duration-200
          ${isDragging ? 'bg-accent-blue/15 text-accent-blue scale-110' : 'bg-navy-800 text-slate-400 group-hover:bg-navy-700 group-hover:text-slate-300'}`}>
          <UploadCloud className="w-8 h-8" />
        </div>
        <div>
          <p className="text-sm font-medium text-slate-200">Drop surface image here</p>
          <p className="text-xs text-slate-500 mt-1">or click to browse • PNG, JPEG, BMP • 256×256 recommended</p>
        </div>
      </div>
    </div>
  );
}
