import React, { useState } from 'react';

export default function AucChart({ data, height = 300 }) {
  const [hoveredIndex, setHoveredIndex] = useState(null);

  const paddingLeft = 50;
  const paddingRight = 20;
  const paddingTop = 25;
  const paddingBottom = 65;
  const chartWidth = 780;
  const chartHeight = height;

  const innerWidth = chartWidth - paddingLeft - paddingRight;
  const innerHeight = chartHeight - paddingTop - paddingBottom;

  const minY = 0.5;
  const maxY = 1.0;
  const yRange = maxY - minY;

  const getY = (val) => {
    const clamped = Math.max(minY, Math.min(maxY, val));
    return paddingTop + innerHeight - ((clamped - minY) / yRange) * innerHeight;
  };

  const barGroupWidth = innerWidth / data.length;
  const barWidth = Math.max(8, barGroupWidth * 0.35);

  const yTicks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

  return (
    <div className="w-full overflow-x-auto">
      <div className="relative min-w-[700px]">
        <svg
          viewBox={`0 0 ${chartWidth} ${chartHeight}`}
          className="w-full h-auto font-sans"
          style={{ maxHeight: `${height}px` }}
        >
          {/* Grid lines & Y-axis labels */}
          {yTicks.map((tick) => {
            const y = getY(tick);
            return (
              <g key={tick}>
                <line
                  x1={paddingLeft}
                  y1={y}
                  x2={chartWidth - paddingRight}
                  y2={y}
                  stroke="#1a2d5a"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
                <text
                  x={paddingLeft - 8}
                  y={y + 4}
                  fill="#64748b"
                  fontSize="10"
                  textAnchor="end"
                  fontFamily="monospace"
                >
                  {tick.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Baseline guide at 0.90 */}
          <line
            x1={paddingLeft}
            y1={getY(0.9)}
            x2={chartWidth - paddingRight}
            y2={getY(0.9)}
            stroke="#3a86ff"
            strokeDasharray="4 2"
            strokeWidth="0.8"
            strokeOpacity="0.4"
          />

          {/* Bars */}
          {data.map((item, idx) => {
            const groupX = paddingLeft + idx * barGroupWidth;
            const centerX = groupX + barGroupWidth / 2;
            const bar1X = centerX - barWidth - 1;
            const bar2X = centerX + 1;

            const bar1Y = getY(item.imageAUC);
            const bar1H = Math.max(2, getY(minY) - bar1Y);

            const bar2Y = getY(item.pixelAUC);
            const bar2H = Math.max(2, getY(minY) - bar2Y);

            const isHovered = hoveredIndex === idx;

            // Image AUC color
            const imgColor = item.imageAUC >= 0.95 ? '#10b981' : item.imageAUC >= 0.85 ? '#3a86ff' : '#f59e0b';

            return (
              <g
                key={item.id || idx}
                onMouseEnter={() => setHoveredIndex(idx)}
                onMouseLeave={() => setHoveredIndex(null)}
                className="cursor-pointer transition-opacity"
              >
                {/* Hover highlight background column */}
                {isHovered && (
                  <rect
                    x={groupX + 2}
                    y={paddingTop}
                    width={barGroupWidth - 4}
                    height={innerHeight}
                    fill="#3a86ff"
                    fillOpacity="0.08"
                    rx="4"
                  />
                )}

                {/* Bar 1: Image AUC */}
                <rect
                  x={bar1X}
                  y={bar1Y}
                  width={barWidth}
                  height={bar1H}
                  fill={imgColor}
                  rx="2"
                  opacity={isHovered ? 1 : 0.9}
                />

                {/* Bar 2: Pixel AUC */}
                <rect
                  x={bar2X}
                  y={bar2Y}
                  width={barWidth}
                  height={bar2H}
                  fill="#818cf8"
                  fillOpacity={0.85}
                  rx="2"
                  opacity={isHovered ? 1 : 0.75}
                />

                {/* X-axis Label (rotated) */}
                <text
                  x={centerX}
                  y={paddingTop + innerHeight + 16}
                  fill={isHovered ? '#38bdf8' : '#94a3b8'}
                  fontSize="10"
                  fontWeight={isHovered ? '600' : '400'}
                  textAnchor="end"
                  transform={`rotate(-40, ${centerX}, ${paddingTop + innerHeight + 16})`}
                >
                  {item.name}
                </text>
              </g>
            );
          })}
        </svg>

        {/* Legend */}
        <div className="flex items-center justify-center gap-6 mt-2 text-xs font-sans">
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-sm bg-emerald-500 inline-block" />
            <span className="text-slate-300">Image ROC-AUC (High ≥ 0.95)</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-sm bg-accent-blue inline-block" />
            <span className="text-slate-300">Image ROC-AUC (Good ≥ 0.85)</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-sm bg-indigo-400 inline-block" />
            <span className="text-slate-300">Pixel ROC-AUC (Localization)</span>
          </div>
        </div>

        {/* Tooltip on hover */}
        {hoveredIndex !== null && data[hoveredIndex] && (
          <div
            className="absolute top-2 right-4 glass-card px-3 py-2 border border-accent-blue/30 text-xs shadow-xl animate-fade-in pointer-events-none"
            style={{ minWidth: '180px' }}
          >
            <p className="font-bold text-white capitalize border-b border-navy-700 pb-1 mb-1.5 flex items-center justify-between">
              <span>{data[hoveredIndex].name}</span>
              <span className="text-[10px] text-slate-400 font-normal capitalize">
                {data[hoveredIndex].type}
              </span>
            </p>
            <div className="space-y-1 font-mono text-[11px]">
              <div className="flex justify-between">
                <span className="text-emerald-400">Image AUC:</span>
                <span className="text-white font-bold">{data[hoveredIndex].imageAUC.toFixed(4)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-indigo-400">Pixel AUC:</span>
                <span className="text-white font-bold">{data[hoveredIndex].pixelAUC.toFixed(4)}</span>
              </div>
              {data[hoveredIndex].threshold && (
                <div className="flex justify-between text-slate-400">
                  <span>Threshold:</span>
                  <span>{data[hoveredIndex].threshold.toFixed(2)}</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
