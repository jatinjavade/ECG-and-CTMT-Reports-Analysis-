"use client";

import React, { useRef, useState } from "react";

interface ZoomPanImageProps {
  src: string;
  alt: string;
  caption?: string;
}

export default function ZoomPanImage({ src, alt, caption }: ZoomPanImageProps) {
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0 });

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.15 : -0.15;
    setScale((prev) => Math.min(5, Math.max(0.5, +(prev + delta).toFixed(2))));
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    setDragging(true);
    dragStart.current = { x: e.clientX - pos.x, y: e.clientY - pos.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragging) return;
    setPos({ x: e.clientX - dragStart.current.x, y: e.clientY - dragStart.current.y });
  };

  const handleMouseUp = () => setDragging(false);

  const resetView = () => {
    setScale(1);
    setPos({ x: 0, y: 0 });
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between bg-slate-100 border border-slate-200 rounded-lg px-3 py-1.5 text-xs text-slate-700">
        <span>Scroll to zoom • Drag to pan ({Math.round(scale * 100)}%)</span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setScale((s) => Math.max(0.5, +(s - 0.25).toFixed(2)))}
            className="px-2 py-0.5 rounded bg-white hover:bg-slate-200 border border-slate-300 text-slate-800"
          >
            −
          </button>
          <button
            type="button"
            onClick={() => setScale((s) => Math.min(5, +(s + 0.25).toFixed(2)))}
            className="px-2 py-0.5 rounded bg-white hover:bg-slate-200 border border-slate-300 text-slate-800"
          >
            +
          </button>
          <button
            type="button"
            onClick={resetView}
            className="px-2 py-0.5 rounded bg-white hover:bg-slate-200 border border-slate-300 text-slate-800"
          >
            Reset
          </button>
        </div>
      </div>

      <div
        className="relative w-full h-[520px] overflow-hidden rounded-xl border border-slate-200 bg-slate-50 select-none cursor-grab active:cursor-grabbing flex items-center justify-center"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt={alt}
          draggable={false}
          style={{
            transform: `translate(${pos.x}px, ${pos.y}px) scale(${scale})`,
            transformOrigin: "center center",
            transition: dragging ? "none" : "transform 0.08s ease-out",
          }}
          className="max-w-full max-h-full object-contain pointer-events-none"
        />
      </div>
      {caption && <p className="text-xs text-slate-500">{caption}</p>}
    </div>
  );
}
