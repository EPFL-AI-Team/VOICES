import { useEffect, useRef } from "react";

interface Props {
  mel: number[][];        
  melMin: number;
  melMax: number;
  animate?: boolean;
  onDone?: () => void;
  duration?: number;
}

const STOPS: [number, number, number][] = [
  [0, 0, 4],
  [40, 11, 84],
  [101, 21, 110],
  [183, 55, 121],
  [231, 130, 76],
  [251, 252, 191],
];

function melColor(v: number): string {
  const t = Math.max(0, Math.min(1, v));
  const idx = t * (STOPS.length - 1);
  const i = Math.floor(idx);
  const f = idx - i;
  const a = STOPS[Math.max(0, Math.min(STOPS.length - 1, i))];
  const b = STOPS[Math.max(0, Math.min(STOPS.length - 1, i + 1))];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return `rgb(${r}, ${g}, ${bl})`;
}

export function MelSpectrogram({
  mel,
  melMin,
  melMax,
  animate = true,
  onDone,
  duration = 1100,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const doneRef = useRef(false);

  useEffect(() => {
    doneRef.current = false;
    const canvas = canvasRef.current;
    if (!canvas || !mel.length || !mel[0].length) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const nMels = mel.length;
    const nFrames = mel[0].length;
    const dpr = window.devicePixelRatio || 1;
    const cssWidth = canvas.clientWidth;
    const cssHeight = canvas.clientHeight;
    canvas.width = Math.max(1, Math.round(cssWidth * dpr));
    canvas.height = Math.max(1, Math.round(cssHeight * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    const cellW = cssWidth / nFrames;
    const cellH = cssHeight / nMels;
    const range = Math.max(1e-6, melMax - melMin);

    const renderColumn = (col: number) => {
      for (let m = 0; m < nMels; m++) {
        const v = (mel[m][col] - melMin) / range;
        ctx.fillStyle = melColor(v);
        const y = (nMels - 1 - m) * cellH;
        ctx.fillRect(col * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
      }
    };

    const finish = () => {
      if (!doneRef.current) {
        doneRef.current = true;
        onDone?.();
      }
    };

    if (!animate) {
      for (let f = 0; f < nFrames; f++) renderColumn(f);
      finish();
      return;
    }

    let rafId = 0;
    const start = performance.now();
    let lastDrawn = -1;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const upTo = Math.floor(t * nFrames);
      for (let f = lastDrawn + 1; f <= upTo && f < nFrames; f++) renderColumn(f);
      lastDrawn = upTo;
      if (t < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        finish();
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [mel, melMin, melMax, animate, duration]);

  return <canvas ref={canvasRef} className="mel-canvas" />;
}