import { useEffect, useMemo, useState } from "react";

interface Props {
  playing: boolean;
  /** Real per-bar amplitudes from the backend. Falls back to a fake animation when absent. */
  peaks?: number[];
  /** Playback duration in seconds, used to advance the progress overlay. */
  duration?: number;
  bars?: number;
}

// Downsample a peaks array of arbitrary length to exactly `bars` entries.
function bucketPeaks(peaks: number[], bars: number): number[] {
  if (peaks.length === bars) return peaks;
  if (peaks.length <= bars) {
    // Pad with zeros if we got fewer peaks than bars
    return [...peaks, ...new Array(bars - peaks.length).fill(0)];
  }
  const stride = peaks.length / bars;
  const out: number[] = [];
  for (let i = 0; i < bars; i++) {
    const start = Math.floor(i * stride);
    const end = Math.floor((i + 1) * stride);
    let max = 0;
    for (let j = start; j < end; j++) if (peaks[j] > max) max = peaks[j];
    out.push(max);
  }
  return out;
}

export function Waveform({ playing, peaks, duration, bars = 64 }: Props) {
  const real = useMemo(
    () => (peaks && peaks.length > 0 ? bucketPeaks(peaks, bars) : null),
    [peaks, bars],
  );

  // Fake fallback (no peaks supplied — e.g. webspeech mode)
  const [fake, setFake] = useState<number[]>(() => new Array(bars).fill(0.14));
  useEffect(() => {
    if (real) return;
    if (!playing) {
      setFake(new Array(bars).fill(0.14));
      return;
    }
    const id = window.setInterval(() => {
      setFake((prev) =>
        prev.map((_, i) => {
          const center = bars / 2;
          const dist = Math.abs(i - center) / center;
          const base = 0.32 + (1 - dist) * 0.4;
          return Math.max(0.06, base + (Math.random() - 0.5) * 0.6);
        }),
      );
    }, 80);
    return () => window.clearInterval(id);
  }, [playing, bars, real]);

  // Progress overlay: how many bars are "played" so far.
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    if (!playing || !duration) {
      setProgress(0);
      return;
    }
    const start = performance.now();
    const id = window.setInterval(() => {
      const t = (performance.now() - start) / 1000;
      setProgress(Math.min(1, t / duration));
    }, 40);
    return () => window.clearInterval(id);
  }, [playing, duration]);

  const heights = real ?? fake;
  const playedBars = Math.floor(progress * bars);

  return (
    <div className={"wave" + (playing ? " playing" : "")}>
      {heights.map((h, i) => (
        <div
          key={i}
          className={"wave-bar" + (i < playedBars ? " played" : "")}
          style={{ height: `${Math.max(h, 0.06) * 100}%` }}
        ></div>
      ))}
    </div>
  );
}