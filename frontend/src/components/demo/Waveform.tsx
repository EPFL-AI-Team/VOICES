import { useEffect, useState } from "react";

interface Props {
  playing: boolean;
  bars?: number;
}

// Random bars pulsed every 80ms, biased toward center.
// Not tied to the actual audio signal.
export function Waveform({ playing, bars = 64 }: Props) {
  const [heights, setHeights] = useState<number[]>(() =>
    Array.from({ length: bars }, () => 0.14),
  );

  useEffect(() => {
    if (!playing) {
      setHeights(Array.from({ length: bars }, () => 0.14));
      return;
    }
    const id = window.setInterval(() => {
      setHeights((prev) =>
        prev.map((_, i) => {
          const center = bars / 2;
          const dist = Math.abs(i - center) / center;
          const base = 0.32 + (1 - dist) * 0.4;
          return Math.max(0.06, base + (Math.random() - 0.5) * 0.6);
        }),
      );
    }, 80);
    return () => window.clearInterval(id);
  }, [playing, bars]);

  return (
    <div className={"wave" + (playing ? " playing" : "")}>
      {heights.map((h, i) => (
        <div
          key={i}
          className="wave-bar"
          style={{ height: `${h * 100}%` }}
        ></div>
      ))}
    </div>
  );
}
