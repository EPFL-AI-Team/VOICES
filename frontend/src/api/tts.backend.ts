import type { Synth } from "../types";

// POST /api/tts, play the returned WAV.
// Dev: Vite proxies /api/* to localhost:8000. Prod: set VITE_API_BASE_URL.

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export function synthesize(text: string): Synth {
  let audio: HTMLAudioElement | null = null;
  let objectUrl: string | null = null;
  let stopped = false;

  const cleanup = () => {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      audio = null;
    }
  };

  const synth: Synth = {
    async play() {
      const res = await fetch(`${API_BASE}/api/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      if (!res.ok) {
        // Backend returns { detail: "..." } on 4xx/5xx.
        let detail: string;
        try {
          const j = (await res.json()) as { detail?: string };
          detail = j.detail ?? res.statusText;
        } catch {
          detail = res.statusText;
        }
        throw new Error(detail);
      }

      const blob = await res.blob();
      if (stopped) return;

      objectUrl = URL.createObjectURL(blob);
      audio = new Audio(objectUrl);

      audio.onended = () => {
        if (!stopped) {
          synth.onEnd?.();
          cleanup();
        }
      };

      // Browsers block .play() unless it traces back to a user gesture —
      // call this from inside an onClick handler, not a useEffect.
      await audio.play();
    },
    stop() {
      stopped = true;
      cleanup();
    },
  };

  return synth;
}
