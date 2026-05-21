import type { Synth, TTSResult } from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

interface TTSResponseJSON {
  sample_rate: number;
  duration_s: number;
  audio_b64: string;
  mel: number[][];
  mel_min: number;
  mel_max: number;
  waveform_peaks: number[];
}

/** POST /api/tts and decode the response into a TTSResult. */
export async function fetchSynthesis(text: string): Promise<TTSResult> {
  const res = await fetch(`${API_BASE}/api/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) {
    let detail: string;
    try {
      const j = (await res.json()) as { detail?: string };
      detail = j.detail ?? res.statusText;
    } catch {
      detail = res.statusText;
    }
    throw new Error(detail);
  }

  const data = (await res.json()) as TTSResponseJSON;

  // Decode base64 -> Blob
  const binStr = atob(data.audio_b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  const audioBlob = new Blob([bytes], { type: "audio/wav" });

  return {
    sampleRate: data.sample_rate,
    durationS: data.duration_s,
    audioBlob,
    mel: data.mel,
    melMin: data.mel_min,
    melMax: data.mel_max,
    waveformPeaks: data.waveform_peaks,
  };
}

/** Wrap an already-fetched Blob in a Synth so playback can start on a user gesture. */
export function makeSynth(blob: Blob): Synth {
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
      cleanup();
      stopped = false;
      objectUrl = URL.createObjectURL(blob);
      audio = new Audio(objectUrl);
      audio.onended = () => {
        if (!stopped) {
          synth.onEnd?.();
          cleanup();
        }
      };
      await audio.play();
    },
    stop() {
      stopped = true;
      cleanup();
    },
  };
  return synth;
}