import type { Phonemizer } from "../types";

// POST /api/g2p — returns the real model's phonemes.
//
// Assumed contract (confirm with backend engineer):
//   POST /api/g2p   { "text": "hello world" }
//   200 OK          { "phonemes": ["HH", "AH", "L", "OW", ...] }
//                or { "phonemes": "HH AH L OW ..." }   (string form is fine too)
//   4xx/5xx         { "detail": "..." }   — same shape as /api/tts
//
// Reference impl: ml/predict_g2p.py:predict(). Load the checkpoint once at
// startup, call predict() per request.

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

interface G2PResponse {
  phonemes?: string[] | string;
}

export const phonemize: Phonemizer = async (text) => {
  const res = await fetch(`${API_BASE}/api/g2p`, {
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

  const data = (await res.json()) as G2PResponse;
  const phs = data.phonemes;
  if (Array.isArray(phs)) return phs;
  if (typeof phs === "string") return phs.trim().split(/\s+/).filter(Boolean);
  throw new Error(
    "Unexpected /api/g2p response — expected { phonemes: string[] | string }.",
  );
};
