# VOICES Frontend

React + TypeScript + Vite. Two pages — Demo and Team.

## Quickstart

```bash
cd frontend
npm install
npm run dev
```

Opens at <http://localhost:5173>.

## Where to edit things

Non-code content lives in `src/content/`. Editing these files needs no React/TypeScript knowledge — the schemas are documented inline.

| File | What it controls |
|------|------------------|
| `src/content/team.ts`     | Team member list (name, role, photo, avatar initials). Add / remove / reorder entries. |
| `src/content/examples.ts` | The example phrase chips under the demo input. |
| `src/content/copy.ts`     | Hero tagline, page titles, team meta line, nav labels. |
| `src/content/site.ts`     | Site name, accent color palette, default theme. |

Logos sit in `src/assets/logo-epfl.png` and `src/assets/logo-aiteam.png`. Replace either file (keep the filename) and the nav picks it up. The accent-red tint is applied via CSS filter in `src/components/Nav.tsx:TINT_FILTER` — drop a black-on-transparent PNG for cleanest results.

Visual styling lives in `src/styles/styles.css` (CSS custom properties drive theme and accent).

## How the demo speaks (and how to swap to the real backend)

There are **two pluggable seams**, each a one-line flip — one for audio synthesis, one for the phoneme display. Same pattern for both: `src/api/<name>.ts` re-exports from one of two impls.

### Audio — `src/api/tts.ts`

- **`tts.webspeech.ts`** — uses the browser's built-in Speech Synthesis API. Works offline, anywhere.
- **`tts.backend.ts`** — `POST /api/tts` to the FastAPI backend, plays the returned WAV.

```ts
// src/api/tts.ts — uncomment the line for the impl you want:
// export { synthesize } from "./tts.webspeech";
export { synthesize } from "./tts.backend";
```

### Phonemes — `src/api/g2p.ts`

- **`g2p.local.ts`** — runs `src/lib/g2p.ts` in-browser (tiny dictionary + naive fallback). Instant, no network. Output is IPA-ish but the card labels it ARPAbet to match the future real model.
- **`g2p.backend.ts`** — `POST /api/g2p` to the FastAPI backend, returns the real model's phoneme list. **The backend endpoint doesn't exist yet** — the file documents the assumed request/response shape so the backend engineer can build against it. Confirm the contract before flipping.

```ts
// src/api/g2p.ts — uncomment the line for the impl you want:
// export { phonemize } from "./g2p.local";
export { phonemize } from "./g2p.backend";
```

### Running the backend

Vite proxies `/api/*` to `http://localhost:8000` in dev (see `vite.config.ts`), so make sure the backend is running:

```bash
# in repo root, in another terminal:
python -m backend.run
```

For production / non-localhost deployments, set `VITE_API_BASE_URL` to the backend's base URL (e.g. `https://voices.example.com`) and rebuild.

## Scripts

| Command | What it does |
|---------|--------------|
| `npm run dev`     | Vite dev server on port 5173 with HMR |
| `npm run build`   | Type-check then bundle to `dist/` |
| `npm run preview` | Serve the built bundle locally |

## File layout

```
frontend/
├── index.html              ← Vite entry, includes pre-paint theme hydration
├── src/
│   ├── api/                ← Pluggable seams: TTS (tts.ts) and G2P (g2p.ts)
│   ├── assets/             ← Logos + member photos
│   ├── components/         ← Nav, TweaksPanel, demo/*, team/*, tweaks/*
│   ├── content/            ← ★ Editable copy + data
│   ├── lib/                ← g2p (visual fallback), useVoicesTweaks (theme hook)
│   ├── pages/              ← DemoPage, TeamPage
│   ├── styles/             ← styles.css (CSS custom props)
│   ├── App.tsx             ← Router
│   ├── main.tsx            ← React root
│   └── types.ts            ← Shared types
```

## Notes

- The phoneme card is visual flair while the backend `/api/g2p` doesn't exist yet — `src/lib/g2p.ts` is a tiny dictionary plus a naive letter mapper. The real G2P lives in `ml/models/G2Ptransformer/`; flip `src/api/g2p.ts` once a backend route exists.
- The waveform under the play button is decorative — random bars, not a real spectrogram.
- The tweaks panel (gear button bottom-right) persists to `localStorage["voices.tweaks.v4"]`, so accent / dark mode / animation choices survive reloads and Demo ↔ Team nav.
