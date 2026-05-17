import { useCallback, useEffect, useRef, useState } from "react";
import type { Phase, Synth } from "../types";
import { synthesize } from "../api/tts";
import { phonemize } from "../api/g2p";
import { useVoicesTweaks } from "../lib/useVoicesTweaks";
import { TweaksPanel } from "../components/TweaksPanel";
import { StageChip } from "../components/demo/StageChip";
import { PhonemeStream } from "../components/demo/PhonemeStream";
import { Waveform } from "../components/demo/Waveform";
import { EXAMPLES } from "../content/examples";
import {
  DEMO_HERO,
  DEMO_INPUT_HEADER,
  DEMO_INPUT_PLACEHOLDER,
} from "../content/copy";

// Phase flow: idle → g2p → phonemes → tts → playing → done.
// Both phonemize() and synthesize() are pluggable seams (see src/api/).

export function DemoPage() {
  const [t, setTweak] = useVoicesTweaks();
  const [text, setText] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [phonemes, setPhonemes] = useState<string[]>([]);
  const [duration, setDuration] = useState(0);

  const synthRef = useRef<Synth | null>(null);
  const timersRef = useRef<number[]>([]);
  const startedAtRef = useRef(0);
  // Bumped on every Generate so a slower in-flight phonemize() can bail
  // when a newer click supersedes it.
  const runIdRef = useRef(0);

  const clearTimers = () => {
    timersRef.current.forEach((id) => window.clearTimeout(id));
    timersRef.current = [];
  };

  useEffect(
    () => () => {
      clearTimers();
      synthRef.current?.stop();
    },
    [],
  );

  const speak = useCallback(() => {
    synthRef.current?.stop();
    const synth = synthesize(text);
    synthRef.current = synth;

    setPhase("tts");
    startedAtRef.current = Date.now();

    synth.onEnd = () => {
      setPhase("done");
      setDuration((Date.now() - startedAtRef.current) / 1000);
    };
    synth.play().then(
      () => setPhase("playing"),
      (err) => {
        console.error("Synthesis failed:", err);
        setPhase("done");
      },
    );
  }, [text]);

  const onPhonemesDone = useCallback(() => {
    // 550ms breath between G2P and TTS so the stage transition lands.
    const id = window.setTimeout(speak, 550);
    timersRef.current.push(id);
  }, [speak]);

  const run = useCallback(() => {
    if (!text.trim()) return;
    clearTimers();
    synthRef.current?.stop();
    setPhase("g2p");
    setPhonemes([]);

    const runId = ++runIdRef.current;
    // 650ms floor so the local (instant) impl doesn't feel jumpy.
    // Real backend latency usually exceeds this, making the floor invisible.
    const minDelay = new Promise<void>((res) => {
      const id = window.setTimeout(res, 650);
      timersRef.current.push(id);
    });

    Promise.all([phonemize(text), minDelay])
      .then(([phs]) => {
        if (runId !== runIdRef.current) return;
        setPhonemes(phs);
        setPhase("phonemes");
      })
      .catch((err) => {
        if (runId !== runIdRef.current) return;
        console.error("G2P failed:", err);
        setPhase("idle");
      });
  }, [text]);

  const replay = () => {
    if (!text.trim()) return;
    speak();
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      run();
    }
  };

  const busy = phase === "g2p" || phase === "tts";
  const showOutput = phase !== "idle";

  return (
    <main className="page">
      <section className="demo">
        <h1 className="demo-tag">
          {DEMO_HERO.lead}
          <span className="slash">{DEMO_HERO.slash}</span>{" "}
          <span className="accent">{DEMO_HERO.accent}</span>
        </h1>

        <div className="translate" role="group" aria-label="Demo">
          <div className="translate-hd">
            <span>{DEMO_INPUT_HEADER}</span>
            <span style={{ display: "inline-flex", gap: 16 }}>
              <StageChip
                label="G2P"
                active={phase !== "idle"}
                live={phase === "g2p"}
              />
              <StageChip
                label="Vocoder"
                active={["tts", "playing", "done"].includes(phase)}
                live={phase === "tts"}
              />
            </span>
          </div>

          <textarea
            className="translate-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder={DEMO_INPUT_PLACEHOLDER}
            rows={2}
            spellCheck={false}
            autoFocus
          />

          <div className="translate-foot">
            <span className="char-count">
              {text.length.toString().padStart(3, "0")} · ⌘↵
            </span>
            <button
              className="go-btn"
              onClick={run}
              disabled={busy || !text.trim()}
            >
              {busy ? (
                <>
                  <span className="spinner"></span> running
                </>
              ) : (
                <>
                  generate
                  <svg
                    viewBox="0 0 20 20"
                    fill="currentColor"
                    aria-hidden="true"
                    style={{ width: 14, height: 14 }}
                  >
                    <path d="M10 1 L11.5 8.5 L19 10 L11.5 11.5 L10 19 L8.5 11.5 L1 10 L8.5 8.5 Z" />
                    <path d="M16 2 L16.5 4 L18 4.5 L16.5 5 L16 7 L15.5 5 L14 4.5 L15.5 4 Z" />
                  </svg>
                </>
              )}
            </button>
          </div>
        </div>

        {phase === "idle" && (
          <div className="chips">
            {EXAMPLES.map((ex, i) => (
              <button key={i} className="chip" onClick={() => setText(ex)}>
                {ex}
              </button>
            ))}
          </div>
        )}

        {showOutput && (
          <div className="output">
            <div className="stage-card">
              <div className="stage-label">
                <span className="left">
                  <span className="tag">01 · G2P</span>
                  <span className="label">
                    Phonemes <span className="sub">in ARPAbet</span>
                  </span>
                </span>
                <span>{phase === "g2p" ? "thinking…" : "ready in 0.65s"}</span>
              </div>
              {phase === "g2p" ? (
                <div
                  className="phonemes"
                  style={{ color: "var(--ink-faint)" }}
                >
                  <span
                    className="spinner"
                    style={{ marginRight: 10, verticalAlign: "middle" }}
                  ></span>
                  sounding it out…
                </div>
              ) : (
                <PhonemeStream
                  words={phonemes}
                  style={t.phonemeAnim}
                  onDone={onPhonemesDone}
                />
              )}
            </div>

            {(phase === "tts" || phase === "playing" || phase === "done") && (
              <div className="stage-card">
                <div className="stage-label">
                  <span className="left">
                    <span className="tag">02 · Vocoder</span>
                    <span className="label">
                      Audio <span className="sub">from the vocoder</span>
                    </span>
                  </span>
                  <span>
                    {phase === "tts"
                      ? "shaping the sound…"
                      : phase === "playing"
                        ? "playing back"
                        : duration
                          ? `took ${duration.toFixed(2)}s`
                          : "ready"}
                  </span>
                </div>
                <div className="audio-row">
                  <button
                    className="play-btn"
                    onClick={replay}
                    aria-label="Replay"
                  >
                    {phase === "playing" ? (
                      <svg viewBox="0 0 12 12" fill="currentColor">
                        <rect x="3" y="2" width="2" height="8" />
                        <rect x="7" y="2" width="2" height="8" />
                      </svg>
                    ) : (
                      <svg viewBox="0 0 12 12" fill="currentColor">
                        <path d="M3 2v8l7-4z" />
                      </svg>
                    )}
                  </button>
                  <Waveform playing={phase === "playing"} />
                  <span className="audio-meta">
                    {phase === "tts"
                      ? "—"
                      : phase === "playing"
                        ? "live"
                        : duration
                          ? `${duration.toFixed(1)}s long`
                          : "ready"}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      <TweaksPanel t={t} setTweak={setTweak} />
    </main>
  );
}
