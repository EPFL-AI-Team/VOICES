import { useCallback, useEffect, useRef, useState } from "react";
import type { Phase, Synth, TTSResult } from "../types";
import { fetchSynthesis, makeSynth } from "../api/tts.backend";
import { phonemize } from "../api/g2p";
import { useVoicesTweaks } from "../lib/useVoicesTweaks";
import { TweaksPanel } from "../components/TweaksPanel";
import { StageChip } from "../components/demo/StageChip";
import { PhonemeStream } from "../components/demo/PhonemeStream";
import { MelSpectrogram } from "../components/demo/MelSpectrogram";
import { Waveform } from "../components/demo/Waveform";
import { EXAMPLES } from "../content/examples";
import {
  DEMO_HERO,
  DEMO_INPUT_HEADER,
  DEMO_INPUT_PLACEHOLDER,
} from "../content/copy";

const MAX_TEXT_LENGTH = 1000;
// Phase flow:
//   idle -> g2p (G2P in flight) -> phonemes (animating)
//        -> tts (TTS in flight) -> mel (rendering)
//        -> playing -> done
//
// Two independent backend calls run in parallel from `run()`:
//   POST /api/g2p   -> phonemes (our trained model — for display)
//   POST /api/tts   -> mel + audio + peaks (pretrained)
//
// The visual reveal is gated by phoneme animation, then mel render, then
// playback. Whichever request finishes later determines when the next stage
// can show — handled below by `pendingSynthRef`.

export function DemoPage() {
  const [t, setTweak] = useVoicesTweaks();
  const [text, setText] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [phonemes, setPhonemes] = useState<string[]>([]);
  const [synthResult, setSynthResult] = useState<TTSResult | null>(null);
  const [playbackDuration, setPlaybackDuration] = useState(0);

  const synthRef = useRef<Synth | null>(null);
  const timersRef = useRef<number[]>([]);
  const startedAtRef = useRef(0);
  const runIdRef = useRef(0);
  const pendingSynthRef = useRef<TTSResult | null>(null);

  const tooLong = text.length > MAX_TEXT_LENGTH;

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

  // After mel finishes rendering: start playback.
  const startPlayback = useCallback(() => {
    const result = synthResult ?? pendingSynthRef.current;
    if (!result) return;

    synthRef.current?.stop();
    const synth = makeSynth(result.audioBlob);
    synthRef.current = synth;

    startedAtRef.current = Date.now();
    synth.onEnd = () => {
      setPhase("done");
      setPlaybackDuration((Date.now() - startedAtRef.current) / 1000);
    };
    synth.play().then(
      () => setPhase("playing"),
      (err) => {
        console.error("Playback failed:", err);
        setPhase("done");
      },
    );
  }, [synthResult]);

  const onPhonemesDone = useCallback(() => {
    if (pendingSynthRef.current) {
      // 250ms breath between G2P card and Mel card
      const id = window.setTimeout(() => {
        setSynthResult(pendingSynthRef.current);
        setPhase("mel");
      }, 250);
      timersRef.current.push(id);
    } else {
      setPhase("tts");
    }
  }, []);

  // After mel animation finishes
  const onMelDone = useCallback(() => {
    const id = window.setTimeout(startPlayback, 250);
    timersRef.current.push(id);
  }, [startPlayback]);

  const run = useCallback(() => {
    if (!text.trim() || tooLong) return;
    clearTimers();
    synthRef.current?.stop();
    setPhase("g2p");
    setPhonemes([]);
    setSynthResult(null);
    pendingSynthRef.current = null;
    setPlaybackDuration(0);

    const runId = ++runIdRef.current;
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

    fetchSynthesis(text)
      .then((result) => {
        if (runId !== runIdRef.current) return;
        pendingSynthRef.current = result;
        setPhase((current) => {
          if (current === "tts") {
            setSynthResult(result);
            return "mel";
          }
          return current;
        });
      })
      .catch((err) => {
        if (runId !== runIdRef.current) return;
        console.error("TTS failed:", err);
        setPhase("done");
      });
  }, [text, tooLong]);

  const replay = () => {
    if (!synthResult) return;
    startPlayback();
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      run();
    }
  };

  const busy = phase === "g2p" || phase === "tts";
  const showOutput = phase !== "idle";
  const showMelCard = ["mel", "playing", "done"].includes(phase) && synthResult;
  const showAudioCard = ["playing", "done"].includes(phase) && synthResult;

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
                label="Acoustic"
                active={["tts", "mel", "playing", "done"].includes(phase)}
                live={phase === "tts" || phase === "mel"}
              />
              <StageChip
                label="Vocoder"
                active={["playing", "done"].includes(phase)}
                live={phase === "playing"}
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
            <span className={"char-count" + (tooLong ? " over-limit" : "")}>
              {text.length}/{MAX_TEXT_LENGTH} · ⌘↵
            </span>
            <button
              className="go-btn"
              onClick={run}
              disabled={busy || !text.trim() || tooLong}
            >
              {busy ? (
                <>
                  <span className="spinner"></span> running
                </>
              ) : (
                <>
                  Generate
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
            {/* Stage 01: G2P */}
            <div className="stage-card">
              <div className="stage-label">
                <span className="left">
                  <span className="tag">01 · G2P</span>
                  <span className="label">
                    Phonemes
                  </span>
                </span>
                <span>{phase === "g2p" ? "thinking…" : "ready"}</span>
              </div>
              {phase === "g2p" ? (
                <div className="phonemes" style={{ color: "var(--ink-faint)" }}>
                  <span className="spinner" style={{ marginRight: 10, verticalAlign: "middle" }}></span>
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

            {/* Stage 02: Acoustic (mel spectrogram) */}
            {(phase === "tts" || showMelCard) && (
              <div className="stage-card">
                <div className="stage-label">
                  <span className="left">
                    <span className="tag">02 · Acoustic</span>
                    <span className="label">
                      Mel spectrograms 
                    </span>
                  </span>
                  <span>
                    {phase === "tts"
                      ? "generating…"
                      : phase === "mel"
                        ? "rendering…"
                        : "ready"}
                  </span>
                </div>
                {phase === "tts" || !synthResult ? (
                  <div className="phonemes" style={{ color: "var(--ink-faint)" }}>
                    <span className="spinner" style={{ marginRight: 10, verticalAlign: "middle" }}></span>
                    predicting frames…
                  </div>
                ) : (
                  <MelSpectrogram
                    mel={synthResult.mel}
                    melMin={synthResult.melMin}
                    melMax={synthResult.melMax}
                    animate
                    onDone={onMelDone}
                  />
                )}
              </div>
            )}

            {/* Stage 03: Vocoder (audio) */}
            {showAudioCard && synthResult && (
              <div className="stage-card">
                <div className="stage-label">
                  <span className="left">
                    <span className="tag">03 · Vocoder</span>
                    <span className="label">
                      Audio 
                    </span>
                  </span>
                  <span>
                    {phase === "playing"
                      ? "playing back"
                      : playbackDuration
                        ? `took ${playbackDuration.toFixed(2)}s`
                        : `${synthResult.durationS.toFixed(1)}s`}
                  </span>
                </div>
                <div className="audio-row">
                  <button className="play-btn" onClick={replay} aria-label="Replay">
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
                  <Waveform
                    playing={phase === "playing"}
                    peaks={synthResult.waveformPeaks}
                    duration={synthResult.durationS}
                  />
                  <span className="audio-meta">
                    {phase === "playing" ? "live" : `${synthResult.durationS.toFixed(1)}s long`}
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