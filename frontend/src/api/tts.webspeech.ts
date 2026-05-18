import type { Synth } from "../types";

// Browser-built-in voice. Offline fallback when /api/tts isn't available.
export function synthesize(text: string): Synth {
  let utter: SpeechSynthesisUtterance | null = null;
  let stopped = false;

  const synth: Synth = {
    play() {
      return new Promise<void>((resolve, reject) => {
        if (!("speechSynthesis" in window)) {
          reject(new Error("SpeechSynthesis is not supported in this browser."));
          return;
        }
        window.speechSynthesis.cancel();

        utter = new SpeechSynthesisUtterance(text);
        utter.rate = 0.95;
        utter.pitch = 1.0;

        utter.onstart = () => resolve();
        utter.onend = () => {
          if (!stopped) synth.onEnd?.();
        };
        utter.onerror = (e) => {
          // Skip the errors that our own stop() triggers.
          if (e.error === "interrupted" || e.error === "canceled") return;
          reject(new Error(`SpeechSynthesis error: ${e.error}`));
        };

        window.speechSynthesis.speak(utter);
      });
    },
    stop() {
      stopped = true;
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      utter = null;
    },
  };

  return synth;
}
