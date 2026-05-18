import { useEffect, useRef, useState } from "react";
import type { PhonemeAnim } from "../../types";

interface Props {
  words: string[];
  style: PhonemeAnim;
  onDone?: () => void;
}

// Two render modes: char-by-char typewriter or word-by-word fade-in.
// Mode comes from t.phonemeAnim in the tweaks panel.
export function PhonemeStream({ words, style, onDone }: Props) {
  const [typed, setTyped] = useState("");
  const [wordsShown, setWordsShown] = useState(0);
  const doneRef = useRef(false);
  const key = words.join("|");

  // Reset whenever the input or animation style changes.
  useEffect(() => {
    setTyped("");
    setWordsShown(0);
    doneRef.current = false;
  }, [key, style]);

  useEffect(() => {
    if (!words.length) return;
    if (style === "type") {
      const full = words.join(" ");
      let i = 0;
      const id = window.setInterval(() => {
        i++;
        setTyped(full.slice(0, i));
        if (i >= full.length) {
          window.clearInterval(id);
          if (!doneRef.current) {
            doneRef.current = true;
            onDone?.();
          }
        }
      }, 26);
      return () => window.clearInterval(id);
    } else {
      let i = 0;
      const id = window.setInterval(() => {
        i++;
        setWordsShown(i);
        if (i >= words.length) {
          window.clearInterval(id);
          if (!doneRef.current) {
            doneRef.current = true;
            onDone?.();
          }
        }
      }, 110);
      return () => window.clearInterval(id);
    }
    // onDone omitted: a new reference would re-run the interval and restart the animation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, style]);

  if (style === "type") {
    return (
      <div className="phonemes">
        <span>{typed}</span>
        <span className="ph-cursor"></span>
      </div>
    );
  }
  return (
    <div className="phonemes">
      {words.slice(0, wordsShown).map((w, i) => (
        <span
          key={i}
          className="phoneme-word ph-fade"
          style={{ animationDelay: `${i * 0.03}s` }}
        >
          {w}
        </span>
      ))}
    </div>
  );
}
