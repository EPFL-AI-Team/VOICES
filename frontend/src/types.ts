export interface TeamMember {
  name: string;
  role: string;
  initials: string;
  /** Optional avatar photo. Falls back to `initials` when omitted. */
  photo?: string;
}

export type PhonemeAnim = "type" | "fade";

export interface Tweaks {
  accent: string;
  dark: boolean;
  phonemeAnim: PhonemeAnim;
}

export type SetTweak = <K extends keyof Tweaks>(key: K, value: Tweaks[K]) => void;

export type Phase = "idle" | "g2p" | "phonemes" | "tts" | "playing" | "done";

/** Text → phoneme tokens (one per word for local, one per phoneme for backend). */
export type Phonemizer = (text: string) => Promise<string[]>;

// Both the Web Speech impl and the backend impl conform to this.
export interface Synth {
  /** Start playback. Resolves when audio starts (not when it ends). */
  play(): Promise<void>;
  /** Stop and release resources. Safe to call any time. */
  stop(): void;
  /** Called once when playback ends naturally (not on stop()). */
  onEnd?: () => void;
}
