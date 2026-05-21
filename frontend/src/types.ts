export interface TeamMember {
  name: string;
  role: string;
  initials: string;
  photo?: string;
}

export type PhonemeAnim = "type" | "fade";

export interface Tweaks {
  accent: string;
  dark: boolean;
  phonemeAnim: PhonemeAnim;
}

export type SetTweak = <K extends keyof Tweaks>(key: K, value: Tweaks[K]) => void;

export type Phase =
  | "idle"
  | "g2p"        // G2P request in flight
  | "phonemes"   // G2P done, phonemes animating
  | "tts"        // TTS request in flight
  | "mel"        // TTS done, mel rendering
  | "playing"    // audio playing
  | "done";      // audio finished

export type Phonemizer = (text: string) => Promise<string[]>;

/** Full synthesis result from the backend pipeline. */
export interface TTSResult {
  sampleRate: number;
  durationS: number;
  audioBlob: Blob;
  mel: number[][];     // (n_mels, n_frames)
  melMin: number;
  melMax: number;
  waveformPeaks: number[];
}

export interface Synth {
  play(): Promise<void>;
  stop(): void;
  onEnd?: () => void;
}