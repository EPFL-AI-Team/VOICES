// Pluggable TTS — flip which line is uncommented to switch implementations.
// webspeech runs in-browser, backend hits POST /api/tts.

// export { synthesize } from "./tts.webspeech";
export { fetchSynthesis, makeSynth } from "./tts.backend";
