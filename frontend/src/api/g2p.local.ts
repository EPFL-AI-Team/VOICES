import type { Phonemizer } from "../types";
import { g2p } from "../lib/g2p";

// Wraps the sync lib/g2p.ts in a Promise so the signature matches g2p.backend.
export const phonemize: Phonemizer = (text) => Promise.resolve(g2p(text));
