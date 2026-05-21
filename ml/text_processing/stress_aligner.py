"""
Stress alignment: turn our stressless ARPAbet phonemes into ARPAbet-with-stress
(e.g. AH -> AH1) so NeMo FastPitch accepts them.

Strategy: CMUdict lookup per-word for the canonical stress pattern, with a
naive fallback (every vowel gets primary stress) for OOV words and pronunciation
mismatches
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ARPAbet vowels (no stress digit). ER carries stress.
VOWELS = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}

# Keep punctuation that NeMo's tokenizer recognizes for prosody.
_PUNCT_RE = re.compile(r"[.,!?;:\-]")
# A "word" is letters with optional internal apostrophe (don't, we're, etc.)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def tokenize_words_and_punct(text: str) -> list[tuple[str, bool]]:
    """
    Split text into a flat sequence of (token, is_word) tuples in order.
    Whitespace is dropped; unknown characters are skipped silently.
    """
    out: list[tuple[str, bool]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        m = _WORD_RE.match(text, i)
        if m and m.start() == i:
            out.append((m.group(0), True))
            i = m.end()
            continue
        if _PUNCT_RE.match(ch):
            out.append((ch, False))
            i += 1
            continue
        i += 1  # skip unrecognized char
    return out


class StressAligner:
    """CMUdict-backed stress alignment with naive fallback."""

    def __init__(self):
        self._cmudict: dict[str, list[str]] | None = None
        try:
            import nltk
            from nltk.corpus import cmudict

            try:
                cmudict.dict()  # triggers LookupError if corpus is missing
            except LookupError:
                logger.info("Downloading nltk cmudict corpus...")
                nltk.download("cmudict", quiet=True)
            # cmudict.entries() returns (word, pron) pairs; later entries
            self._cmudict = {w.lower(): p for w, p in cmudict.entries()}
            logger.info("Loaded CMUdict (%d entries)", len(self._cmudict))
        except ImportError:
            logger.warning(
                "nltk not installed; stress alignment falls back to naive. "
                "Install with: pip install nltk"
            )

    @staticmethod
    def _is_vowel(phoneme: str) -> bool:
        return phoneme.upper() in VOWELS

    def align(self, word: str, phonemes: list[str]) -> list[str]:
        """
        Append stress digits to vowels in `phonemes` using CMUdict if available.
        Falls back to "every vowel gets stress 1" on OOV / count mismatch.
        """
        if not phonemes:
            return []

        expected = sum(1 for p in phonemes if self._is_vowel(p))
        stresses = self._lookup_stresses(word, expected)

        out: list[str] = []
        vidx = 0
        for p in phonemes:
            up = p.upper()
            if self._is_vowel(p):
                s = stresses[vidx] if vidx < len(stresses) else "1"
                out.append(f"{up}{s}")
                vidx += 1
            else:
                out.append(up)
        return out

    def _lookup_stresses(self, word: str, expected_vowels: int) -> list[str]:
        if self._cmudict is None:
            return ["1"] * expected_vowels

        pron = self._cmudict.get(word.lower())
        if pron is None:
            return ["1"] * expected_vowels

        stresses = [p[-1] for p in pron if p and p[-1].isdigit()]
        if len(stresses) != expected_vowels:
            # G2P predicted a different pronunciation than CMUdict — bail
            return ["1"] * expected_vowels
        return stresses
