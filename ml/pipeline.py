"""
End-to-end TTS pipeline.

Three sequential stages — G2P, acoustic, vocoder — each behind an ABC so a
concrete implementation can be swapped via config without changing the
pipeline. G2P is ours. Acoustic and vocoder slots are populated by
either NeMo pretrained weights or our checkpoints once trained.

Phoneme injection into NeMo FastPitch
-------------------------------------
NeMo's EnglishPhonemesTokenizer holds an internal G2P callable. We replace
it with a proxy that returns G2P's phonemes (after CMUdict-based stress
alignment). NeMo's blank-insertion, padding, and ID mapping all run normally.
The audio is generated from our phoneme sequence.
"""

from __future__ import annotations

import json
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

# Make ml.* importable regardless of where uvicorn launched.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.models.G2Ptransformer.model import Transformer
from ml.text_processing.normalizer import TextNormalizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer
from ml.text_processing.processor import TextProcessor
from ml.text_processing.stress_aligner import StressAligner, tokenize_words_and_punct
from ml.text_processing.text_segmenter import TextSegmenter
from ml.text_processing.text_tokenizer import TextTokenizer

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class WordUnit:
    """One token of the input — a word or a punctuation mark."""

    text: str
    is_word: bool
    phonemes: list[str] = field(default_factory=list)


@dataclass
class G2POutput:
    phonemes_flat: list[str]
    units: list[WordUnit]
    normalized_text: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


# ---------------------------------------------------------------------------
# Stage ABCs
# ---------------------------------------------------------------------------


class G2PStage(ABC):
    @abstractmethod
    def run(self, text: str) -> G2POutput: ...


class AcousticStage(ABC):
    @abstractmethod
    def run(self, text: str, g2p_output: G2POutput) -> torch.Tensor:
        """Returns mel spectrogram shaped (1, n_mels, T_frames)."""


class VocoderStage(ABC):
    @abstractmethod
    def run(self, mel: torch.Tensor) -> torch.Tensor:
        """mel (1, n_mels, T_frames) -> audio (T_audio,) on CPU."""


# ---------------------------------------------------------------------------
# OurG2P
# ---------------------------------------------------------------------------


class OurG2P(G2PStage):
    """Our trained G2P transformer (char-level grapheme -> stressless ARPAbet).

    Phonemizes the whole sentence in one pass so the model can use context to
    disambiguate heteronyms ("I read it" vs "I will read it"), then splits the
    output back into per-word phoneme groups — the downstream StressAligner
    needs them per word."""

    # Must match the config best.pt was trained with. num_heads=8 — verified
    # against predict_g2p.py and the G2P test scripts; train_g2p.py's current
    # num_heads=4 is stale and degrades heteronyms (e.g. "I will read it").
    D_MODEL = 256
    NUM_HEADS = 8
    NUM_LAYERS = 4
    D_FF = 1024
    MAX_SEQ_LENGTH = 512
    MAX_GEN_LENGTH = 250

    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.device = device
        self.grapheme_tokenizer = TextTokenizer()
        self.phoneme_tokenizer = PhonemeTokenizer()
        self.text_processor = TextProcessor(
            normalizer=TextNormalizer(lang="en", lowercase=True),
            segmenter=TextSegmenter(),
            tokenizer=self.grapheme_tokenizer,
        )
        self.normalizer = TextNormalizer(lang="en", lowercase=True)

        self.model = Transformer(
            src_vocab_size=len(self.grapheme_tokenizer.vocab),
            tgt_vocab_size=self.phoneme_tokenizer.vocab_size,
            d_model=self.D_MODEL,
            num_heads=self.NUM_HEADS,
            num_layers=self.NUM_LAYERS,
            d_ff=self.D_FF,
            max_seq_length=self.MAX_SEQ_LENGTH,
            dropout=0.0,
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"G2P checkpoint not found: {checkpoint_path}")

        logger.info("Loading G2P checkpoint from %s on %s", checkpoint_path, device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(device).eval()

    @torch.no_grad()
    def _phonemize_word(self, word: str) -> list[str]:
        text = word.lower().strip()
        if not text:
            return []
        try:
            src_ids = self.grapheme_tokenizer.encode(text, max_length=None)
        except ValueError:
            return []

        src = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_mask = (src != self.grapheme_tokenizer.pad_id).unsqueeze(1).unsqueeze(1)

        generated = self.model.generate(
            src=src,
            src_mask=src_mask,
            max_length=self.MAX_GEN_LENGTH,
            sos_index=self.phoneme_tokenizer.bos_id,
            eos_index=self.phoneme_tokenizer.eos_id,
        )
        gen_list = generated[0].tolist()
        if self.phoneme_tokenizer.eos_id in gen_list:
            gen_list = gen_list[: gen_list.index(self.phoneme_tokenizer.eos_id)]

        phonemes = self.phoneme_tokenizer.decode(gen_list)
        # Drop any stray space tokens — we add boundaries explicitly.
        return [p for p in phonemes if p != " "]

    @torch.no_grad()
    def _phonemize_sentence(self, words: list[str]) -> Optional[list[list[str]]]:
        """
        Phonemize the whole sentence in one pass so the model sees context —
        this is what lets it disambiguate heteronyms. The model emits a space
        token between words; split on it to recover per-word phoneme groups.
        Returns None if the model's word count doesn't match the input, so the
        caller can fall back to per-word G2P.
        """
        if not words:
            return []
        try:
            src_ids = self.grapheme_tokenizer.encode(" ".join(words), max_length=None)
        except ValueError:
            return None  # too long for the tokenizer — caller falls back

        src = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_mask = (src != self.grapheme_tokenizer.pad_id).unsqueeze(1).unsqueeze(1)
        generated = self.model.generate(
            src=src,
            src_mask=src_mask,
            max_length=self.MAX_SEQ_LENGTH,
            sos_index=self.phoneme_tokenizer.bos_id,
            eos_index=self.phoneme_tokenizer.eos_id,
        )
        gen_list = generated[0].tolist()
        if self.phoneme_tokenizer.eos_id in gen_list:
            gen_list = gen_list[: gen_list.index(self.phoneme_tokenizer.eos_id)]

        # Split the flat phoneme stream on the model's word-separator space.
        groups: list[list[str]] = [[]]
        for ph in self.phoneme_tokenizer.decode(gen_list):
            if ph == " ":
                groups.append([])
            else:
                groups[-1].append(ph)
        groups = [g for g in groups if g]
        return groups if len(groups) == len(words) else None

    def run(self, text: str) -> G2POutput:
        # Normalize (e.g. expand numbers/abbreviations) THEN tokenize into
        # words+punct. Otherwise "5" would never reach the G2P as "five".
        try:
            normalized = self.normalizer.normalize(text)
        except Exception:
            normalized = text

        tokens = tokenize_words_and_punct(normalized)
        words = [tok for tok, is_word in tokens if is_word]

        # Phonemize the whole sentence at once for heteronym context; fall
        # back to isolated per-word G2P only if the word counts don't line up.
        word_phonemes = self._phonemize_sentence(words)
        if word_phonemes is None:
            logger.info("OurG2P: word-count mismatch — falling back to per-word G2P")
            word_phonemes = [self._phonemize_word(w) for w in words]

        units: list[WordUnit] = []
        flat: list[str] = []
        wi = 0
        for tok, is_word in tokens:
            if is_word:
                phs = word_phonemes[wi]
                wi += 1
                units.append(WordUnit(text=tok, is_word=True, phonemes=phs))
                if flat and flat[-1] not in (" ",) and phs:
                    flat.append(" ")
                flat.extend(phs)
            else:
                units.append(WordUnit(text=tok, is_word=False, phonemes=[tok]))
                flat.append(tok)

        logger.info(
            "OurG2P: %r -> normalized %r (%d words, %d phonemes)",
            text[:80],
            normalized[:80],
            len(words),
            len(flat),
        )
        return G2POutput(phonemes_flat=flat, units=units, normalized_text=normalized)


# ---------------------------------------------------------------------------
# NeMoAcoustic: FastPitch with OUR G2P injected
# ---------------------------------------------------------------------------


class _PhoneticG2PProxy:
    """
    Replacement for NeMo's EnglishG2p. Returns cached phonemes from OurG2P.
    Strict mode (default) raises on cache miss — NeMo's G2P never runs.
    """

    def __init__(self, fallback, strict: bool = True):
        self._cache: dict[str, list[str]] = {}
        self._fallback = fallback
        self._strict = strict
        self.hits = 0
        self.misses = 0

    def set_word(self, word: str, phonemes: list[str]) -> None:
        self._cache[word.lower()] = phonemes

    def clear(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0

    def __call__(self, text):
        if isinstance(text, str):
            key = text.lower()
            if key in self._cache:
                self.hits += 1
                return list(self._cache[key])

        self.misses += 1
        sample = list(self._cache.keys())[:8]
        msg = (
            f"OurG2P did not produce phonemes for token {text!r}. "
            f"Cache has {len(self._cache)} entries (sample: {sample}). "
            f"Likely cause: our normalizer and NeMo's tokenizer disagree on word boundaries."
        )
        if self._strict:
            logger.error(msg)
            raise PipelineError(msg)
        logger.warning("%s — falling back to NeMo G2P (NON-STRICT).", msg)
        return self._fallback(text)


class NeMoAcoustic(AcousticStage):
    """FastPitch (pretrained NVIDIA weights) with OUR phonemes injected."""

    def __init__(
        self,
        our_g2p: OurG2P,
        stress_aligner: StressAligner,
        device: torch.device,
        strict: bool = True,
    ):
        self.our_g2p = our_g2p
        self.aligner = stress_aligner
        self.device = device

        try:
            from nemo.collections.tts.models import FastPitchModel
        except ImportError as e:
            raise PipelineError(
                "NeMo not installed. Run: pip install nemo_toolkit[tts]"
            ) from e

        logger.info("Loading FastPitch (nvidia/tts_en_fastpitch) on %s", device)
        self.model = (
            FastPitchModel.from_pretrained("nvidia/tts_en_fastpitch").to(device).eval()
        )

        tokenizer = getattr(self.model, "tokenizer", None) or getattr(
            self.model, "vocab", None
        )
        if tokenizer is None or not hasattr(tokenizer, "g2p"):
            raise PipelineError(
                "Couldn't find FastPitch tokenizer's `g2p` attribute. "
                "NeMo internals may have changed."
            )
        original_g2p = tokenizer.g2p
        self.proxy = _PhoneticG2PProxy(fallback=original_g2p, strict=strict)
        tokenizer.g2p = self.proxy
        logger.info("Injected OurG2P into FastPitch tokenizer (strict=%s)", strict)

    @torch.no_grad()
    def run(self, text: str, g2p_output: G2POutput) -> torch.Tensor:
        self.proxy.clear()
        for unit in g2p_output.units:
            if unit.is_word and unit.phonemes:
                stressed = self.aligner.align(unit.text, unit.phonemes)
                self.proxy.set_word(unit.text, stressed)

        logger.info(
            "NeMoAcoustic: primed cache with %d words; feeding FastPitch our "
            "normalized text with normalize=False",
            len(self.proxy._cache),
        )

        try:
            # Use OUR normalized text and disable NeMo's normalizer so it
            # can't produce tokens that OurG2P never saw.
            tokens = self.model.parse(g2p_output.normalized_text, normalize=False)
        except PipelineError:
            raise
        except Exception as e:
            logger.exception("FastPitch.parse failed")
            raise PipelineError(f"FastPitch.parse failed: {e}") from e

        logger.info(
            "FastPitch G2P proxy: %d hits, %d misses",
            self.proxy.hits,
            self.proxy.misses,
        )

        mel = self.model.generate_spectrogram(tokens=tokens)
        return mel


# ---------------------------------------------------------------------------
# OurAcoustic: our trained FastSpeech-style model (73-token stressed vocab)
# ---------------------------------------------------------------------------

# The acoustic model emits *standardized* mels (~N(0,1)); HiFi-GAN was trained
# on *dB-scale* log-mels. These are the vocoder's training-set dB statistics
# (mean/std over 200 LJSpeech clips) — used to bridge the two domains. Feeding
# the raw standardized mel straight to the vocoder produces gibberish.
VOCODER_MEL_DB_MEAN = -19.597
VOCODER_MEL_DB_STD = 16.759


class OurAcoustic(AcousticStage):
    """
    Our FastSpeech-style acoustic model.

    Trained on MFA phone alignments — a 73-token *stressed* ARPAbet vocab
    (vowels carry a 0/1/2 stress digit) plus the silence tokens sil/sp/spn.
    The phoneme_vocab.json pinning those IDs sits next to the checkpoint.
    OurG2P emits *stressless* phonemes, so at inference each word is run
    through the StressAligner (CMUdict) to recover the stress digits before
    mapping to vocab IDs.
    """

    SIL = "sil"  # utterance-boundary silence (MFA marks both ends with it)
    PAUSE = "sp"  # short pause — used for punctuation

    def __init__(
        self,
        checkpoint_path: Optional[Path],
        stress_aligner: StressAligner,
        device: torch.device,
    ):
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise NotImplementedError(
                "OurAcoustic: no checkpoint at {}. Train the model first.".format(
                    checkpoint_path
                )
            )
        vocab_path = checkpoint_path.parent / "phoneme_vocab.json"
        if not vocab_path.is_file():
            raise PipelineError(
                f"OurAcoustic: phoneme_vocab.json not found next to the "
                f"checkpoint ({vocab_path}). It pins the phoneme->ID mapping "
                f"the model was trained with."
            )
        from ml.models.acoustic_model.model import AcousticModel

        with open(vocab_path, encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)
        self.aligner = stress_aligner
        self.device = device
        self.model = AcousticModel(
            vocab_size=len(self.vocab), d_model=256, num_mels=80
        )
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Checkpoints saved from a torch.compile()'d model carry an
        # "_orig_mod." key prefix — strip it (no-op for uncompiled ckpts).
        state = {
            k.removeprefix("_orig_mod."): v for k, v in ckpt["model_state"].items()
        }
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        logger.info(
            "Loaded OurAcoustic checkpoint from %s (vocab %d tokens)",
            checkpoint_path,
            len(self.vocab),
        )

    def _to_token_ids(self, g2p_output: G2POutput) -> list[int]:
        """
        Build the stressed phoneme-ID sequence the model expects: wrap the
        utterance in `sil`, stress-align each word, map punctuation to `sp` —
        mirroring the MFA phone sequences seen in training.
        """
        tokens: list[str] = [self.SIL]
        for unit in g2p_output.units:
            if unit.is_word and unit.phonemes:
                tokens.extend(self.aligner.align(unit.text, unit.phonemes))
            elif not unit.is_word:
                tokens.append(self.PAUSE)
        tokens.append(self.SIL)

        ids = [self.vocab[t] for t in tokens if t in self.vocab]
        dropped = [t for t in tokens if t not in self.vocab]
        if dropped:
            logger.warning("OurAcoustic: dropped out-of-vocab tokens %s", dropped)
        return ids

    @torch.no_grad()
    def run(self, text: str, g2p_output: G2POutput) -> torch.Tensor:
        ids = self._to_token_ids(g2p_output)
        if len(ids) <= 2:  # only the two sil tokens — nothing pronounceable
            raise PipelineError("OurAcoustic: no pronounceable phonemes in input.")

        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        # 2D (B, T) mask — forward() expands it to 4D for attention and feeds
        # the 2D form to the variance adapter.
        src_mask = src != self.vocab["<PAD>"]
        mel, *_ = self.model(src, src_mask=src_mask)
        # Bridge the acoustic (standardized) -> vocoder (dB) mel domains:
        # instance-normalize, then rescale to the vocoder's training stats.
        mel = (mel - mel.mean()) / (mel.std() + 1e-8)
        mel = mel * VOCODER_MEL_DB_STD + VOCODER_MEL_DB_MEAN
        # Our model outputs (B, T_frames, n_mels) — transpose to (B, n_mels, T).
        return mel.transpose(1, 2)


# ---------------------------------------------------------------------------
# Vocoders
# ---------------------------------------------------------------------------


class NeMoVocoder(VocoderStage):
    def __init__(self, device: torch.device):
        self.device = device
        try:
            from nemo.collections.tts.models import HifiGanModel
        except ImportError as e:
            raise PipelineError("NeMo not installed.") from e

        logger.info("Loading HiFi-GAN (nvidia/tts_hifigan) on %s", device)
        self.model = (
            HifiGanModel.from_pretrained("nvidia/tts_hifigan").to(device).eval()
        )

    @torch.no_grad()
    def run(self, mel: torch.Tensor) -> torch.Tensor:
        audio = self.model.convert_spectrogram_to_audio(spec=mel)
        return audio.squeeze().cpu()


class OurVocoder(VocoderStage):
    """Our HiFi-GAN V1. Stub until trained."""

    def __init__(self, checkpoint_path: Optional[Path], device: torch.device):
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise NotImplementedError(
                "OurVocoder: no checkpoint at {}. Train HiFi-GAN first.".format(
                    checkpoint_path
                )
            )
        from ml.models.hifigan.generator import Generator

        self.device = device
        self.model = Generator(n_mels=80)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        state = ckpt.get("generator") or ckpt.get("model_state") or ckpt
        # Strip the torch.compile() "_orig_mod." prefix if present.
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.remove_weight_norm()
        self.model.to(device).eval()
        logger.info("Loaded OurVocoder checkpoint from %s", checkpoint_path)

    @torch.no_grad()
    def run(self, mel: torch.Tensor) -> torch.Tensor:
        audio = self.model(mel).squeeze().cpu()
        # Peak-normalize for consistent output loudness (matches the
        # synth_phonemes_test reference).
        peak = audio.abs().max()
        if peak > 0:
            audio = audio / peak
        return audio


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    g2p_checkpoint: Path
    acoustic_backend: str = "nemo"  # "nemo" | "ours"
    vocoder_backend: str = "nemo"  # "nemo" | "ours"
    acoustic_checkpoint: Optional[Path] = None
    vocoder_checkpoint: Optional[Path] = None
    device: str = "auto"
    sample_rate: int = 22050
    strict_our_g2p: bool = True


class TTSPipeline:
    """G2P -> Acoustic -> Vocoder. Stages are picked from config."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = resolve_device(config.device)
        self.sample_rate = config.sample_rate

        logger.info("=" * 60)
        logger.info("TTS pipeline starting")
        logger.info("  device:           %s", self.device)
        logger.info("  sample_rate:      %d", self.sample_rate)
        logger.info("  G2P:              OURS (%s)", config.g2p_checkpoint)
        logger.info(
            "  acoustic backend: %s%s",
            config.acoustic_backend.upper(),
            (
                f" ({config.acoustic_checkpoint})"
                if config.acoustic_backend == "ours"
                else " (pretrained NVIDIA FastPitch; OurG2P injected)"
            ),
        )
        logger.info(
            "  vocoder backend:  %s%s",
            config.vocoder_backend.upper(),
            (
                f" ({config.vocoder_checkpoint})"
                if config.vocoder_backend == "ours"
                else " (pretrained NVIDIA HiFi-GAN)"
            ),
        )
        logger.info("  strict_our_g2p:   %s", config.strict_our_g2p)
        logger.info("=" * 60)

        # 1. G2P
        self.g2p = OurG2P(config.g2p_checkpoint, self.device)
        self.stress_aligner = StressAligner()

        # 2. Acoustic
        if config.acoustic_backend == "nemo":
            self.acoustic = NeMoAcoustic(
                our_g2p=self.g2p,
                stress_aligner=self.stress_aligner,
                device=self.device,
                strict=config.strict_our_g2p,
            )
        elif config.acoustic_backend == "ours":
            self.acoustic = OurAcoustic(
                config.acoustic_checkpoint,
                self.stress_aligner,
                self.device,
            )
        else:
            raise ValueError(f"Unknown acoustic_backend: {config.acoustic_backend!r}")

        # 3. Vocoder
        if config.vocoder_backend == "nemo":
            self.vocoder = NeMoVocoder(self.device)
        elif config.vocoder_backend == "ours":
            self.vocoder = OurVocoder(config.vocoder_checkpoint, self.device)
        else:
            raise ValueError(f"Unknown vocoder_backend: {config.vocoder_backend!r}")

    @torch.no_grad()
    def synthesize(self, text: str) -> dict:
        """
        Run the full pipeline.
        Returns: dict with `phonemes` (list[str]), `mel` (Tensor n_mels x T),
        `audio` (Tensor T_audio,), `sample_rate` (int).
        """
        logger.info("synthesize: text=%r (%d chars)", text[:80], len(text))
        g2p_out = self.g2p.run(text)
        mel = self.acoustic.run(text, g2p_out)
        audio = self.vocoder.run(mel)
        logger.info(
            "synthesize done: %d phonemes, mel shape=%s, audio=%d samples (%.2fs)",
            len(g2p_out.phonemes_flat),
            tuple(mel.shape),
            audio.shape[0],
            audio.shape[0] / self.sample_rate,
        )

        return {
            "phonemes": g2p_out.phonemes_flat,
            "mel": mel.squeeze(0).cpu(),  # (n_mels, T_frames)
            "audio": audio,  # (T_audio,)
            "sample_rate": self.sample_rate,
        }

    def g2p_only(self, text: str) -> list[str]:
        """For /api/g2p — same model instance, no acoustic/vocoder cost."""
        return self.g2p.run(text).phonemes_flat
