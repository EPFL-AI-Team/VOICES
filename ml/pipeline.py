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
    """Our trained G2P. Runs per-word so each word's phonemes align with
    CMUdict's per-word stress pattern."""

    # Must match training config (train_g2p.py)
    D_MODEL = 256
    NUM_HEADS = 4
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

    def run(self, text: str) -> G2POutput:
        # Normalize (e.g. expand numbers/abbreviations) THEN tokenize into
        # words+punct. Otherwise "5" would never reach the G2P as "five".
        try:
            normalized = self.normalizer.normalize(text)
        except Exception:
            normalized = text

        tokens = tokenize_words_and_punct(normalized)
        units: list[WordUnit] = []
        flat: list[str] = []

        for tok, is_word in tokens:
            if is_word:
                phs = self._phonemize_word(tok)
                units.append(WordUnit(text=tok, is_word=True, phonemes=phs))
                if flat and flat[-1] not in (" ",) and phs:
                    flat.append(" ")
                flat.extend(phs)
            else:
                units.append(WordUnit(text=tok, is_word=False, phonemes=[tok]))
                flat.append(tok)

        return G2POutput(phonemes_flat=flat, units=units)


# ---------------------------------------------------------------------------
# NeMoAcoustic: FastPitch with OUR G2P injected
# ---------------------------------------------------------------------------


class _PhoneticG2PProxy:
    """
    Drop-in replacement for NeMo's EnglishG2p callable.
    NeMo invokes this per-word during tokenization; we return cached
    stressed phonemes from our G2P. Cache miss falls back to NeMo's
    original G2P so unexpected inputs don't crash the request.
    """

    def __init__(self, fallback):
        self._cache: dict[str, list[str]] = {}
        self._fallback = fallback
        self.fallback_hits = 0  # for diagnostics

    def set_word(self, word: str, phonemes: list[str]) -> None:
        self._cache[word.lower()] = phonemes

    def clear(self) -> None:
        self._cache.clear()
        self.fallback_hits = 0

    def __call__(self, text):
        if isinstance(text, str):
            key = text.lower()
            if key in self._cache:
                return list(self._cache[key])
        self.fallback_hits += 1
        return self._fallback(text)


class NeMoAcoustic(AcousticStage):
    """FastPitch (pretrained NVIDIA weights) with OUR phonemes injected."""

    def __init__(
        self,
        our_g2p: OurG2P,
        stress_aligner: StressAligner,
        device: torch.device,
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
        self.proxy = _PhoneticG2PProxy(fallback=original_g2p)
        tokenizer.g2p = self.proxy
        logger.info("Injected our G2P into FastPitch tokenizer")

    @torch.no_grad()
    def run(self, text: str, g2p_output: G2POutput) -> torch.Tensor:
        # Populate the proxy with per-word stressed phonemes from our G2P.
        self.proxy.clear()
        for unit in g2p_output.units:
            if unit.is_word and unit.phonemes:
                stressed = self.aligner.align(unit.text, unit.phonemes)
                self.proxy.set_word(unit.text, stressed)

        try:
            tokens = self.model.parse(text, normalize=True)
        except Exception as e:
            # Safety net: if monkey-patch breaks at runtime, fall back to
            # NeMo's default path so the demo doesn't die. Audio quality
            # unchanged for the cached words, but no G2P involvement.
            logger.exception("FastPitch.parse failed; check NeMo version")
            raise PipelineError(f"FastPitch.parse failed: {e}") from e

        if self.proxy.fallback_hits:
            logger.warning(
                "%d words were not served by our G2P (cache miss); "
                "NeMo's internal G2P was used for those.",
                self.proxy.fallback_hits,
            )

        mel = self.model.generate_spectrogram(tokens=tokens)
        return mel  # (1, n_mels, T_frames)


# ---------------------------------------------------------------------------
# OurAcoustic: stub until we have a trained checkpoint
# ---------------------------------------------------------------------------


class OurAcoustic(AcousticStage):
    """
    Our FastSpeech-style acoustic model. Once trained:
      1. drop the checkpoint at the configured path,
      2. flip ACOUSTIC_BACKEND="ours",
      3. restart the server.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path],
        phoneme_tokenizer: PhonemeTokenizer,
        device: torch.device,
    ):
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise NotImplementedError(
                "OurAcoustic: no checkpoint at {}. Train the model first.".format(
                    checkpoint_path
                )
            )
        from ml.models.acoustic_model.model import AcousticModel
        import json

        self.tokenizer = phoneme_tokenizer
        self.device = device
        self.model = AcousticModel(
            vocab_size=phoneme_tokenizer.vocab_size, d_model=256, num_mels=80
        )
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        
        # Strip torch.compile prefix '_orig_mod.' if present in state dict
        state_dict = ckpt["model_state"]
        clean_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                clean_state_dict[k[10:]] = v
            else:
                clean_state_dict[k] = v

        self.model.load_state_dict(clean_state_dict)
        self.model.to(device).eval()
        logger.info("Loaded OurAcoustic checkpoint from %s", checkpoint_path)

        # Load normalization stats from same directory
        self.stats = None
        stats_path = checkpoint_path.parent / "stats.json"
        if stats_path.exists():
            try:
                with open(stats_path, "r") as f:
                    self.stats = json.load(f)
                logger.info("Loaded acoustic normalization stats from %s", stats_path)
            except Exception as e:
                logger.error("Failed to load acoustic normalization stats: %s", e)
        else:
            logger.warning("No stats.json found next to acoustic checkpoint! Predictions will not be denormalized.")

    @torch.no_grad()
    def run(self, text: str, g2p_output: G2POutput) -> torch.Tensor:
        # Our acoustic model is stressless; feed the flat phoneme list directly.
        phonemes = [
            p for p in g2p_output.phonemes_flat if p in self.tokenizer.phoneme_to_token
        ]
        ids = self.tokenizer.encode(phonemes, max_length=None)
        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        src_mask = (src != self.tokenizer.pad_id).unsqueeze(1).unsqueeze(1)
        mel, *_ = self.model(src, src_mask=src_mask)
        
        # Denormalize predictions using stats.json
        if self.stats is not None:
            mel = (mel * self.stats["mel_std"]) + self.stats["mel_mean"]

        # Our model outputs (B, T_frames, n_mels) — transpose to NeMo convention (B, n_mels, T_frames).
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
        self.model.load_state_dict(state)
        self.model.remove_weight_norm()
        self.model.to(device).eval()
        logger.info("Loaded OurVocoder checkpoint from %s", checkpoint_path)

    @torch.no_grad()
    def run(self, mel: torch.Tensor) -> torch.Tensor:
        audio = self.model(mel).squeeze().cpu()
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


class TTSPipeline:
    """G2P -> Acoustic -> Vocoder. Stages are picked from config."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = resolve_device(config.device)
        self.sample_rate = config.sample_rate

        # 1. G2P
        self.g2p = OurG2P(config.g2p_checkpoint, self.device)
        self.stress_aligner = StressAligner()

        # 2. Acoustic
        self.acoustic: AcousticStage
        if config.acoustic_backend == "nemo":
            self.acoustic = NeMoAcoustic(
                our_g2p=self.g2p,
                stress_aligner=self.stress_aligner,
                device=self.device,
            )
        elif config.acoustic_backend == "ours":
            self.acoustic = OurAcoustic(
                config.acoustic_checkpoint,
                self.g2p.phoneme_tokenizer,
                self.device,
            )
        else:
            raise ValueError(f"Unknown acoustic_backend: {config.acoustic_backend!r}")

        # 3. Vocoder
        self.vocoder: VocoderStage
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
        g2p_out = self.g2p.run(text)
        mel = self.acoustic.run(text, g2p_out)
        audio = self.vocoder.run(mel)

        return {
            "phonemes": g2p_out.phonemes_flat,
            "mel": mel.squeeze(0).cpu(),  # (n_mels, T_frames)
            "audio": audio,  # (T_audio,)
            "sample_rate": self.sample_rate,
        }

    def g2p_only(self, text: str) -> list[str]:
        """For /api/g2p — same model instance, no acoustic/vocoder cost."""
        return self.g2p.run(text).phonemes_flat
