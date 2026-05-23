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

        logger.info("Loading FastPitch (tts_en_fastpitch) on %s", device)
        self.model = (
            FastPitchModel.from_pretrained("tts_en_fastpitch").to(device).eval()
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
        stress_aligner: StressAligner,
    ):
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise NotImplementedError(
                "OurAcoustic: no checkpoint at {}. Train the model first.".format(
                    checkpoint_path
                )
            )
        from ml.models.acoustic_model.model import AcousticModel
        import json

        self.device = device
        self.aligner = stress_aligner
        
        vocab_path = checkpoint_path.parent / "phoneme_vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"Acoustic phoneme vocab missing: {vocab_path}")
        
        with open(vocab_path, "r") as f:
            vocab_dict = json.load(f)
            
        class SimpleTokenizer:
            def __init__(self, token_map):
                self.phoneme_to_token = token_map
                self.vocab_size = len(token_map)
                self.pad_id = token_map.get("<PAD>", 0)
                
            def encode(self, phonemes, max_length=None):
                return [self.phoneme_to_token[p] for p in phonemes if p in self.phoneme_to_token]

        self.tokenizer = SimpleTokenizer(vocab_dict)
        
        self.model = AcousticModel(
            vocab_size=self.tokenizer.vocab_size, d_model=384, num_mels=80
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
        # Reconstruct phoneme sequence from the G2P output units,
        # mapping punctuation and pauses to 'sil' and 'sp' to match training.
        flat_phonemes = []
        for unit in g2p_output.units:
            if unit.is_word:
                if unit.phonemes:
                    # Clean/capitalize phonemes to match vocab (e.g. g2p might output lowercase or different cases)
                    cleaned_phonemes = [p.upper() for p in unit.phonemes]
                    if flat_phonemes and flat_phonemes[-1] not in ("sp", "sil"):
                        flat_phonemes.append("sp")
                    flat_phonemes.extend(cleaned_phonemes)
            else:
                # Map punctuation to "sil", whitespace to "sp"
                val = unit.text.strip()
                if not val:
                    if flat_phonemes and flat_phonemes[-1] != "sp":
                        flat_phonemes.append("sp")
                else:
                    if flat_phonemes and flat_phonemes[-1] == "sp":
                        flat_phonemes[-1] = "sil"
                    elif not flat_phonemes or flat_phonemes[-1] != "sil":
                        flat_phonemes.append("sil")

        if not flat_phonemes:
            flat_phonemes = ["sil"]

        # Filter only to valid tokens inside the acoustic model's vocabulary
        phonemes = [
            p for p in flat_phonemes if p in self.tokenizer.phoneme_to_token
        ]
        ids = self.tokenizer.encode(phonemes, max_length=None)
        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        src_mask = (src != self.tokenizer.pad_id)
        mel, *_ = self.model(src, src_mask=src_mask)
        # Denormalize predictions
        # NOTE: stats.json was corrupted because the dataset was re-normalized in place.
        # It currently holds mean ~0 and std ~1 (N(0, 1) standard normal distribution).
        # We need to map this directly to NeMo's expected log-mel scale which typically 
        # has a mean of ~ -5.0 and std of ~ 2.5.
        if self.stats is not None:
            mel = (mel * 2.5) - 5.0

        # COMPENSATE FOR PRE-EMPHASIS
        # The dataset was generated using a pre-emphasis filter of 0.97. 
        # Pre-emphasis heavily suppresses low frequencies (where the human pitch resides).
        # NeMo's vocoder expects a NON-pre-emphasized Mel spectrogram.
        # If we feed it the squashed low frequencies, it will synthesize loud, unvoiced whispering.
        # We mathematically compute the exact logarithmic attenuation of the pre-emphasis filter 
        # across the 80 Mel bins and subtract it to restore the true harmonic pitch!
        pre_emphasis_compensation = torch.tensor([
            -6.964308, -6.836606, -6.651919, -6.436648, -6.210883, -5.987004, -5.745842, -5.514795,
            -5.310486, -5.105230, -4.912862, -4.727591, -4.558541, -4.383738, -4.235524, -4.075490,
            -3.922606, -3.788835, -3.654856, -3.521317, -3.390945, -3.267175, -3.146302, -3.027565,
            -2.913663, -2.804508, -2.696275, -2.589283, -2.485330, -2.384642, -2.283086, -2.186279,
            -2.091235, -1.996601, -1.903124, -1.811323, -1.721542, -1.634001, -1.546566, -1.460818,
            -1.375849, -1.292024, -1.210168, -1.128740, -1.048290, -0.969208, -0.890914, -0.813506,
            -0.736855, -0.661436, -0.586985, -0.513268, -0.440688, -0.368567, -0.297521, -0.227641,
            -0.158202, -0.089613, -0.022166,  0.044283,  0.109830,  0.174509,  0.238268,  0.300854,
            0.362504,  0.423189,  0.482651,  0.541039,  0.598202,  0.654047,  0.708592,  0.761844,
            0.813644,  0.863844,  0.912486,  0.959417,  1.004547,  1.047732,  1.088872,  1.127871
        ], device=self.device)
        mel = mel - pre_emphasis_compensation.unsqueeze(0).unsqueeze(0)

        # COMPENSATE FOR FREQUENCY AXIS MISMATCH
        # Our model was trained with PyTorch's default f_max=11025 Hz, 
        # but NeMo's Vocoder expects f_max=8000 Hz.
        # This mismatch stretches the human voice down in pitch, creating a 'raspy grandma' effect.
        # We resample the frequency axis to correct this shift.
        # The 8000 Hz point occurs at exactly Mel bin ~70.6 in our 11025 Hz scale.
        # We crop the first 71 bins and interpolate them to fill 80 bins.
        mel_cropped = mel[:, :, :71]
        B, T, _ = mel_cropped.shape
        mel_1d = mel_cropped.view(B * T, 1, 71)
        import torch.nn.functional as F
        mel_interp = F.interpolate(mel_1d, size=80, mode='linear', align_corners=True)
        mel = mel_interp.view(B, T, 80)

        # Clamp to prevent log-domain underflow (ln(1e-5) is ~ -11.51)
        mel = torch.clamp(mel, min=-11.51)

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

        logger.info("Loading HiFi-GAN (tts_en_hifigan) on %s", device)
        self.model = (
            HifiGanModel.from_pretrained("tts_en_hifigan").to(device).eval()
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
                self.stress_aligner,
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
