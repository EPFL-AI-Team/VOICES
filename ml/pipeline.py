"""
End-to-end TTS pipeline.

Three sequential stages, all our own trained models:

    OurG2P  ->  OurAcoustic  ->  OurVocoder

Each stage sits behind an ABC so an implementation could be swapped later
without touching the pipeline. G2P emits stressless ARPAbet; the acoustic
model was trained on MFA's stressed phone set, so OurAcoustic stress-aligns
each word (CMUdict) before mapping phonemes through the model's own vocab.
"""

from __future__ import annotations

import json
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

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
# OurAcoustic
# ---------------------------------------------------------------------------


class OurAcoustic(AcousticStage):
    """Our FastSpeech-style acoustic model (stressed 73-phoneme variant).

    G2P emits stressless ARPAbet, but this checkpoint was trained on MFA's
    *stressed* phone set. So each word is stress-aligned (CMUdict, with a
    naive fallback) before its phonemes are mapped through the model's own
    vocab, which ships as phoneme_vocab.json next to the checkpoint.
    Punctuation becomes a short pause (`sp`).
    """

    D_MODEL = 256  # must match the checkpoint

    # The acoustic model emits standardized mels (~0 mean, ~1 std), but our
    # HiFi-GAN consumes dB-scale log-mels. These are the dB mean/std of the
    # vocoder's training mels (measured over LJSpeech) — run() re-normalizes
    # the acoustic output into this range so the vocoder sees a real signal
    # instead of near-silence.
    VOCODER_DB_MEAN = -19.597
    VOCODER_DB_STD = 16.759

    def __init__(
        self,
        checkpoint_path: Path,
        stress_aligner: StressAligner,
        device: torch.device,
    ):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Acoustic checkpoint not found: {checkpoint_path}"
            )
        from ml.models.acoustic_model.model import AcousticModel

        self.device = device
        self.stress_aligner = stress_aligner

        # The model's phoneme vocab ships next to the checkpoint.
        vocab_path = checkpoint_path.parent / "phoneme_vocab.json"
        if not vocab_path.is_file():
            raise FileNotFoundError(
                f"Acoustic phoneme vocab not found: {vocab_path}"
            )
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)
        self.pad_id = self.vocab.get("<PAD>", 0)
        self.pause_id = self.vocab.get("sp")  # None if the vocab has no pause

        self.model = AcousticModel(
            vocab_size=len(self.vocab), d_model=self.D_MODEL, num_mels=80
        )
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Strip the '_orig_mod.' prefix torch.compile adds to state-dict keys.
        state_dict = {
            (k[10:] if k.startswith("_orig_mod.") else k): v
            for k, v in ckpt["model_state"].items()
        }
        self.model.load_state_dict(state_dict)
        self.model.to(device).eval()
        logger.info(
            "Loaded OurAcoustic checkpoint from %s (%d-phoneme vocab)",
            checkpoint_path,
            len(self.vocab),
        )

    @torch.no_grad()
    def run(self, text: str, g2p_output: G2POutput) -> torch.Tensor:
        # Stress-align each word, map every phoneme through the model's vocab,
        # turn punctuation into a short pause.
        ids: list[int] = []
        missing = 0
        for unit in g2p_output.units:
            if unit.is_word and unit.phonemes:
                for ph in self.stress_aligner.align(unit.text, unit.phonemes):
                    tok = self.vocab.get(ph)
                    if tok is None:
                        missing += 1
                    else:
                        ids.append(tok)
            elif not unit.is_word and self.pause_id is not None:
                ids.append(self.pause_id)

        if missing:
            logger.warning("%d phonemes were not in the acoustic vocab", missing)
        if not ids:
            raise PipelineError("No phonemes to synthesize after vocab mapping.")

        src = torch.tensor([ids], dtype=torch.long, device=self.device)
        src_mask = src != self.pad_id  # (1, L) bool — the model expands to 4D
        mel, *_ = self.model(src, src_mask=src_mask)  # (1, T_frames, n_mels)

        # Bridge the domain gap: standardize, then scale into the vocoder's
        # dB-mel distribution (see VOCODER_DB_* above).
        mel = (mel - mel.mean()) / (mel.std() + 1e-8)
        mel = mel * self.VOCODER_DB_STD + self.VOCODER_DB_MEAN

        # (B, T_frames, n_mels) -> (B, n_mels, T_frames) for the vocoder.
        return mel.transpose(1, 2)


# ---------------------------------------------------------------------------
# OurVocoder
# ---------------------------------------------------------------------------


class OurVocoder(VocoderStage):
    """Our HiFi-GAN V1 generator."""

    def __init__(self, checkpoint_path: Path, device: torch.device):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Vocoder checkpoint not found: {checkpoint_path}"
            )
        from ml.models.hifigan.generator import Generator

        self.device = device
        self.model = Generator(n_mels=80)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Archival checkpoints store the generator under "generator"; older
        # ones may use "model_state" or be a bare state dict.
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
    acoustic_checkpoint: Path
    vocoder_checkpoint: Path
    device: str = "auto"
    sample_rate: int = 22050


class TTSPipeline:
    """G2P -> Acoustic -> Vocoder, all our own trained models."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = resolve_device(config.device)
        self.sample_rate = config.sample_rate

        self.g2p = OurG2P(config.g2p_checkpoint, self.device)
        self.stress_aligner = StressAligner()
        self.acoustic = OurAcoustic(
            config.acoustic_checkpoint, self.stress_aligner, self.device
        )
        self.vocoder = OurVocoder(config.vocoder_checkpoint, self.device)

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
