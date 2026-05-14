import json


class PhonemeTokenizer:
    """
    A phoneme-level tokenizer for ARPAbet without stress markers.

    Mirrors the structure of TextTokenizer but operates on lists of phoneme
    strings (e.g. ["D", "IH", "F", "EY", "M", "Z"]) rather than raw text,
    because LibriG2P already gives us phonemes pre-split.

    Vocab: 4 special tokens + 39 ARPAbet phonemes = 43 tokens total.
    """

    # ARPAbet without stress digits (0, 1, 2 dropped)
    ARPABET = [
        # Vowels and diphthongs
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
        # Consonants
        "B",
        "CH",
        "D",
        "DH",
        "F",
        "G",
        "HH",
        "JH",
        "K",
        "L",
        "M",
        "N",
        "NG",
        "P",
        "R",
        "S",
        "SH",
        "T",
        "TH",
        "V",
        "W",
        "Y",
        "Z",
        "ZH",
    ]

    def __init__(self, vocab: list[str] | None = None):
        if vocab is not None:
            self.vocab = vocab
        else:
            self.special = ["<pad>", "<unk>", "<bos>", "<eos>", " ", "<dummy1>", "<dummy2>", "<dummy3>", "<dummy4>"]
            self.vocab = self.special + self.ARPABET

        self.phoneme_to_token = {p: i for i, p in enumerate(self.vocab)}
        self.token_to_phoneme = {i: p for i, p in enumerate(self.vocab)}

        self.pad_id = self.phoneme_to_token["<pad>"]
        self.unk_id = self.phoneme_to_token["<unk>"]
        self.bos_id = self.phoneme_to_token["<bos>"]
        self.eos_id = self.phoneme_to_token["<eos>"]

        self.structural_ids = {self.pad_id, self.bos_id, self.eos_id}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, phonemes: list[str], max_length: int | None = None) -> list[int]:
        """
        Encodes a list of ARPAbet phonemes into integer IDs, wrapped in <bos>/<eos>.

        Args:
            phonemes: List of phoneme strings (e.g. ["HH", "AH", "L", "OW"]).
            max_length: If set, pad to this length, or raise ValueError if exceeded.
                        If None, return unpadded (use this + dynamic collate padding).

        Returns:
            A list of integer IDs.
        """
        tokens = [self.bos_id]
        for p in phonemes:
            # Strip a single trailing stress digit if present (ARPAbet stress
            # is always one char: 0/1/2).
            p_up = p.upper()
            p_clean = p_up[:-1] if p_up and p_up[-1] in "012" else p_up
            tokens.append(self.phoneme_to_token.get(p_clean, self.unk_id))
        tokens.append(self.eos_id)

        if max_length is not None:
            if len(tokens) <= max_length:
                tokens.extend([self.pad_id] * (max_length - len(tokens)))
            else:
                raise ValueError(
                    f"Phoneme sequence length {len(tokens)} exceeds max_length {max_length}."
                )

        return tokens

    def decode(self, tokens: list[int]) -> list[str]:
        """
        Decodes integer IDs back into a list of phoneme strings.
        Structural tokens (<pad>, <bos>, <eos>) are dropped; unknown IDs fall back to "<unk>".
        Returns a list (not a joined string) because phonemes are multi-character.
        """
        decoded = []
        for t in tokens:
            tid = int(t)
            if tid in self.structural_ids:
                continue
            decoded.append(self.token_to_phoneme.get(tid, "<unk>"))
        return decoded

    def save(self, path: str) -> None:
        """
        Save vocab to JSON. Pair this file with every checkpoint so the model
        can be reloaded with the exact tokenizer it was trained with, even if
        the hardcoded ARPABET list is changed in the future.
        """
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab}, f)

    @classmethod
    def from_file(cls, path: str) -> "PhonemeTokenizer":
        """Load tokenizer from a saved vocab JSON. Use at inference time."""
        with open(path) as f:
            data = json.load(f)
        return cls(vocab=data["vocab"])
