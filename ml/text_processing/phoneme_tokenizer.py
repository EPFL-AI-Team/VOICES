import json


class PhonemeTokenizer:
    """Stressless ARPAbet tokenizer. 4 specials plus 39 phonemes; pad_id is 0."""

    # ARPAbet without stress digits (0, 1, 2 dropped)
    ARPABET = [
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
        """Phonemes to IDs, wrapped in <bos>/<eos>. Raises if over max_length."""
        tokens = [self.bos_id]
        for p in phonemes:
            # Strip a trailing stress digit; ARPAbet stress is one char.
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
        """IDs back to phoneme strings."""
        decoded = []
        for t in tokens:
            tid = int(t)
            if tid in self.structural_ids:
                continue
            decoded.append(self.token_to_phoneme.get(tid, "<unk>"))
        return decoded

    def save(self, path: str) -> None:
        """Write the vocab to JSON."""
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab}, f)

    @classmethod
    def from_file(cls, path: str) -> "PhonemeTokenizer":
        """Load tokenizer from a saved vocab JSON. Use at inference time."""
        with open(path) as f:
            data = json.load(f)
        return cls(vocab=data["vocab"])
