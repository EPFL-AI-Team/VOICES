import json

class PhonemeTokenizer:
    """
    Maps phonetic symbols (ARPAbet) to integer IDs (tokens).
    """
    def __init__(self, vocab: list[str] | None = None) -> None:

        # Special symbols
        self.pad, self.unk = "<pad>", "<unk>"
        self.bos, self.eos = "<bos>", "<eos>"
        self.sil, self.spn, self.pau = "<sil>", "<spn>", "<pau>"
        self.special_tokens = [self.pad, self.unk, self.bos, self.eos, self.sil, self.spn, self.pau]

        if vocab is not None:
            self.vocab = vocab

        else :           
            # Standard ARPAbet phoneme set + basic punctuation
            phonemes = [
                'AA0', 'AA1', 'AA2', 'AE0', 'AE1', 'AE2', 'AH0', 'AH1', 'AH2',
                'AO0', 'AO1', 'AO2', 'AW0', 'AW1', 'AW2', 'AY0', 'AY1', 'AY2',
                'B', 'CH', 'D', 'DH', 'EH0', 'EH1', 'EH2', 'ER0', 'ER1', 'ER2',
                'EY0', 'EY1', 'EY2', 'F', 'G', 'HH', 'IH0', 'IH1', 'IH2',
                'IY0', 'IY1', 'IY2', 'JH', 'K', 'L', 'M', 'N', 'NG',
                'OW0', 'OW1', 'OW2', 'OY0', 'OY1', 'OY2', 'P', 'R', 'S',
                'SH', 'T', 'TH', 'UH0', 'UH1', 'UH2', 'UW0', 'UW1', 'UW2', 
                'V', 'W', 'Y', 'Z', 'ZH',
                '.', ',', '?', '!', '-', ';', ':'
                ]
            
            # Vocab holds all possible symbols we can tokenize
            self.vocab = self.special_tokens + phonemes 
        self._build_mappings()


    def _build_mappings(self) -> None:
        self.symbol_to_id = {s: i for i, s in enumerate(self.vocab)}
        self.id_to_symbol = {i: s for i, s in enumerate(self.vocab)}


    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, phonemes: list[str], add_bos_eos: bool = False, strict: bool = False) -> list[int]:
        """Convert list of phoneme strings to list of integer IDs."""
        unk_id = self.symbol_to_id["<unk>"]

        # Strict mode is for debugging purposes
        if strict:
            unknown = [p for p in phonemes if p not in self.symbol_to_id]
            if unknown:
                raise ValueError(f"Unknown phonemes: {unknown}")
            
        sequence = [self.symbol_to_id.get(p, unk_id) for p in phonemes]
        
        # If we indicate, we add bos (Beginning of Sequence) and eos (End of Sequence) markers
        if add_bos_eos:
            sequence = [self.symbol_to_id["<bos>"]] + sequence + [self.symbol_to_id["<eos>"]]
            
        return sequence

    def decode(self, ids: list[int]) -> list[str]:
        """Convert list of integer IDs back to phoneme strings."""
        return [self.id_to_symbol.get(i, "<unk>") for i in ids]
    

    def save(self, path: str) -> None:
        """
        Save the vocabulary to a JSON file.

        This stores the current vocab. It apparently allows for model checkpoints
        to always be able to be loaded with the exact tokenizer they were trained with,
        regardless of future changes to the hardcoded phoneme list.

        Args:
            path: File path to save the vocabulary to.
        """
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab}, f)

    @classmethod
    def from_file(cls, path: str) -> "TTSTokenizer":
        """
        Load a tokenizer from a saved vocab JSON file.

        Always use this when loading an existing tokenizer, for training for example.
        It guarantees the token IDs are exactly what the model was trained with, even if the hardcoded list in __init__ has changed since.

        Args:
            path: File path to load the vocabulary from.

        Returns:
            A TTSTokenizer with vocab loaded from the file.
        """
        with open(path, "r") as f:
            data = json.load(f)
        return cls(vocab=data["vocab"])
    
