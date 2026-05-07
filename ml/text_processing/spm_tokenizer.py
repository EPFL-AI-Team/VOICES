import sentencepiece as spm

class SpmTokenizer:
    """
    A subword-level tokenizer for the G2P transformer.
    Replaces the character-level TextTokenizer.
    Note that SentencePiece internally normalizes the text as well.
    """

    def __init__(self, model_path: str):
        """
        Initializes the SentencePiece processor and extracts special token IDs.
        """
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()

        self.structural_ids = {self.pad_id, self.bos_id, self.eos_id}

    @property
    def vocab_size(self) -> int:
        """Returns the total number of subwords in the vocabulary."""
        return self.sp.vocab_size()

    def encode(self, text: str, max_length: int | None = None) -> list[int]:
        """
        Encodes a string into a padded sequence of integer IDs.

        Args:
            text (str): The raw input string to encode.
            max_length (int, optional): The target length for the padded sequence.

        Returns:
            list[int]: A sequence of integer IDs
        """
        # Convert the string to a list of integers
        tokens = self.sp.encode(text, out_type=int)
        
        # Prepend BOS and append EOS
        tokens = [self.bos_id] + tokens + [self.eos_id]
        
        if max_length is not None:
            if len(tokens) <= max_length:
                # Pad to the required maximum length
                padding_needed = max_length - len(tokens)
                tokens.extend([self.pad_id] * padding_needed)
            else:
                raise ValueError(f"Input text exceeds maximum length of {max_length} subwords.")
        
        return tokens

    def decode(self, tokens: list[int]) -> str:
        """
        Decodes a sequence of integer IDs back into a string.

        Args:
            tokens (list[int]): The sequence of integer IDs to decode.

        Returns:
            str: The reconstructed string, ignoring structural/padding tokens.
        """
        # Filter out PAD, BOS, and EOS tokens
        clean_tokens = [token for token in tokens if token not in self.structural_ids]
        
        # Decode the cleaned list back to a string
        return self.sp.decode(clean_tokens)