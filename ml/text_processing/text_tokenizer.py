class TextTokenizer:
    """Character-level tokenizer: 4 specials, punctuation, lowercase ASCII. pad_id is 0."""
    def __init__(self):


        """Initializes the vocabulary and mapping dictionaries."""

        self.alphabet = list("abcdefghijklmnopqrstuvwxyz' ")
        self.special = ["<pad>", "<unk>", "<bos>", "<eos>", "<dummy1>", "<dummy2>", "<dummy3>", "<dummy4>"]

        self.punctuation = list(".,!?;:()—\"-–")  

        self.vocab = self.special + self.punctuation + self.alphabet
        self.grapheme_to_token = {character: index for index, character in enumerate(self.vocab)}
        self.token_to_character = {index: character for index, character in enumerate(self.vocab)}

        self.pad_id = self.grapheme_to_token["<pad>"] 
        self.unk_id = self.grapheme_to_token["<unk>"] 
        self.bos_id = self.grapheme_to_token["<bos>"] 
        self.eos_id = self.grapheme_to_token["<eos>"] 

        # Structural tokens are dropped from the decoded string.
        self.structural_ids = {self.pad_id, self.bos_id, self.eos_id}

    def encode(self, text : str, max_length : int) -> list[int]:

        """Text to IDs, wrapped in <bos>/<eos>. Raises if over max_length."""
        tokens = [self.bos_id]
        for char in text.lower():
            tokens.append(self.grapheme_to_token.get(char, self.unk_id))
        tokens.append(self.eos_id)


        if max_length is not None:
            if len(tokens) <= max_length:
                padding_needed = max_length - len(tokens)
                tokens.extend([self.pad_id] * padding_needed)
            else:
                # Raise rather than truncate.
                raise ValueError(f"Input text exceeds maximum length of {max_length} characters.")


        return tokens
        
    def decode(self, tokens : list[int]) -> str:
        """IDs back to text, structural tokens dropped."""
        decoded_chars = []

        for token in tokens:
            if token not in self.structural_ids:
                decoded_chars.append(self.token_to_character.get(token, "<unk>"))

        return "".join(decoded_chars)
    