class TextTokenizer:
    """
            A character-level tokenizer for mapping text sequences to integer IDs.
        
            Designed specifically for sequence-to-sequence tasks (like G2P) where 
            character-level precision is required and silent truncation is detrimental.
            Vocab includes lowercase English alphabet, standard punctuation, and 
            structural tokens (<pad>, <unk>, <bos>, <eos>).

    """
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

        # We only exclude structural tokens from the final string
        self.structural_ids = {self.pad_id, self.bos_id, self.eos_id}

    def encode(self, text : str, max_length : int) -> list[int]:

        """
            Encodes a string into a padded sequence of integer IDs.

            Args:
                text (str): The raw input string to encode.
                max_length (int, optional): The target length for the padded sequence.

            Returns:
                list[int]: A sequence of integer IDs representing the text.

            Raises:
                ValueError: If the sequence length (including <bos> and <eos>) 
                            exceeds `max_length`.
        """
        tokens = [self.bos_id]
        for char in text.lower():
            tokens.append(self.grapheme_to_token.get(char, self.unk_id))
        tokens.append(self.eos_id)


        if max_length is not None:
            if len(tokens) <= max_length:
                # Add zeros (pad) until we reach max_length
                padding_needed = max_length - len(tokens)
                tokens.extend([self.pad_id] * padding_needed)
            else:
                # Instead of truncateing, we will explicitly raise an error
                raise ValueError(f"Input text exceeds maximum length of {max_length} characters.")


        return tokens
        
    def decode(self, tokens : list[int]) -> str:
        """
        Decodes a sequence of integer IDs back into a string.

        Args:
            tokens (list[int]): The sequence of integer IDs to decode.

        Returns:
            str: The reconstructed string. Structural tokens (<pad>, <bos>, <eos>) 
                 are ignored. Unknown tokens fallback to "<unk>".
        """
        decoded_chars = []

        for token in tokens:
            if token not in self.structural_ids:
                decoded_chars.append(self.token_to_character.get(token, "<unk>"))

        return "".join(decoded_chars)
    