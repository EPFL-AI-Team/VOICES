class TextProcessor:

    def __init__(self, normalizer, segmenter, tokenizer):
        """
        Initializes the TextProcessor with the required pipeline components.

        Args:
            normalizer: The text normalizer.
            segmenter: The sequence partitioner.
            tokenizer: The character-to-integer mapper.
        """
        self.normalizer = normalizer
        self.segmenter = segmenter
        self.tokenizer = tokenizer

    def process(self, raw_text: str, max_length: int = 256) -> list[list[int]]:
        """
        Processes a raw text string through the complete text pipeline.

        The pipeline executes in four phases:
        1. Validation: Short-circuits empty or whitespace-only strings.
        2. Normalization: Expands symbols and numbers into spoken words.
        3. Segmentation: Partitions the normalized text into sequences strictly
           bounded by `max_length`.
        4. Tokenization: Maps the segmented strings into lists of indices.

        Args:
            raw_text (str): The raw, unformatted input string.
            max_length (int, optional): The maximum character length permitted for
                a single segment. Defaults to 256.

        Returns:
            list[list[int]]: A list of tokenized sentences. Each inner list represents
            a variable-length sequence of token IDs corresponding to a single
            segment. Returns an empty list if the input is invalid.
        """

        if not isinstance(raw_text, str):
            raise TypeError(
                f"TextProcessor expects a string, received {type(raw_text)}"
            )

        if not raw_text or not raw_text.strip():
            return []

        try:
            normalized = self.normalizer.normalize(raw_text)
        except Exception as e:
            raise RuntimeError("Normalization failed during text processing.") from e

        if not normalized:
            return []

        try:
            # Reserve 2 positions for <bos> and <eos> added by the tokenizer
            segmented_strings = self.segmenter.segment(normalized, max_length - 2)
        except Exception as e:
            raise RuntimeError("Segmentation failed during text processing.") from e

        if not segmented_strings:
            return []

        tokenized_batches = []
        for segment in segmented_strings:
            try:
                token_ids = self.tokenizer.encode(segment, max_length)
                tokenized_batches.append(token_ids)
            except Exception as e:
                raise RuntimeError(
                    f"Tokenization failed on segment: '{segment}'."
                ) from e

        return tokenized_batches
