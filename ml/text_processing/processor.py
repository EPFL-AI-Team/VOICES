class TextProcessor:

    def __init__(self, normalizer, segmenter, tokenizer):
        self.normalizer = normalizer
        self.segmenter = segmenter
        self.tokenizer = tokenizer

    def process(self, raw_text: str, max_length: int = 256) -> list[list[int]]:
        """Normalize, segment, then tokenize. Returns one ID list per segment."""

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
