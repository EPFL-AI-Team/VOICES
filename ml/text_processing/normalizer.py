import wetext
import re
class TextNormalizer:

    """wetext-backed normalizer: expands numbers, abbreviations and symbols."""


    _whitespace_re = re.compile(r'\s+')


    def __init__(self, lang="en", lowercase: bool = True):
        self.processor = wetext.Normalizer(lang=lang, operator = "tn")
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:

        if not isinstance(text, str):
            raise TypeError(f"TextNormalizer expects a string, received {type(text)}")
        
        if not text:
            return ""
        
        try:
            normalized_text = self.processor.normalize(text)
        except Exception as e:
            # wetext's C++ bindings can throw on odd input.
            raise RuntimeError(f"wetext normalization failed on text: '{text}'. Error: {e}") from e
        
        # Collapse runs of whitespace.
        normalized_text = self.__class__._whitespace_re.sub(' ', normalized_text).strip()   

        if self.lowercase:
            return normalized_text.lower()

        return normalized_text
    


