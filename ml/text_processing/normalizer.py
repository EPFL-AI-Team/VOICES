import wetext
import re
class TextNormalizer:

    """
        A wrapper class for normalizing

        This class uses wetext, a lightweight normalizer. Wetext doesn't use phrase context in its calculations. 
        Hence, there are certain edge cases where the normalization will be imprecise, typically with numbers.

        Args:
            lang (str, optional): The language for the normalizer. Defaults to "en".

        Attributes:
            processor (wetext.Normalizer): The underlying text processing engine.
    """


    _whitespace_re = re.compile(r'\s+')


    def __init__(self, lang="en", lowercase: bool = True):
        self.processor = wetext.Normalizer(lang=lang, operator = "tn")
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:

        if not isinstance(text, str):
            raise TypeError(f"TextNormalizer expects a string, received {type(text)}")
        
        if not text:
            return ""
        
        # Error handling for the wetext normalization
        try:
            normalized_text = self.processor.normalize(text)
        except Exception as e:
            # Catch wetext-specific C++ bindings failures if they occur on bad strings
            raise RuntimeError(f"wetext normalization failed on text: '{text}'. Error: {e}") from e
        
        # We make sure to collapse sequences of multiple whitespaces into single whitespaces
        normalized_text = self.__class__._whitespace_re.sub(' ', normalized_text).strip()   

        if self.lowercase:
            return normalized_text.lower()

        return normalized_text
    


