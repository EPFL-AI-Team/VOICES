import wetext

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

    def __init__(self, lang="en"):
        self.processor = wetext.Normalizer(lang=lang, operator = "tn")

    def clean(self, text: str) -> str:
        if not text:
            return ""
        
        normalized_text = self.processor.normalize(text)
        
        return normalized_text.strip().lower()
    


