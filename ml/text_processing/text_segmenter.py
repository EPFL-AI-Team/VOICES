import re


class TextSegmenter:

    def __init__(self):

        self.hard_split_pattern = re.compile(r'(?<=[.!?])\s+')
        self.soft_punct = [',', ';', ':', '—', '-']

    def segment(self, text : str, max_length : int) -> list[str]:
        """Split text into segments no longer than max_length."""

        if not text:
            return []
        if max_length <= 0:
            raise ValueError("max_length must be a strictly positive integer.")
        
        raw_segments = self.hard_split_pattern.split(text)
        raw_segments = [s.strip() for s in raw_segments if s.strip()]

        final_segments = []
        for segment in raw_segments:
            if len(segment) <= max_length:
                final_segments.append(segment)
            else:
                final_segments.extend(self._chunk_segment(segment, max_length))
                
        return final_segments
    
    def _chunk_segment(self, seg : str, max_length : int ) -> list[str]:

        """Split an over-long sentence, preferring punctuation then spaces."""


        chunks = []

        while len(seg) > max_length:

            split_index = -1
            window = seg[: max_length]


            for i in range(len(window) - 1 , -1 , -1):
                if window[i] in self.soft_punct:
                    split_index = i + 1
                    break


            # No soft punctuation, so split at the rightmost space.
            if split_index == -1:
                split_index = window.rfind(' ')

            # No spaces at all, so cut at max_length.
            if split_index <= 0:
                split_index = max_length

            chunk = seg[:split_index].strip()
            chunks.append(chunk)
            seg = seg[split_index:].strip()

        if seg:
            chunks.append(seg)


        
            
        return chunks


    
