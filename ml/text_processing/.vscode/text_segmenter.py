import re


class TextSegmenter:

    def __init__(self):

        self.hard_split_pattern = re.compile(r'(?<=[.!?])\s+')
        self.soft_punct = [',', ';', ':', '—', '-']

    def segment(self, text : str, max_length : int) -> list[str]:
        """
        Splits a normalized string into bounded chunks.

        Stage 1 splits the text into sentences based on hard punctuation. 
        Stage 2 evaluates each sentence and successively chunks any that exceed 
        the max_length.

        Args:
            text (str): The normalized input text to be segmented.
            max_length (int): The absolute maximum character length permitted for a single segment.

        Returns:
            list[str]: A list of partitioned text segments, where every segment 
            has a length less than or equal to max_length.
        """

        if not text:
            return []
        if max_length <= 0:
            raise ValueError("max_length must be a strictly positive integer.")
        
        # Hard partitioning
        raw_segments = self.hard_split_pattern.split(text)
        raw_segments = [s.strip() for s in raw_segments if s.strip()]

        final_segments = []
        for segment in raw_segments:
            if len(segment) <= max_length:
                final_segments.append(segment)
            else:
                # Delegate to the chunk segmenter
                final_segments.extend(self._chunk_segment(segment, max_length))
                
        return final_segments
    
    def _chunk_segment(self, seg : str, max_length : int ) -> list[str]:

        """
        Greedy backward-search for sequence chunking. 
        Splits a long segment into smaller sequential chunks, each bounded by 'max_length'.

        1. We isolate a window containing the first 'max_length' characters.
        2. We search backwards through this window to find the right-most soft punctuation symbol (the 'split_index').
        3. The substring to the left of 'split_index' is a valid chunk and is appended to our results.
        4. We apply this exact same logic to the remaining substring on the right, repeating until the entire string has been processed.

        Args:
            seg (str): The text segment that exceeds max_length.
            max_length (int): The character length limit for the chunking window.

        Returns:
            list[str]: A list of sequential sub-segments.
        """


        chunks = []

        while len(seg) > max_length:

            split_index = -1
            window = seg[: max_length]


            for i in range(len(window) - 1 , -1 , -1):
                if window[i] in self.soft_punct:
                    split_index = i + 1
                    break


            # If soft punctuation was not found, we split at the right_most index
            if split_index == -1:
                split_index = window.rfind(' ')

            # if somehow there are no spaces to split at, we just cut at max length 
            if split_index <= 0:
                split_index = max_length

            chunk = seg[:split_index].strip()
            chunks.append(chunk)
            seg = seg[split_index:].strip()

        # Append any remaining text that is now under the length limit
        if seg:
            chunks.append(seg)


        
            
        return chunks


    
