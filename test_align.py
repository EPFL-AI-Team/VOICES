import re

text = "Hello today I have read a book, tomorrow I won't read one"
phonemes = ['HH', 'EH', 'L', 'OW', ' ', 'T', 'AH', 'D', 'EY', ' ', 'AY', ' ', 'HH', 'AE', 'V', ' ', 'R', 'EH', 'D', ' ', 'AH', ' ', 'B', 'UH', 'K', ' ', 'T', 'AH', 'M', 'AA', 'R', 'OW', ' ', 'AY', ' ', 'W', 'OW', 'N', 'T', ' ', 'R', 'IY', 'D', ' ', 'W', 'AH', 'N']

# Split text into words and punctuation
text_tokens = re.findall(r"[\w']+|[.,!?;:-]", text)
print(text_tokens)

# Split phonemes into words
ph_words = []
current_ph = []
for p in phonemes:
    if p == " ":
        ph_words.append(current_ph)
        current_ph = []
    else:
        current_ph.append(p)
if current_ph:
    ph_words.append(current_ph)

print(f"Text words (excluding punct): {len([t for t in text_tokens if t not in '.,!?;:-'])}")
print(f"Phoneme words: {len(ph_words)}")

out_phonemes = []
ph_idx = 0
for t in text_tokens:
    if t in (".", ",", "?", "!", ";", "-"):
        out_phonemes.append(t)
    else:
        if ph_idx < len(ph_words):
            out_phonemes.extend(ph_words[ph_idx])
            ph_idx += 1

print(out_phonemes)
