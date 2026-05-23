import torch
import soundfile as sf
import torchaudio.transforms as T
from test_acoustic_gl import test_gl

# Load synthesize outputs (I need to modify synthesize.py to save coarse mel)
# Actually, I can just patch synthesize.py and run it
