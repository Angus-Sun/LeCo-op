import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from lecoop.learn.predictor import Predictor

NUM_FRAMES = 8

pred = Predictor()
frame_latents = torch.randn(4, NUM_FRAMES, 128)
action_latents = torch.randn(4, NUM_FRAMES, 32)
out = pred(frame_latents, action_latents)
print(out.shape)
