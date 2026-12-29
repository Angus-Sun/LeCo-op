import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from lecoop.learn.loss import total_loss

NUM_FRAMES = 8

predicted = torch.randn(4, NUM_FRAMES, 128)
target = torch.randn(4, NUM_FRAMES, 128)
loss, pred_loss, reg_loss = total_loss(predicted, target)
print("total:", loss.item())
print("prediction:", pred_loss.item())
print("sigreg:", reg_loss.item())
