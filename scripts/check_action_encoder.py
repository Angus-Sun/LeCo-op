import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from lecoop.learn.action_encoder import ActionEncoder

enc = ActionEncoder()
x = torch.randn(4, 6)
out = enc(x)
print(out.shape)
