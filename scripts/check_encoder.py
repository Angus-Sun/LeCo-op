import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from lecoop.learn.encoder import Encoder

enc = Encoder()
x = torch.randn(4, 3, 64, 64)
out = enc(x)
print(out.shape)