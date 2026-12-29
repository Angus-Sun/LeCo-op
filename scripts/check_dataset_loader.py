import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch.utils.data import DataLoader

from lecoop.learn.dataset import WorldModelDataset

NUM_FRAMES = 8
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

dataset = WorldModelDataset(DATA_DIR, num_frames=NUM_FRAMES)
print("num episodes loaded:", len(dataset.episodes))
print("num valid windows:", len(dataset))

loader = DataLoader(dataset, batch_size=4, shuffle=True)
frames, actions = next(iter(loader))
print("frames batch shape:", frames.shape)
print("actions batch shape:", actions.shape)
