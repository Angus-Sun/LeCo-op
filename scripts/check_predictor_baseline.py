import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lecoop.learn.encoder import Encoder
from lecoop.learn.action_encoder import ActionEncoder
from lecoop.learn.predictor import Predictor
from lecoop.learn.dataset import WorldModelDataset

NUM_FRAMES = 8
BATCH_SIZE = 32
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "checkpoint_49.pt"

device = "mps" if torch.backends.mps.is_available() else "cpu"

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
encoder = Encoder().to(device)
action_encoder = ActionEncoder().to(device)
predictor = Predictor().to(device)
encoder.load_state_dict(checkpoint["encoder"])
action_encoder.load_state_dict(checkpoint["action_encoder"])
predictor.load_state_dict(checkpoint["predictor"])
encoder.eval()
action_encoder.eval()
predictor.eval()

dataset = WorldModelDataset(DATA_DIR, num_frames=NUM_FRAMES)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

real_losses = []
baseline_losses = []

with torch.no_grad():
    for i, (frames, actions) in enumerate(loader):
        if i >= 50:  # sample enough batches for a stable average, not the whole dataset
            break
        frames, actions = frames.to(device), actions.to(device)
        B, T1, C, H, W = frames.shape

        flat_frames = frames.reshape(B * T1, C, H, W)
        frame_latents = encoder(flat_frames).reshape(B, T1, -1)

        flat_actions = actions.reshape(B * NUM_FRAMES, -1)
        action_latents = action_encoder(flat_actions).reshape(B, NUM_FRAMES, -1)

        target = frame_latents[:, 1:]
        real_predicted = predictor(frame_latents[:, :NUM_FRAMES], action_latents)
        baseline_predicted = frame_latents[:, :NUM_FRAMES]  # naive: just copy the input forward

        real_losses.append(F.mse_loss(real_predicted, target).item())
        baseline_losses.append(F.mse_loss(baseline_predicted, target).item())

print("real predictor loss:", sum(real_losses) / len(real_losses))
print("naive copy-forward baseline loss:", sum(baseline_losses) / len(baseline_losses))
