import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import csv
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from lecoop.learn.encoder import Encoder
from lecoop.learn.action_encoder import ActionEncoder
from lecoop.learn.predictor import Predictor
from lecoop.learn.loss import total_loss
from lecoop.learn.dataset import WorldModelDataset

NUM_FRAMES = 8
BATCH_SIZE = 32
NUM_EPOCHS = 50  # just a starting guess probs gonna need to adjust once i see loss curve
LEARNING_RATE = 1e-4
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
LOG_PATH = Path(__file__).resolve().parent.parent / "train_log.csv"

device = "mps" if torch.backends.mps.is_available() else "cpu" #idk might use mac or my pc at home depends
print("using device:", device)

dataset = WorldModelDataset(DATA_DIR, num_frames=NUM_FRAMES)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
print("num valid windows:", len(dataset))

encoder = Encoder().to(device)
action_encoder = ActionEncoder().to(device)
predictor = Predictor().to(device)

# all three models get trained together, so their params all go in one optimizer
params = list(encoder.parameters()) + list(action_encoder.parameters()) + list(predictor.parameters())
optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

CHECKPOINT_DIR.mkdir(exist_ok=True)
with open(LOG_PATH, "w", newline="") as f:
    csv.writer(f).writerow(["epoch", "total_loss", "prediction_loss", "sigreg_loss"])

for epoch in range(NUM_EPOCHS):
    epoch_losses = []
    for frames, actions in tqdm(loader, desc=f"epoch {epoch}"):
        frames, actions = frames.to(device), actions.to(device)
        B, T1, C, H, W = frames.shape  # T1 = NUM_FRAMES + 1

        # encoder only knows how to handle one frame at a time, so squash
        # batch+time together and encode everything at once then split back out
        flat_frames = frames.reshape(B * T1, C, H, W)
        frame_latents = encoder(flat_frames).reshape(B, T1, -1)

        flat_actions = actions.reshape(B * NUM_FRAMES, -1)
        action_latents = action_encoder(flat_actions).reshape(B, NUM_FRAMES, -1)

        # predictor sees the first NUM_FRAMES latents and has to guess the next one each time
        predicted = predictor(frame_latents[:, :NUM_FRAMES], action_latents)
        target = frame_latents[:, 1:]  # shifted by one 

        loss, pred_loss, reg_loss = total_loss(predicted, target)
         # clear old gradients before computing new ones
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_losses.append((loss.item(), pred_loss.item(), reg_loss.item()))

    avg = [sum(x) / len(epoch_losses) for x in zip(*epoch_losses)]
    print(f"epoch {epoch}: total={avg[0]:.4f} pred={avg[1]:.4f} sigreg={avg[2]:.4f}")
    with open(LOG_PATH, "a", newline="") as f:
        csv.writer(f).writerow([epoch, *avg])

    # saving every epoch so a crash doesn't nuke all progress
    torch.save({
        "encoder": encoder.state_dict(),
        "action_encoder": action_encoder.state_dict(),
        "predictor": predictor.state_dict(),
    }, CHECKPOINT_DIR / f"checkpoint_{epoch}.pt")
