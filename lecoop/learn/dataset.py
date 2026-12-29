from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from lecoop.data.io import load_episode

class WorldModelDataset(Dataset):
    def __init__(self, data_dir: Path, num_frames: int):
        self.num_frames = num_frames
        self.episodes: list[tuple[np.ndarray, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []  # (episode_idx, start_idx) per valid window

        episode_paths = sorted(Path(data_dir).glob("episode_*.npz"))
        for episode_idx, path in enumerate(episode_paths):
            frames, actions, _ = load_episode(path)
            self.episodes.append((frames, actions))

            num_valid_windows = max(0, len(frames) - num_frames)
            for start_idx in range(num_valid_windows):
                self.index.append((episode_idx, start_idx))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        episode_idx, start_idx = self.index[idx]
        frames, actions = self.episodes[episode_idx]

        window_frames = frames[start_idx:start_idx + self.num_frames + 1]  # (num_frames+1, 64, 64, 3) uint8
        window_actions = actions[start_idx:start_idx + self.num_frames]    # (num_frames, 2, 3)

        window_frames = torch.from_numpy(window_frames).float() / 255.0
        window_frames = window_frames.permute(0, 3, 1, 2)  # (T, H, W, C) -> (T, C, H, W)

        window_actions = torch.from_numpy(window_actions).float().reshape(self.num_frames, -1)  # (num_frames, 6)

        return window_frames, window_actions
