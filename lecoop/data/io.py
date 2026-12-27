"""
using .npz file instead of one file per frame so training i/o is a lot more doable...
supposedly... ig we'll see...

spawn is saved as metadata ("entrance"/"lava"/"water"/"toxic_pool") so a
dataset-wide check can know hazard coverage directly from the files, not
just from whatever a collection run happened to print to the console.
Episodes saved before this existed won't have it -- load_episode falls back
to "unknown" for those instead of crashing.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

def save_episode(path: Path, frames: np.ndarray, actions: np.ndarray, spawn: str | None = None) -> None:
    np.savez_compressed(path, frames=frames, actions=actions, spawn=spawn or "entrance")

def load_episode(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    data = np.load(path)
    spawn = str(data["spawn"]) if "spawn" in data.files else "unknown"
    return data["frames"], data["actions"], spawn
