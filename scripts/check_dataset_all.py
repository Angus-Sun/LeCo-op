"""Dataset-wide sanity check across every episode in a directory, not just
one file: alignment, corruption, episode-length distribution (flagging any
that hit the step safety cap, meaning they never naturally ended), and
spawn-type coverage.

Usage: python scripts/check_dataset_all.py [data/raw]
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecoop.data.io import load_episode
from lecoop.watch.collect import MAX_STEPS_PER_EPISODE

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main(data_dir: Path) -> None:
    paths = sorted(data_dir.glob("*.npz"))
    if not paths:
        print(f"no .npz files found in {data_dir}")
        return

    lengths = []
    spawn_counts = Counter()
    corrupted = []
    misaligned = []
    hit_step_cap = []

    for path in paths:
        try:
            frames, actions, spawn = load_episode(path)
        except Exception as e:
            corrupted.append((path.name, str(e)))
            continue

        if len(frames) != len(actions) + 1:
            misaligned.append(path.name)

        lengths.append(len(actions))
        spawn_counts[spawn] += 1
        if len(actions) >= MAX_STEPS_PER_EPISODE:
            hit_step_cap.append(path.name)

    print(f"checked {len(paths)} episode files in {data_dir}\n")

    print(f"corrupted/unreadable: {len(corrupted)}")
    for name, err in corrupted:
        print(f"  {name}: {err}")

    print(f"misaligned (frames != actions+1): {len(misaligned)}")
    for name in misaligned:
        print(f"  {name}")

    if lengths:
        print(f"\nepisode length (steps): min={min(lengths)} max={max(lengths)} mean={sum(lengths) / len(lengths):.1f}")

    print(f"hit the {MAX_STEPS_PER_EPISODE}-step safety cap (never naturally ended): {len(hit_step_cap)}")
    for name in hit_step_cap:
        print(f"  {name}")

    print("\nspawn coverage:")
    for spawn, count in sorted(spawn_counts.items(), key=lambda kv: str(kv[0])):
        print(f"  {spawn}: {count}")


if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    main(data_dir)
